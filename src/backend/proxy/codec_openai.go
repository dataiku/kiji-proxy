package proxy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// openaiCodec restores masked PII inside an OpenAI Responses-API SSE stream
// (used by both api.openai.com and ChatGPT-login Codex on chatgpt.com).
//
// Incremental text arrives in `*.delta` events whose payload is the string field
// "delta" (e.g. response.output_text.delta, response.function_call_arguments.
// delta). A matching `*.done` event then repeats the complete value in a field
// named for its kind ("text", "arguments", or "refusal"). Placeholders can be
// split across consecutive deltas, so delta text goes through a per-channel
// carry buffer keyed by output_index/content_index; the held-back tail is
// flushed as a synthetic delta when the channel's `.done` arrives, and the
// `.done` payload itself is restored whole.
//
// The codec matches on the stable `.delta`/`.done` type suffix and the payload
// field names rather than enumerating exact event types, so it tolerates new
// Responses event kinds (text, tool args, refusals) without changes. Events it
// does not recognise pass through byte-for-byte.
type openaiCodec struct {
	restoreCore
	carry map[string]string // un-emitted RAW (pre-restore) tail per channel
	kind  map[string]string // delta event type per channel, for tail-flush framing
}

func newOpenAICodec(mapping map[string]string) *openaiCodec {
	return &openaiCodec{
		restoreCore: newRestoreCore(mapping),
		carry:       map[string]string{},
		kind:        map[string]string{},
	}
}

// argumentsChannel reports whether an event type carries a fragment of a JSON
// string (tool-call arguments), whose restored originals must be JSON-escaped.
func argumentsChannel(typ string) bool {
	return strings.Contains(typ, "function_call_arguments") || strings.Contains(typ, "custom_tool_call_input")
}

// doneFields are the fields a Responses `*.done` event uses to carry the full
// value, by event kind: output text, tool-call arguments, and refusals.
var doneFields = []string{jsonKeyText, fieldArguments, "refusal"}

const (
	chatChunkObject = "chat.completion.chunk"
	fieldArguments  = "arguments"
	fieldFunction   = "function"
	fieldIndex      = "index"
	fieldToolCalls  = "tool_calls"
	fieldThinking   = "thinking"
	carryTool       = "tc"
)

func (c *openaiCodec) transformEvent(lines [][]byte) []byte {
	dataIdx := -1
	var raw []byte
	for i, ln := range lines {
		t := bytes.TrimRight(ln, "\r\n")
		if bytes.HasPrefix(t, []byte("data: ")) {
			raw = t[len("data: "):]
			dataIdx = i
			break
		}
	}
	if dataIdx == -1 {
		return concatLines(lines) // no data line (comment/keep-alive): pass through
	}

	// Chat streams end with a non-JSON `data: [DONE]` sentinel. Flush held-back
	// tails first: flushing only at EOF would place them after the sentinel,
	// where clients have already stopped reading.
	if isSSEDone(raw) {
		tail := c.flushTail()
		if len(tail) == 0 {
			return concatLines(lines)
		}
		return append(tail, concatLines(lines)...)
	}

	var obj map[string]interface{}
	if err := json.Unmarshal(raw, &obj); err != nil {
		return concatLines(lines) // other non-JSON payload: pass through
	}
	typ, _ := obj[jsonKeyType].(string)

	// The /v1/chat/completions stream grammar has no top-level "type": chunks
	// are identified by object == "chat.completion.chunk" and carry text in
	// choices[].delta.content (a string, or a list of text/thinking parts on
	// Mistral) and tool args in choices[].delta.tool_calls[].function.arguments
	// (a JSON string fragment, or an object). Restore those too — otherwise
	// chat-completions streams fail open and dummy values reach the client.
	if object, _ := obj["object"].(string); object == chatChunkObject {
		if c.transformChatChunk(obj) {
			return rewriteDataLine(lines, dataIdx, obj)
		}
		return concatLines(lines)
	}

	key := channelKey(obj)

	switch {
	case strings.HasSuffix(typ, ".delta"):
		delta, ok := obj[jsonKeyDelta].(string)
		if !ok {
			return concatLines(lines) // non-text delta (e.g. audio): pass through
		}
		c.masked.WriteString(delta) // raw model output, for audit
		c.kind[key] = typ
		// The carry holds RAW (pre-restore) text: restored output is emitted
		// once and never rescanned, so restoration cannot chain across deltas.
		emit, hold := c.streamRestore(c.carry[key]+delta, argumentsChannel(typ))
		c.carry[key] = hold
		obj[jsonKeyDelta] = emit
		return rewriteDataLine(lines, dataIdx, obj)

	case strings.HasSuffix(typ, ".done"), strings.HasSuffix(typ, ".completed"):
		var out []byte
		// Flush any held-back delta tail as a synthetic delta so incremental
		// renderers see the complete text before the terminating .done event.
		if tail := c.carry[key]; tail != "" {
			restored := c.flushCarry(tail, argumentsChannel(c.kind[key]))
			out = append(out, c.tailDeltaEvent(typ, key, obj, restored)...)
			delete(c.carry, key)
			delete(c.kind, key)
		}
		// Restore the full values the event repeats, including nested copies:
		// content_part.done nests part.text, output_item.done nests
		// item.content[].text, and response.completed nests the whole response
		// with output[].content[].text — clients (e.g. Codex) render their final
		// message from these, not from the deltas. (Not added to the audit
		// accumulator: the deltas above already captured this text.)
		restoreTextFields(obj, c.restore, c.restoreJSON)
		return append(out, rewriteDataLine(lines, dataIdx, obj)...)

	default:
		return concatLines(lines)
	}
}

// transformChatChunk restores PII in a chat.completion.chunk in place,
// returning whether anything changed. Assistant text streams per choice.
// Mistral may send delta.content as a list of text and thinking parts, then
// continue the answer as a string. Top-level text shares the choice carry
// with that string, because the client concatenates them. Thinking text keeps
// its own carry so a placeholder cannot jump from thinking into the answer.
// Tool-call arguments stream per (choice, tool-call). String arguments are
// JSON fragments, so their originals are JSON-escaped; object arguments have
// their string leaves restored in place.
func (c *openaiCodec) transformChatChunk(obj map[string]interface{}) bool {
	choices, _ := obj["choices"].([]interface{})
	changed := false
	for _, ch := range choices {
		chm, ok := ch.(map[string]interface{})
		if !ok {
			continue
		}
		idx, _ := chm[fieldIndex].(float64)
		choice := int(idx)
		key := fmt.Sprintf("chat:%d", choice)
		delta, _ := chm[jsonKeyDelta].(map[string]interface{})
		if delta != nil {
			if c.restoreDeltaContent(key, delta) {
				changed = true
			}
			if c.restoreDeltaToolCalls(choice, delta) {
				changed = true
			}
		}
		// The final chunk for a choice carries finish_reason. Flush every
		// tail for that choice (text, thinking parts, tool arguments) into
		// it so the client does not drop a placeholder that ended the stream.
		if fr, ok := chm["finish_reason"].(string); ok && fr != "" && c.flushChoice(chm, choice) {
			changed = true
		}
	}
	return changed
}

func (c *openaiCodec) restoreDeltaContent(choiceKey string, delta map[string]interface{}) bool {
	switch content := delta[jsonKeyContent].(type) {
	case string:
		if content == "" {
			return false
		}
		c.masked.WriteString(content)
		emit, hold := c.streamRestore(c.carry[choiceKey]+content, false)
		c.carry[choiceKey] = hold
		delta[jsonKeyContent] = emit
		return true
	case []interface{}:
		return c.restoreContentParts(choiceKey, content)
	default:
		return false
	}
}

// restoreContentParts restores text inside a Mistral content array. Top-level
// text parts use choiceKey, the same carry as a following string delta: the
// client concatenates them, so a placeholder split across the part and the
// string (or a shorter name held because it is a prefix of a longer one) is
// restored in that string, not after the answer. Text nested under a thinking
// part uses another carry, so the two channels never complete each other's
// placeholders. Non-text parts (images, files, signatures) stay put.
func (c *openaiCodec) restoreContentParts(choiceKey string, parts []interface{}) bool {
	changed := false
	thinkKey := choiceKey + ":part:" + fieldThinking
	for _, part := range parts {
		pm, ok := part.(map[string]interface{})
		if !ok {
			continue
		}
		if c.restoreStreamField(pm, jsonKeyText, choiceKey) {
			changed = true
		}
		nested, ok := pm[fieldThinking].([]interface{})
		if !ok {
			continue
		}
		for _, item := range nested {
			im, ok := item.(map[string]interface{})
			if !ok {
				continue
			}
			if c.restoreStreamField(im, jsonKeyText, thinkKey) {
				changed = true
			}
		}
	}
	return changed
}

func (c *openaiCodec) restoreStreamField(m map[string]interface{}, field, carryKey string) bool {
	s, ok := m[field].(string)
	if !ok || s == "" {
		return false
	}
	c.masked.WriteString(s)
	emit, hold := c.streamRestore(c.carry[carryKey]+s, false)
	c.carry[carryKey] = hold
	m[field] = emit
	return true
}

func (c *openaiCodec) restoreDeltaToolCalls(choiceIdx int, delta map[string]interface{}) bool {
	tcs, ok := delta[fieldToolCalls].([]interface{})
	if !ok {
		return false
	}
	changed := false
	for _, tc := range tcs {
		tcm, ok := tc.(map[string]interface{})
		if !ok {
			continue
		}
		ti, _ := tcm[fieldIndex].(float64)
		fn, _ := tcm[fieldFunction].(map[string]interface{})
		if fn == nil {
			continue
		}
		switch args := fn[fieldArguments].(type) {
		case string:
			if args == "" {
				continue
			}
			c.masked.WriteString(args)
			tcKey := fmt.Sprintf("chat:%d:tc:%d", choiceIdx, int(ti))
			emit, hold := c.streamRestore(c.carry[tcKey]+args, true)
			c.carry[tcKey] = hold
			fn[fieldArguments] = emit
			changed = true
		case map[string]interface{}:
			if restoreStringLeaves(args, func(s string) string {
				c.masked.WriteString(s)
				return c.restore(s)
			}) {
				changed = true
			}
		}
	}
	return changed
}

// flushChoice folds every held tail for one choice back into its final chunk.
func (c *openaiCodec) flushChoice(chm map[string]interface{}, idx int) bool {
	var keys []string
	for key, tail := range c.carry {
		if tail == "" {
			continue
		}
		got, _, _, ok := chatCarry(key)
		if ok && got == idx {
			keys = append(keys, key)
		}
	}
	if len(keys) == 0 {
		return false
	}
	sort.Strings(keys)
	delta, _ := chm[jsonKeyDelta].(map[string]interface{})
	if delta == nil {
		delta = map[string]interface{}{}
		chm[jsonKeyDelta] = delta
	}
	for _, key := range keys {
		tail := c.carry[key]
		delete(c.carry, key)
		_, kind, tc, _ := chatCarry(key)
		switch kind {
		case "":
			delta[jsonKeyContent] = appendPlainTail(delta[jsonKeyContent], c.flushCarry(tail, false))
		case fieldThinking:
			delta[jsonKeyContent] = appendPartTail(delta[jsonKeyContent], kind, c.flushCarry(tail, false))
		case carryTool:
			appendToolTail(delta, tc, c.flushCarry(tail, true))
		}
	}
	return true
}

// flushTail emits every non-empty carry as a synthetic delta so a stream that
// ends (EOF or data: [DONE]) without .done / finish_reason doesn't truncate
// the output. Chat channels, including tool-call argument tails, are flushed
// as chat.completion.chunk events. Keys are sorted so the frame order is stable.
func (c *openaiCodec) flushTail() []byte {
	keys := make([]string, 0, len(c.carry))
	for key, tail := range c.carry {
		if tail != "" {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)
	var out []byte
	for _, key := range keys {
		tail := c.carry[key]
		if kind := c.kind[key]; kind != "" {
			restored := c.flushCarry(tail, argumentsChannel(kind))
			d := map[string]interface{}{jsonKeyType: kind, jsonKeyDelta: restored}
			b, _ := json.Marshal(d)
			out = append(out, []byte("event: "+kind+"\n")...)
			out = append(out, append(append([]byte("data: "), b...), '\n')...)
			out = append(out, '\n')
			continue
		}
		out = append(out, c.chatTailChunk(key, tail)...)
	}
	c.carry = map[string]string{}
	return out
}

func (c *openaiCodec) chatTailChunk(key, tail string) []byte {
	idx, kind, tc, ok := chatCarry(key)
	if !ok {
		return nil
	}
	var delta map[string]interface{}
	switch kind {
	case "":
		delta = map[string]interface{}{jsonKeyContent: c.flushCarry(tail, false)}
	case fieldThinking:
		delta = map[string]interface{}{jsonKeyContent: appendPartTail(nil, kind, c.flushCarry(tail, false))}
	case carryTool:
		delta = map[string]interface{}{}
		appendToolTail(delta, tc, c.flushCarry(tail, true))
	default:
		return nil
	}
	return sseData(chatChunk(idx, delta))
}

// chatCarry parses a chat.completion.chunk carry key:
//
//	chat:<choice>                  // string deltas and top-level text parts
//	chat:<choice>:part:thinking
//	chat:<choice>:tc:<tool>
//
// The match is exact. Sscanf alone would accept chat:1:tc:2 as chat:1 and
// then drop the tool-call tail. Top-level text parts share chat:<choice>
// with string content; thinking does not.
func chatCarry(key string) (idx int, kind string, tc int, ok bool) {
	if _, err := fmt.Sscanf(key, "chat:%d", &idx); err != nil {
		return 0, "", 0, false
	}
	switch key {
	case fmt.Sprintf("chat:%d", idx):
		return idx, "", 0, true
	case fmt.Sprintf("chat:%d:part:%s", idx, fieldThinking):
		return idx, fieldThinking, 0, true
	}
	if _, err := fmt.Sscanf(key, "chat:%d:tc:%d", &idx, &tc); err == nil && key == fmt.Sprintf("chat:%d:tc:%d", idx, tc) {
		return idx, carryTool, tc, true
	}
	return 0, "", 0, false
}

func chatChunk(idx int, delta map[string]interface{}) map[string]interface{} {
	return map[string]interface{}{
		"object": chatChunkObject,
		"choices": []interface{}{map[string]interface{}{
			fieldIndex:   idx,
			jsonKeyDelta: delta,
		}},
	}
}

func sseData(obj map[string]interface{}) []byte {
	b, _ := json.Marshal(obj)
	out := append(append([]byte("data: "), b...), '\n')
	return append(out, '\n')
}

func isSSEDone(raw []byte) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("[DONE]"))
}

func appendPlainTail(content interface{}, restored string) interface{} {
	switch cur := content.(type) {
	case string:
		return cur + restored
	case []interface{}:
		return append(cur, textPart(restored))
	default:
		return restored
	}
}

// appendPartTail attaches a restored part-channel tail to content, keeping
// an array stream an array. A plain string (including the empty finish-chunk
// content some providers send) becomes a one-element part list when the tail
// belongs to a part channel. A non-empty string already stored there — the
// shared answer carry, flushed as text — is kept as a text part so a thinking
// tail flushed into the same chunk does not drop it.
func appendPartTail(content interface{}, kind, restored string) interface{} {
	if parts, ok := content.([]interface{}); ok {
		if kind == fieldThinking {
			if spliceThinking(parts, restored) {
				return parts
			}
			return append(parts, thinkingPart(restored))
		}
		if spliceText(parts, restored) {
			return parts
		}
		return append(parts, textPart(restored))
	}
	if s, ok := content.(string); ok && s != "" && kind == jsonKeyText {
		return s + restored
	}
	if kind == fieldThinking {
		if s, ok := content.(string); ok && s != "" {
			return []interface{}{textPart(s), thinkingPart(restored)}
		}
		return []interface{}{thinkingPart(restored)}
	}
	return []interface{}{textPart(restored)}
}

func textPart(text string) map[string]interface{} {
	return map[string]interface{}{jsonKeyType: jsonKeyText, jsonKeyText: text}
}

func thinkingPart(text string) map[string]interface{} {
	return map[string]interface{}{
		jsonKeyType:   fieldThinking,
		fieldThinking: []interface{}{textPart(text)},
	}
}

func spliceText(parts []interface{}, restored string) bool {
	for i := len(parts) - 1; i >= 0; i-- {
		pm, ok := parts[i].(map[string]interface{})
		if !ok {
			continue
		}
		if _, isThink := pm[fieldThinking]; isThink {
			continue
		}
		s, ok := pm[jsonKeyText].(string)
		if !ok {
			continue
		}
		pm[jsonKeyText] = s + restored
		return true
	}
	return false
}

func spliceThinking(parts []interface{}, restored string) bool {
	for i := len(parts) - 1; i >= 0; i-- {
		pm, ok := parts[i].(map[string]interface{})
		if !ok {
			continue
		}
		switch th := pm[fieldThinking].(type) {
		case string:
			pm[fieldThinking] = th + restored
			return true
		case []interface{}:
			for j := len(th) - 1; j >= 0; j-- {
				im, ok := th[j].(map[string]interface{})
				if !ok {
					continue
				}
				s, ok := im[jsonKeyText].(string)
				if !ok {
					continue
				}
				im[jsonKeyText] = s + restored
				return true
			}
		}
	}
	return false
}

func appendToolTail(delta map[string]interface{}, tcIdx int, restored string) {
	tcs, _ := delta[fieldToolCalls].([]interface{})
	for _, tc := range tcs {
		tcm, ok := tc.(map[string]interface{})
		if !ok {
			continue
		}
		ti, hasIdx := tcm[fieldIndex].(float64)
		if hasIdx && int(ti) != tcIdx {
			continue
		}
		if !hasIdx && tcIdx != 0 {
			continue
		}
		fn, _ := tcm[fieldFunction].(map[string]interface{})
		if fn == nil {
			fn = map[string]interface{}{}
			tcm[fieldFunction] = fn
		}
		if s, ok := fn[fieldArguments].(string); ok || fn[fieldArguments] == nil {
			fn[fieldArguments] = s + restored
			return
		}
	}
	delta[fieldToolCalls] = append(tcs, map[string]interface{}{
		fieldIndex: tcIdx,
		fieldFunction: map[string]interface{}{
			fieldArguments: restored,
		},
	})
}

// restoreStringLeaves restores PII in every string value of a JSON tree.
// Keys are left alone: an arguments object is re-marshalled, and rewriting a
// key would change the tool call the client invokes.
func restoreStringLeaves(v interface{}, restore func(string) string) bool {
	changed := false
	switch t := v.(type) {
	case map[string]interface{}:
		for k, val := range t {
			if s, ok := val.(string); ok {
				if s == "" {
					continue
				}
				if n := restore(s); n != s {
					t[k] = n
					changed = true
				}
				continue
			}
			if restoreStringLeaves(val, restore) {
				changed = true
			}
		}
	case []interface{}:
		for i, item := range t {
			if s, ok := item.(string); ok {
				if s == "" {
					continue
				}
				if n := restore(s); n != s {
					t[i] = n
					changed = true
				}
				continue
			}
			if restoreStringLeaves(item, restore) {
				changed = true
			}
		}
	}
	return changed
}

// restoreTextFields recursively restores PII in every string value held by a
// known text-carrying field (doneFields) anywhere in the event payload. Only
// those fields are rewritten — ids, signatures, and other opaque strings that
// could contain a dummy value as a substring pass through untouched. The
// "arguments" field is the full tool-call JSON document as a string, so its
// originals must be JSON-escaped (restoreJSON) to keep it parseable.
func restoreTextFields(v interface{}, restore, restoreJSON func(string) string) {
	switch t := v.(type) {
	case map[string]interface{}:
		for k, val := range t {
			if s, ok := val.(string); ok {
				for _, field := range doneFields {
					if k == field {
						if k == fieldArguments {
							t[k] = restoreJSON(s)
						} else {
							t[k] = restore(s)
						}
						break
					}
				}
				continue
			}
			restoreTextFields(val, restore, restoreJSON)
		}
	case []interface{}:
		for _, item := range t {
			restoreTextFields(item, restore, restoreJSON)
		}
	}
}

// tailDeltaEvent builds a synthetic `*.delta` event mirroring a `*.done` event's
// channel, carrying the already-restored held-back tail. The delta event type
// is taken from the channel's recorded delta kind when available (a
// "*.completed" event's type cannot be derived by suffix-trimming — it would
// yield a bogus "response.completed.delta").
func (c *openaiCodec) tailDeltaEvent(doneType, key string, obj map[string]interface{}, tail string) []byte {
	deltaType := c.kind[key]
	if deltaType == "" {
		deltaType = strings.TrimSuffix(doneType, ".done") + ".delta"
	}
	d := map[string]interface{}{jsonKeyType: deltaType, jsonKeyDelta: tail}
	for _, f := range []string{"item_id", "output_index", "content_index"} {
		if v, ok := obj[f]; ok {
			d[f] = v
		}
	}
	b, _ := json.Marshal(d)
	out := []byte("event: " + deltaType + "\n")
	out = append(out, append(append([]byte("data: "), b...), '\n')...)
	return append(out, '\n')
}

// channelKey identifies an independent text channel within a Responses stream so
// each gets its own carry buffer. Deltas and their .done share output_index and
// content_index.
func channelKey(obj map[string]interface{}) string {
	oi, _ := obj["output_index"].(float64)
	ci, _ := obj["content_index"].(float64)
	return fmt.Sprintf("%d:%d", int(oi), int(ci))
}

// rewriteDataLine re-marshals obj into the event's data: line, preserving every
// other line (event:, blank terminator) so framing stays intact.
func rewriteDataLine(lines [][]byte, dataIdx int, obj map[string]interface{}) []byte {
	b, _ := json.Marshal(obj)
	out := make([][]byte, len(lines))
	copy(out, lines)
	line := append([]byte("data: "), b...)
	out[dataIdx] = append(line, '\n')
	return concatLines(out)
}
