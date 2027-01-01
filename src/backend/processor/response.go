package processor

import (
	"encoding/json"
	"log"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	pii "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
	"github.com/dataiku/kiji-proxy/src/backend/providers"
)

// LoggingConfig interface for logging configuration
type LoggingConfig interface {
	GetLogResponses() bool
	GetLogVerbose() bool
	GetAddProxyNotice() bool
}

// ResponseProcessor handles processing and modification of API responses
type ResponseProcessor struct {
	piiDetector *pii.Detector
	logging     LoggingConfig
}

// NewResponseProcessor creates a new response processor
func NewResponseProcessor(piiDetector *pii.Detector, logging LoggingConfig) *ResponseProcessor {
	return &ResponseProcessor{
		piiDetector: piiDetector,
		logging:     logging,
	}
}

// ProcessResponse modifies the response body to append interception notice and restore original PII
// maskedToOriginal is passed per-request to avoid race conditions with concurrent requests
func (rp *ResponseProcessor) ProcessResponse(body []byte, contentType string, maskedToOriginal map[string]string, provider *providers.Provider) []byte {
	// Only modify JSON responses (typical for most LLM providers)
	if !strings.Contains(contentType, "application/json") {
		return body
	}

	var data map[string]interface{}
	if err := json.Unmarshal(body, &data); err != nil {
		// If we can't parse JSON, return original body
		log.Printf("Failed to parse JSON response: %v", err)
		return body
	}

	// Store original response in a new field
	data["original_response"] = json.RawMessage(body)

	// Restore masked PII text back to original text
	interceptionNotice := "\n\n[This response was intercepted and processed by Kiji Privacy Proxy service]"
	err := (*provider).RestoreMaskedResponse(data, maskedToOriginal, interceptionNotice, rp.RestorePII, rp.logging.GetLogResponses, rp.logging.GetLogVerbose, rp.logging.GetAddProxyNotice)
	if err != nil {
		log.Printf("Failed to restore masked content: %v", err)
	}

	// Add proxy metadata
	data["proxy_metadata"] = map[string]interface{}{
		"intercepted": true,
		"timestamp":   time.Now().UnixMilli(),
		"service":     "Kiji Privacy Proxy Service",
	}

	modifiedBody, err := json.Marshal(data)
	if err != nil {
		log.Printf("Failed to marshal modified JSON: %v", err)
		return body
	}

	return modifiedBody
}

// RestorePII restores masked PII text back to original text using the provided mapping.
func (rp *ResponseProcessor) RestorePII(text string, maskedToOriginal map[string]string) string {
	return BuildRestorer(maskedToOriginal).Replace(text)
}

// Restorer maps masked (dummy) values back to their originals in one
// simultaneous pass, only at word boundaries. Build it with BuildRestorer.
type Restorer struct {
	keys []string          // dummies, longest-first
	vals map[string]string // dummy -> original
}

// isWordRune reports whether r is a letter or digit (Unicode-aware).
func isWordRune(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }

// Boundary is the left word-boundary state after some preceding text. The zero
// value is the start of the text. JSON escapes are read as the character they
// stand for, because tool-call arguments are raw JSON: in `\nLi` the dummy
// follows a newline, not the letter n. It may be advanced in arbitrary pieces,
// so an escape split across stream deltas is still recognised.
type Boundary struct {
	word bool // the last character was a letter or digit
	esc  int  // 0: outside an escape; 1: after a backslash; 2-5: in \uXXXX
	code rune // code point of the \uXXXX escape read so far
}

// Advance moves the boundary past s.
func (b *Boundary) Advance(s string) {
	for _, r := range s {
		b.advance(r)
	}
}

func (b *Boundary) advance(r rune) {
	switch {
	case b.esc == 1:
		b.esc = 0
		switch r {
		case 'u':
			b.esc, b.code, b.word = 2, 0, true
		case 'n', 't', 'r', 'b', 'f', '\\':
			b.word = false
		default:
			b.word = isWordRune(r)
		}
		return
	case b.esc >= 2:
		if d, err := strconv.ParseUint(string(r), 16, 8); err == nil {
			b.code = b.code<<4 | rune(d)
			if b.esc++; b.esc > 5 {
				b.esc, b.word = 0, isWordRune(b.code)
			}
			return
		}
		b.esc = 0 // not an escape after all
	}
	if r == '\\' {
		b.esc, b.word = 1, false
		return
	}
	b.word = isWordRune(r)
}

// Word reports whether the preceding text ends in a letter or digit.
func (b *Boundary) Word() bool { return b.word }

// startsWithWord reports whether after, the text following a dummy, starts with
// a letter or digit. A \uXXXX escape is read as the character it stands for; a
// backslash starting anything else (\n, \", a Windows path) is a delimiter.
// known is false when after ends before that can be told.
func startsWithWord(after string) (word, known bool) {
	if after == "" {
		return false, false
	}
	if after[0] != '\\' {
		next, _ := utf8.DecodeRuneInString(after)
		return isWordRune(next), true
	}
	hex, isUnicode := strings.CutPrefix(after, `\u`)
	if !isUnicode {
		return false, after != `\`
	}
	var code rune
	for i := 0; i < 4; i++ {
		if i == len(hex) {
			return false, false
		}
		d, err := strconv.ParseUint(hex[i:i+1], 16, 8)
		if err != nil {
			return false, true // not an escape after all
		}
		code = code<<4 | rune(d)
	}
	return isWordRune(code), true
}

// MatchStatus is the outcome of Restorer.Match.
type MatchStatus int

const (
	// NoMatch: no dummy applies at this position.
	NoMatch MatchStatus = iota
	// Matched: a dummy applies and fully delimited.
	Matched
	// Undecided: a dummy ending in a word character is followed by nothing or by
	// an incomplete JSON escape, so whether it is a whole word depends on the
	// text still to come.
	Undecided
)

// Match reports whether a dummy starts at the beginning of rest. afterWord says
// the text immediately before rest ends in a letter or digit. final says
// rest runs to the true end of the text, so no further character can follow.
// A dummy whose first (last) rune is a letter or digit only matches when the
// rune before (after) it is not a letter or digit, so a dummy such as "Li"
// is not restored inside "Linux". Longest dummy first; a shorter one is tried
// when a longer one fails its boundary.
func (r *Restorer) Match(rest string, afterWord, final bool) (string, MatchStatus) {
	for _, k := range r.keys {
		if !strings.HasPrefix(rest, k) {
			continue
		}
		first, _ := utf8.DecodeRuneInString(k)
		if isWordRune(first) && afterWord {
			continue
		}
		last, _ := utf8.DecodeLastRuneInString(k)
		if isWordRune(last) {
			word, known := startsWithWord(rest[len(k):])
			if !known && !final {
				return k, Undecided
			}
			if word {
				continue
			}
		}
		return k, Matched
	}
	return "", NoMatch
}

// Original returns the original for a dummy returned by Match.
func (r *Restorer) Original(dummy string) string { return r.vals[dummy] }

// Replace restores every delimited dummy in text.
func (r *Restorer) Replace(text string) string {
	return r.ReplaceAfter(text, Boundary{})
}

// ReplaceAfter is Replace for text preceded by the boundary state left.
func (r *Restorer) ReplaceAfter(text string, left Boundary) string {
	var out strings.Builder
	out.Grow(len(text))
	for i := 0; i < len(text); {
		if k, st := r.Match(text[i:], left.Word(), true); st == Matched {
			out.WriteString(r.vals[k])
			left.Advance(k)
			i += len(k)
			continue
		}
		_, size := utf8.DecodeRuneInString(text[i:])
		out.WriteString(text[i : i+size])
		left.Advance(text[i : i+size])
		i += size
	}
	return out.String()
}

// BuildRestorer builds a single-pass restorer that maps each masked (dummy)
// value back to its original.
//
// It must be a single simultaneous pass, not a sequence of ReplaceAll calls:
// a generated dummy can coincide with a real original from another mapping
// (e.g. "Priya"→"Nicole" alongside "Claude"→"Priya"). Sequential replacement
// chains — restoring "Nicole"→"Priya" and then re-replacing that "Priya"→
// "Claude" — corrupting the output. The restorer scans the input once and
// never re-examines what it has emitted, so restored text is never
// re-substituted. Keys are ordered longest-first so that when one dummy is a
// prefix of another the longer match wins.
//
// A dummy is only restored on word boundaries: a short dummy such as "Li"
// must not be replaced inside an ordinary word like "Linux".
func BuildRestorer(maskedToOriginal map[string]string) *Restorer {
	keys := make([]string, 0, len(maskedToOriginal))
	for masked := range maskedToOriginal {
		if masked == "" {
			continue // an empty key would match everywhere; skip defensively
		}
		keys = append(keys, masked)
	}
	sort.Slice(keys, func(i, j int) bool { return len(keys[i]) > len(keys[j]) })
	// Copy the mapping: callers may mutate theirs while a stream is in flight.
	vals := make(map[string]string, len(keys))
	for _, k := range keys {
		vals[k] = maskedToOriginal[k]
	}
	return &Restorer{keys: keys, vals: vals}
}
