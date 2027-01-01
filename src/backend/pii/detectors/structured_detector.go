package pii

import (
	"context"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

// StructuredDetector recognizes email addresses and checksum-verified payment
// identifiers and context-qualified Japanese postal codes.
type StructuredDetector struct {
	mu        sync.RWMutex
	threshold float64
}

func NewStructuredDetector() *StructuredDetector { return &StructuredDetector{} }
func (*StructuredDetector) GetName() string      { return "structured_detector" }
func (*StructuredDetector) EntityTypes() []string {
	return []string{"CREDITCARDNUMBER", "EMAIL", "IBAN", "ZIP"}
}
func (*StructuredDetector) Close() error { return nil }
func (d *StructuredDetector) SetEntityConfidenceThreshold(t float64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.threshold = t
}

const (
	latinLetters = "a-zA-ZÀ-ÖØ-öø-ÿĀ-ſ"
	cjkLetters   = "ぁ-ゖァ-ヺー一-鿿가-힣"
)

var (
	structuredEmailPattern = regexp.MustCompile("(?:[" + cjkLetters + "]{1,8}[0-9]{0,8}|[" + latinLetters + "0-9_+%-][" + latinLetters + "0-9_.+'%-]{0,63})@(?:[" + latinLetters + "0-9-]+,?[.])+[" + latinLetters + "]{2,63}")
	wordRune               = regexp.MustCompile("[" + latinLetters + "0-9_]")
	cjkRune                = regexp.MustCompile("[" + cjkLetters + "]")
	cardPattern            = regexp.MustCompile("[2-6](?:[ -]?[0-9]){12,18}")
	ibanPrefix             = regexp.MustCompile("[A-Za-z]{2}[0-9]{2}")
	// Selected country lengths from the SWIFT IBAN registry.
	ibanLengths = map[string]int{"AT": 20, "BE": 16, "CH": 21, "DE": 22, "ES": 24, "FR": 27, "GB": 22, "IE": 22, "IT": 27, "NL": 18, "PT": 25}
)

// foldWidth maps fullwidth ASCII and a few non-breaking spaces one rune at
// a time. Only allocate the original-byte offset table when a rune changes.
func foldWidth(text string) (string, []int) {
	var b strings.Builder
	var offsets []int
	for i, r := range text {
		switch {
		case r >= 0xFF01 && r <= 0xFF5E:
			r -= 0xfee0
		case r == 0xA0 || r == 0x202F || r == 0x3000:
			r = ' '
		default:
			if offsets == nil {
				continue
			}
		}
		if offsets == nil {
			offsets = make([]int, len(text)+1)
			for k := 0; k < i; k++ {
				offsets[k] = k
			}
			b.WriteString(text[:i])
		}
		offsets[b.Len()] = i
		if r == utf8.RuneError {
			_, size := utf8.DecodeRuneInString(text[i:])
			b.WriteString(text[i : i+size])
		} else {
			b.WriteRune(r)
		}
	}
	if offsets == nil {
		return text, nil
	}
	offsets[b.Len()] = len(text)
	return b.String(), offsets
}

func structuredBoundary(s string, i, j int) bool {
	prev, _ := utf8.DecodeLastRuneInString(s[:i])
	next, _ := utf8.DecodeRuneInString(s[j:])
	return !wordRune.MatchString(string(prev)) && !wordRune.MatchString(string(next))
}

// ibanBoundary also accepts a prefixed account in a standalone :25: field.
// The exception consumes no prefix and still requires a complete, checksum-
// validated IBAN, the ordinary right boundary and the end of the field value.
// Other fields and prose retain the ordinary left boundary.
func ibanBoundary(s string, i, j int) bool {
	if structuredBoundary(s, i, j) {
		return true
	}
	next, _ := utf8.DecodeRuneInString(s[j:])
	if wordRune.MatchString(string(next)) {
		return false
	}
	start := strings.LastIndexByte(s[:i], '\n') + 1
	line := strings.TrimLeft(s[start:i], " \t")
	if !strings.HasPrefix(line, ":25:") {
		return false
	}
	prefix := line[4:]
	if len(prefix) == 0 || len(prefix)+j-i > 35 {
		return false
	}
	for _, c := range prefix {
		asciiAlnum := c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9'
		if !asciiAlnum {
			return false
		}
	}
	tail := s[j:]
	if end := strings.IndexByte(tail, '\n'); end >= 0 {
		tail = tail[:end]
	}
	return strings.Trim(tail, " \t\r") == ""
}

func validEmail(s string, i, j int) bool {
	prev, _ := utf8.DecodeLastRuneInString(s[:i])
	next, _ := utf8.DecodeRuneInString(s[j:])
	first, _ := utf8.DecodeRuneInString(s[i:])
	if strings.ContainsRune(".+%-@", prev) || strings.ContainsRune("-@", next) || (cjkRune.MatchString(string(prev)) && cjkRune.MatchString(string(first))) {
		return false
	}
	local, domain, _ := strings.Cut(s[i:j], "@")
	if utf8.RuneCountInString(s[i:j]) > 254 || strings.Contains(local, "..") || strings.HasSuffix(local, ".") {
		return false
	}
	for label := range strings.SplitSeq(strings.ReplaceAll(domain, ",.", "."), ".") {
		if utf8.RuneCountInString(label) > 63 || strings.HasPrefix(label, "-") || strings.HasSuffix(label, "-") {
			return false
		}
	}
	return true
}

func validCard(number string) bool {
	digits := strings.ReplaceAll(strings.ReplaceAll(number, " ", ""), "-", "")
	n := len(digits)
	if strings.Trim(digits, digits[:1]) == "" {
		return false
	}
	p, _ := strconv.Atoi(digits[:4])
	switch {
	case digits[0] == '4' && (n == 13 || n == 16 || n == 19):
	case n == 15 && (digits[:2] == "34" || digits[:2] == "37"):
	case n == 16 && ((2221 <= p && p <= 2720) || (5100 <= p && p <= 5599)):
	case 16 <= n && n <= 19 && ((3528 <= p && p <= 3589) || p == 6011 || digits[:2] == "65" || digits[:2] == "62"):
	default:
		return false
	}
	total := 0
	for i := n - 1; i >= 0; i-- {
		v := int(digits[i] - '0')
		if (n-i)%2 == 0 {
			v *= 2
			if v > 9 {
				v -= 9
			}
		}
		total += v
	}
	return total%10 == 0
}

func ibanEnd(s string, i int) int {
	prefix := strings.ToUpper(s[i : i+4])
	size := ibanLengths[prefix[:2]]
	if size == 0 || prefix[2:] < "02" || prefix[2:] > "98" {
		return 0
	}
	j := i + 4
	remainder := 0
	// Validate mod 97 with the first four characters rotated to the end.
	for n := 4; n < size+4; n++ {
		var c byte
		if n < size {
			if n%4 == 0 && j < len(s) && s[j] == ' ' {
				j++
			}
			if j >= len(s) {
				return 0
			}
			c = s[j]
			j++
		} else {
			c = prefix[n-size]
		}
		switch {
		case c >= '0' && c <= '9':
			remainder = (remainder*10 + int(c-'0')) % 97
		case c >= 'a' && c <= 'z':
			remainder = (remainder*100 + int(c-'a') + 10) % 97
		case c >= 'A' && c <= 'Z':
			remainder = (remainder*100 + int(c-'A') + 10) % 97
		default:
			return 0
		}
	}
	if remainder != 1 {
		return 0
	}
	return j
}

func (d *StructuredDetector) Detect(ctx context.Context, input DetectorInput) (DetectorOutput, error) {
	if err := ctx.Err(); err != nil {
		return DetectorOutput{}, err
	}
	d.mu.RLock()
	threshold := input.effectiveThreshold(d.threshold)
	d.mu.RUnlock()
	text := input.Text
	result := DetectorOutput{Text: text}
	if threshold > 1 {
		return result, nil
	}
	s, offsets := foldWidth(text)
	entity := func(i, j int, label string) Entity {
		if offsets != nil {
			i, j = offsets[i], offsets[j]
		}
		return Entity{Text: text[i:j], Label: label, StartPos: i, EndPos: j, Confidence: 1}
	}
	var emails, ibans, cards, postal []Entity
	if _, disabled := input.DisabledEntities["EMAIL"]; !disabled && strings.Contains(s, "@") {
		for _, span := range structuredEmailPattern.FindAllStringIndex(s, -1) {
			if structuredBoundary(s, span[0], span[1]) && validEmail(s, span[0], span[1]) {
				emails = append(emails, entity(span[0], span[1], "EMAIL"))
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return DetectorOutput{}, err
	}
	if _, disabled := input.DisabledEntities["IBAN"]; !disabled {
		lastEnd := 0
		for _, span := range ibanPrefix.FindAllStringIndex(s, -1) {
			i := span[0]
			if j := ibanEnd(s, i); j > 0 && i >= lastEnd && ibanBoundary(s, i, j) {
				ibans = append(ibans, entity(i, j, "IBAN"))
				lastEnd = j
			}
		}
	}
	if _, disabled := input.DisabledEntities["CREDITCARDNUMBER"]; !disabled {
		for _, span := range cardPattern.FindAllStringIndex(s, -1) {
			if structuredBoundary(s, span[0], span[1]) && validCard(s[span[0]:span[1]]) {
				cards = append(cards, entity(span[0], span[1], "CREDITCARDNUMBER"))
			}
		}
	}
	if _, disabled := input.DisabledEntities["ZIP"]; !disabled {
		for _, span := range japanesePostalSpans(s) {
			postal = append(postal, entity(span[0], span[1], "ZIP"))
		}
	}
	result.Entities = overlayStructured(text, overlayStructured(text, overlayStructured(text, cards, postal), ibans), emails)
	return result, ctx.Err()
}

// overlayStructured keeps rule boundaries intact and retains uncovered model
// fragments on either side. Dropping a partial overlap could disclose PII.
func overlayStructured(text string, model, rules []Entity) []Entity {
	if len(rules) == 0 {
		return model
	}
	if len(model) == 0 {
		return rules
	}
	ordered := append([]Entity(nil), model...)
	sort.SliceStable(ordered, func(i, j int) bool { return ordered[i].StartPos < ordered[j].StartPos })
	out := append([]Entity(nil), rules...)
	first := 0
	for _, e := range ordered {
		if e.StartPos < 0 || e.EndPos > len(text) || e.StartPos >= e.EndPos {
			// Keep the masking service's text-based fallback for unusable offsets.
			out = append(out, e)
			continue
		}
		for first < len(rules) && rules[first].EndPos <= e.StartPos {
			first++
		}
		for _, rule := range rules[first:] {
			if rule.StartPos >= e.EndPos {
				break
			}
			if e.StartPos < rule.StartPos {
				left := e
				left.EndPos = rule.StartPos
				left.Text = text[left.StartPos:left.EndPos]
				out = append(out, left)
			}
			e.StartPos = max(e.StartPos, rule.EndPos)
			if e.StartPos >= e.EndPos {
				break
			}
		}
		if e.StartPos < e.EndPos {
			e.Text = text[e.StartPos:e.EndPos]
			out = append(out, e)
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].StartPos < out[j].StartPos })
	return out
}
