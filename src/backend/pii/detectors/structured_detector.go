package pii

import (
	"context"
	"regexp"
	"sync"
	"unicode"
	"unicode/utf8"
)

// StructuredDetector recognizes email addresses, payment card numbers and IBANs.
// Only identifiers that can be confirmed from their own characters belong here,
// by an unmistakable format or a checksum. Anything that needs surrounding words
// to be recognized is the model's job.
type StructuredDetector struct {
	mu        sync.RWMutex
	threshold float64
}

const (
	minCardLen = 13
	maxCardLen = 19
	maxIBANLen = 34
)

// emailAddressPattern is the usual practical email pattern, extended to accented
// Latin letters. It is lenient about syntax and takes in the rest of the token,
// as in user@example.com2, because rejecting or shortening a malformed address
// would leave part of it visible.
var emailAddressPattern = regexp.MustCompile(`[\p{Latin}0-9_][\p{Latin}0-9._%+'@-]*@(?:[\p{Latin}0-9-]+\.)+\p{Latin}{2,}(?:[_-]*[\p{Latin}0-9])*`)

// ibanLengths holds selected country lengths from the SWIFT IBAN registry.
var ibanLengths = map[string]int{"AT": 20, "BE": 16, "CH": 21, "DE": 22, "ES": 24, "FR": 27, "GB": 22, "IE": 22, "IT": 27, "NL": 18, "PT": 25}

func NewStructuredDetector() *StructuredDetector { return &StructuredDetector{} }
func (*StructuredDetector) GetName() string      { return "structured_detector" }
func (*StructuredDetector) EntityTypes() []string {
	return []string{"CREDITCARDNUMBER", "EMAIL", "IBAN"}
}
func (*StructuredDetector) Close() error { return nil }
func (d *StructuredDetector) SetEntityConfidenceThreshold(t float64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.threshold = t
}

// Detect reports every email address and every checksum-valid card number and IBAN
// with confidence 1.
func (d *StructuredDetector) Detect(ctx context.Context, input DetectorInput) (DetectorOutput, error) {
	if err := ctx.Err(); err != nil {
		return DetectorOutput{}, err
	}
	d.mu.RLock()
	threshold := input.effectiveThreshold(d.threshold)
	d.mu.RUnlock()
	text := input.Text
	if threshold > 1 {
		return DetectorOutput{Text: text}, nil
	}

	var entities []Entity
	var emails [][]int
	if _, off := input.DisabledEntities["EMAIL"]; !off {
		emails = emailAddressPattern.FindAllStringIndex(text, -1)
	}
	for _, span := range emails {
		entities = append(entities, Entity{Text: text[span[0]:span[1]], Label: "EMAIL", StartPos: span[0], EndPos: span[1], Confidence: 1})
	}
	prevWord := false
	for i := 0; i < len(text); {
		// Digits inside an email address are not a card of their own.
		if len(emails) > 0 && i >= emails[0][0] {
			i, prevWord = max(i, emails[0][1]), true
			emails = emails[1:]
			continue
		}
		r, size := utf8.DecodeRuneInString(text[i:])
		word := isWordRune(r)
		if word && !prevWord {
			label, end := "IBAN", ibanEnd(text, i)
			if end == 0 && !isFraction(text, i) {
				label, end = "CREDITCARDNUMBER", cardEnd(text, i)
			}
			if end > 0 {
				entities = append(entities, Entity{Text: text[i:end], Label: label, StartPos: i, EndPos: end, Confidence: 1})
				i, prevWord = end, true
				continue
			}
		}
		prevWord = word
		i += size
	}
	entities = enabledEntities(entities, input.DisabledEntities)
	return DetectorOutput{
		Text:       text,
		Entities:   mergeChunkEntities([][]Entity{entities}, text),
		Candidates: entities,
	}, nil
}

// isWordRune reports whether r continues an identifier. Japanese, Chinese and
// Korean text is written without spaces, so those letters count as boundaries.
func isWordRune(r rune) bool {
	return r == '_' || unicode.IsDigit(r) || unicode.Is(unicode.Latin, r)
}

// skipSeparator returns the offset after one space or hyphen at i, if there is one.
func skipSeparator(s string, i int) int {
	r, size := utf8.DecodeRuneInString(s[i:])
	switch r {
	case ' ', '-', '\u00a0', '\u202f', '\u3000', '－':
		return i + size
	}
	return i
}

// alnumAt returns the uppercased ASCII letter or digit at i and the offset after
// it, accepting fullwidth forms. It returns 0 for anything else.
func alnumAt(s string, i int) (byte, int) {
	r, size := utf8.DecodeRuneInString(s[i:])
	if r >= '！' && r <= '～' {
		r -= '！' - '!'
	}
	if r >= 'a' && r <= 'z' {
		r -= 'a' - 'A'
	}
	if isDigit(r) || r >= 'A' && r <= 'Z' {
		return byte(r), i + size
	}
	return 0, i
}

func isDigit[T byte | rune](c T) bool { return c >= '0' && c <= '9' }

// atBoundary reports whether an identifier ending at i is not cut short.
func atBoundary(s string, i int) bool {
	r, _ := utf8.DecodeRuneInString(s[i:])
	return !isWordRune(r)
}

// isFraction reports whether the digits at i follow a decimal point, as in
// 0.4532015112830366. A comma is not treated as one because it separates CSV fields.
func isFraction(s string, i int) bool {
	return i >= 2 && s[i-1] == '.' && s[i-2] >= '0' && s[i-2] <= '9'
}

// cardEnd returns the end of the longest valid card number starting at i, or 0.
// Trying every length keeps a following expiry date or CVV from hiding the card.
func cardEnd(s string, i int) int {
	digits := make([]byte, 0, maxCardLen)
	best := 0
	for len(digits) < maxCardLen {
		c, next := alnumAt(s, skipSeparator(s, i))
		if !isDigit(c) {
			break
		}
		digits = append(digits, c)
		i = next
		if len(digits) >= minCardLen && atBoundary(s, i) && validCard(string(digits)) {
			best = i
		}
	}
	return best
}

func validCard(digits string) bool {
	n := len(digits)
	p := digits[:4]
	switch {
	case p[0] == '4' && (n == 13 || n == 16 || n == 19): // Visa
	case n == 15 && (p[:2] == "34" || p[:2] == "37"): // American Express
	case n == 16 && (p >= "2221" && p <= "2720" || p >= "5100" && p <= "5599"): // Mastercard
	case n >= 16 && (p >= "3528" && p <= "3589" || p == "6011" || p[:2] == "65" || p[:2] == "62"): // JCB, Discover, UnionPay
	default:
		return false
	}
	// Luhn checksum.
	total := 0
	for i := range n {
		v := int(digits[n-1-i] - '0')
		if i%2 == 1 {
			v *= 2
			if v > 9 {
				v -= 9
			}
		}
		total += v
	}
	return total%10 == 0
}

// ibanEnd returns the end of a valid IBAN starting at i, or 0. Separators are only
// accepted between groups of four, the printed form. Accepting them anywhere would
// let prose such as "be 18 minutes early" pass as a Belgian IBAN.
func ibanEnd(s string, i int) int {
	var iban [maxIBANLen]byte
	size := 4
	for n := 0; n < size; n++ {
		if n > 0 && n%4 == 0 {
			i = skipSeparator(s, i)
		}
		c, next := alnumAt(s, i)
		// Two country letters, then two check digits.
		if c == 0 || n < 4 && isDigit(c) != (n >= 2) {
			return 0
		}
		iban[n] = c
		i = next
		if n == 1 {
			if size = ibanLengths[string(iban[:2])]; size == 0 {
				return 0
			}
		}
	}
	if !atBoundary(s, i) || !validIBAN(iban[:size]) {
		return 0
	}
	return i
}

// validIBAN applies the ISO 13616 mod-97 check: move the first four characters to
// the end, replace letters by 10-35, and expect a remainder of 1.
func validIBAN(iban []byte) bool {
	if check := string(iban[2:4]); check < "02" || check > "98" {
		return false
	}
	remainder := 0
	for i := range iban {
		c := iban[(i+4)%len(iban)]
		if isDigit(c) {
			remainder = (remainder*10 + int(c-'0')) % 97
		} else {
			remainder = (remainder*100 + int(c-'A') + 10) % 97
		}
	}
	return remainder == 1
}
