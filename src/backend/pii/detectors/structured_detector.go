package pii

import (
	"context"
	"math/big"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// StructuredDetector recognizes payment card numbers and IBANs. Only identifiers
// with a checksum belong here: anything that needs surrounding words to be
// recognized is the model's job.
type StructuredDetector struct {
	mu        sync.RWMutex
	threshold float64
}

const (
	minCardLen = 13
	maxCardLen = 19
)

// ibanLengths holds selected country lengths from the SWIFT IBAN registry.
var ibanLengths = map[string]int{"AT": 20, "BE": 16, "CH": 21, "DE": 22, "ES": 24, "FR": 27, "GB": 22, "IE": 22, "IT": 27, "NL": 18, "PT": 25}

func NewStructuredDetector() *StructuredDetector { return &StructuredDetector{} }
func (*StructuredDetector) GetName() string      { return "structured_detector" }
func (*StructuredDetector) EntityTypes() []string {
	return []string{"CREDITCARDNUMBER", "IBAN"}
}
func (*StructuredDetector) Close() error { return nil }
func (d *StructuredDetector) SetEntityConfidenceThreshold(t float64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.threshold = t
}

// Detect reports every checksum-valid card number and IBAN with confidence 1.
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
	prevWord := false
	for i := 0; i < len(text); {
		r, size := utf8.DecodeRuneInString(text[i:])
		word := isWordRune(r)
		if word && !prevWord {
			label, end := "IBAN", ibanEnd(text, i)
			if end == 0 {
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
	return DetectorOutput{Text: text, Entities: enabledEntities(entities, input.DisabledEntities)}, nil
}

// isWordRune reports whether r continues an identifier. Japanese, Chinese and
// Korean text is written without spaces, so those letters count as boundaries.
func isWordRune(r rune) bool {
	return r == '_' || unicode.IsDigit(r) || unicode.Is(unicode.Latin, r)
}

// nextChar returns the uppercased ASCII letter or digit at i and the offset after
// it. It skips one leading separator and accepts fullwidth forms. It returns 0
// for anything else.
func nextChar(s string, i int) (byte, int) {
	r, size := utf8.DecodeRuneInString(s[i:])
	switch r {
	case ' ', '-', '\u00a0', '\u202f', '\u3000', '－':
		i += size
		r, size = utf8.DecodeRuneInString(s[i:])
	}
	if r >= '！' && r <= '～' {
		r -= '！' - '!'
	}
	r = unicode.ToUpper(r)
	if r >= '0' && r <= '9' || r >= 'A' && r <= 'Z' {
		return byte(r), i + size
	}
	return 0, i
}

// atBoundary reports whether an identifier ending at i is not cut short.
func atBoundary(s string, i int) bool {
	r, _ := utf8.DecodeRuneInString(s[i:])
	return !isWordRune(r)
}

// cardEnd returns the end of the longest valid card number starting at i, or 0.
// Trying every length keeps a following expiry date or CVV from hiding the card.
func cardEnd(s string, i int) int {
	digits := make([]byte, 0, maxCardLen)
	best := 0
	for len(digits) < maxCardLen {
		c, next := nextChar(s, i)
		if c < '0' || c > '9' {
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

// ibanEnd returns the end of a valid IBAN starting at i, or 0.
func ibanEnd(s string, i int) int {
	var iban []byte
	for size := 4; len(iban) < size; {
		c, next := nextChar(s, i)
		if c == 0 {
			return 0
		}
		iban = append(iban, c)
		i = next
		if len(iban) == 2 {
			if size = ibanLengths[string(iban)]; size == 0 {
				return 0
			}
		}
	}
	if !atBoundary(s, i) || !validIBAN(string(iban)) {
		return 0
	}
	return i
}

// validIBAN applies the ISO 13616 mod-97 check: move the first four characters to
// the end, replace letters by 10-35, and expect a remainder of 1.
func validIBAN(iban string) bool {
	check := iban[2:4]
	if check < "02" || check > "98" {
		return false
	}
	var digits strings.Builder
	for _, c := range []byte(iban[4:] + iban[:4]) {
		if c >= 'A' {
			digits.WriteByte('0' + (c-'A'+10)/10)
			c = '0' + (c-'A'+10)%10
		}
		digits.WriteByte(c)
	}
	n, ok := new(big.Int).SetString(digits.String(), 10)
	return ok && n.Mod(n, big.NewInt(97)).Int64() == 1
}
