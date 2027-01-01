package pii

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Japanese postal codes have seven digits, commonly rendered as NNN-NNNN.
// Shape alone is ambiguous with phone extensions, SKUs and reference numbers.
// These rules require an adjacent postal cue, or a line/address-field prefix
// followed immediately by a Japanese prefecture and municipality. They check
// context and format, not allocation against a postcode directory.
var (
	japanesePostalPattern  = regexp.MustCompile(`[0-9]{3}(?:[ \t]*[-‐‑‒–—−ー][ \t]*)?[0-9]{4}`)
	japanesePostalCue      = regexp.MustCompile(`(?i)(?:japan(?:ese)?[ \t]+(?:postal[ \t]*code|postcode|zip(?:[ \t]*code)?)[ \t]*[:=]?[ \t]*|〒[ \t]*|郵便番号(?:[ \t]*\(7桁\))?[ \t]*(?:[:=]|は)?[ \t]*)$`)
	japaneseAddressCue     = regexp.MustCompile(`(?:住所|所在地|送付先|配送先|宛先|お届け先)[ \t]*(?:[:=]|は)?[ \t]*$`)
	japaneseNonPostalField = regexp.MustCompile(`(?i)(?:商品番号|商品コード|製品番号|製品コード|型番|品番|注文番号|参照番号|管理番号|伝票番号|電話番号|電話|fax|tel|phone|sku|part[ \t]*(?:number|no\.?)|product[ \t]*(?:code|id)|reference|ref|ticket|version)[ \t]*[:=#][ \t]*(?:〒[ \t]*)?$`)
	japanesePrefecture     = regexp.MustCompile(`^[ \t]*(?:\r?\n[ \t]*)?(?:北海道|青森県|岩手県|宮城県|秋田県|山形県|福島県|茨城県|栃木県|群馬県|埼玉県|千葉県|東京都|神奈川県|新潟県|富山県|石川県|福井県|山梨県|長野県|岐阜県|静岡県|愛知県|三重県|滋賀県|京都府|大阪府|兵庫県|奈良県|和歌山県|鳥取県|島根県|岡山県|広島県|山口県|徳島県|香川県|愛媛県|高知県|福岡県|佐賀県|長崎県|熊本県|大分県|宮崎県|鹿児島県|沖縄県)[ \t]*[一-鿿ぁ-ゖァ-ヺー]{1,24}[市区町村]`)
)

func japanesePostalBoundary(s string, i, j int) bool {
	before, _ := utf8.DecodeLastRuneInString(s[:i])
	after, _ := utf8.DecodeRuneInString(s[j:])
	asciiWord := func(r rune) bool { return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r == '_' }
	if unicode.IsNumber(before) || unicode.IsNumber(after) || asciiWord(before) || asciiWord(after) {
		return false
	}
	// Reject substrings of longer identifiers, phones, paths and email addresses.
	if strings.ContainsRune("@/-‐‑‒–—−ー", before) || strings.ContainsRune("@/-‐‑‒–—−ー", after) {
		return false
	}
	if after == '.' && j+1 < len(s) {
		next, _ := utf8.DecodeRuneInString(s[j+1:])
		if unicode.IsLetter(next) || unicode.IsNumber(next) {
			return false
		}
	}
	return true
}

func japanesePostalContext(s string, i, j int) bool {
	// Bound cue lookback so repeated lookalikes on a long line stay inexpensive.
	start := max(0, i-256)
	for start < i && !utf8.RuneStart(s[start]) {
		start++
	}
	local := s[start:i]
	line := strings.LastIndexByte(local, '\n') + 1
	prefix := local[line:]
	if japaneseNonPostalField.MatchString(prefix) {
		return false
	}
	if japanesePostalCue.MatchString(prefix) {
		return true
	}
	if strings.TrimSpace(prefix) == "" && line > 0 {
		previous := strings.TrimSuffix(local[:line-1], "\r")
		if japanesePostalCue.MatchString(previous) && !japaneseNonPostalField.MatchString(previous) {
			return true
		}
	}
	if strings.TrimSpace(prefix) == "" {
		if start != 0 && line == 0 {
			return false
		}
	} else if !japaneseAddressCue.MatchString(prefix) {
		return false
	}
	return japanesePrefecture.MatchString(s[j:])
}

func japanesePostalSpans(s string) [][2]int {
	var spans [][2]int
	for _, match := range japanesePostalPattern.FindAllStringIndex(s, -1) {
		i, j := match[0], match[1]
		if japanesePostalBoundary(s, i, j) && japanesePostalContext(s, i, j) {
			spans = append(spans, [2]int{i, j})
		}
	}
	return spans
}
