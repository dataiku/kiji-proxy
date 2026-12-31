package pii

import (
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestJapanesePostalContextAndOffsets(t *testing.T) {
	tests := []struct{ name, text, want string }{
		{"postal_mark", "🧾 〒104-0061", "104-0061"},
		{"fullwidth", "送付先：〒１０４－００６１", "１０４－００６１"},
		{"wide_space", "〒　１０４００６１", "１０４００６１"},
		{"unicode_dash", "〒104−0061", "104−0061"},
		{"spaced_dash", "〒104 - 0061", "104 - 0061"},
		{"label", "郵便番号：104-0061", "104-0061"},
		{"english_japan_label", "Japanese postal code: 1040061", "1040061"},
		{"label_digits", "郵便番号(7桁):1040061", "1040061"},
		{"label_newline", "郵便番号:\r\n104-0061", "104-0061"},
		{"bare_with_address", "104-0061\n東京都中央区銀座", "104-0061"},
		{"bare_unhyphenated", "1040061 東京都中央区銀座", "1040061"},
		{"address_field", "配送先:104-0061東京都中央区銀座", "104-0061"},
		{"kyoto", "604-0000 京都府京都市中京区", "604-0000"},
		{"hokkaido", "060-0000 北海道札幌市中央区", "060-0000"},
		{"bare_ambiguous", "104-0061", ""},
		{"sku", "商品コード: 104-0061", ""},
		{"sku_with_address", "商品コード:104-0061 東京都中央区", ""},
		{"marked_sku", "商品コード:〒104-0061", ""},
		{"phone", "電話番号:104-0061", ""},
		{"phone_with_address", "電話番号:104-0061 東京都中央区", ""},
		{"reference", "Reference:104-0061", ""},
		{"nearby_mention", "郵便番号は空欄です。参照番号:104-0061", ""},
		{"negation", "郵便番号ではない番号:104-0061", ""},
		{"prefecture_only", "104-0061 東京都の統計", ""},
		{"unqualified_prose", "値は104-0061 東京都中央区です", ""},
		{"prefix_digit", "〒9104-0061", ""},
		{"suffix_digit", "〒104-00612", ""},
		{"prefix_letter", "〒A104-0061", ""},
		{"suffix_letter", "〒104-0061A", ""},
		{"longer_number", "〒104-0061-92", ""},
		{"email", "〒104-0061@example.invalid", ""},
		{"url", "https://example.invalid/104-0061", ""},
		{"wrong_grouping", "〒1040-061", ""},
		{"foreign_seven_digits", "Postal code:1040061", ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: tc.text})
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, e := range out.Entities {
				if e.Label == "ZIP" {
					if !utf8.ValidString(e.Text) || tc.text[e.StartPos:e.EndPos] != e.Text || e.Confidence != 1 {
						t.Fatal("invalid original UTF-8 range")
					}
					got = append(got, e.Text)
				}
			}
			if tc.want == "" {
				if len(got) != 0 {
					t.Fatalf("unexpected postal detection %v", got)
				}
			} else if !reflect.DeepEqual(got, []string{tc.want}) {
				t.Fatalf("got %v want %q", got, tc.want)
			}
		})
	}
}

func TestJapanesePostalProfilesDuplicatesAndOverlap(t *testing.T) {
	d := NewStructuredDetector()
	if !slices.Contains(d.EntityTypes(), "ZIP") {
		t.Fatal("ZIP missing from supported labels")
	}
	text := "〒104-0061 と 〒１０４－００６１"
	input := DetectorInput{Text: text}
	out, err := d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 2 {
		t.Fatalf("duplicates: %v %v", out, err)
	}
	input.DisabledEntities = map[string]struct{}{"ZIP": {}}
	out, err = d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 0 {
		t.Fatal("disabled ZIP was detected")
	}
	input.DisabledEntities = nil
	d.SetEntityConfidenceThreshold(1.1)
	out, err = d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 0 {
		t.Fatal("threshold not honored")
	}
	input.EntityConfidenceThreshold = 1
	out, err = d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 2 {
		t.Fatal("profile threshold override failed")
	}
	text = "🧾住所〒104-0061東京都中央区"
	model := []Entity{{StartPos: 4, EndPos: len(text), Text: text[4:], Label: "STREET"}}
	rule, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: text})
	if err != nil || len(rule.Entities) != 1 {
		t.Fatal("missing postal rule")
	}
	merged := overlayStructured(text, model, rule.Entities)
	protected := make([]bool, len(text))
	for _, e := range merged {
		if !utf8.ValidString(e.Text) || text[e.StartPos:e.EndPos] != e.Text {
			t.Fatal("invalid split")
		}
		for i := e.StartPos; i < e.EndPos; i++ {
			protected[i] = true
		}
	}
	for i := 4; i < len(text); i++ {
		if !protected[i] {
			t.Fatal("overlap disclosed original bytes")
		}
	}
}

func BenchmarkJapanesePostalManyLookalikes(b *testing.B) {
	text := strings.Repeat("製品番号:123-4567; ", 1000)
	for b.Loop() {
		japanesePostalSpans(text)
	}
}
