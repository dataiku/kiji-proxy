package pii

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestStructuredConformance(t *testing.T) {
	data, err := os.ReadFile("testdata/structured.json")
	if err != nil {
		t.Fatal(err)
	}
	var rows []struct {
		Text string
		Want [][2]string
	}
	if err := json.Unmarshal(data, &rows); err != nil {
		t.Fatal(err)
	}
	d := NewStructuredDetector()
	for _, row := range rows {
		out, err := d.Detect(t.Context(), DetectorInput{Text: row.Text})
		if err != nil {
			t.Fatal(err)
		}
		got := make([][2]string, 0, len(out.Entities))
		last := 0
		for _, e := range out.Entities {
			if e.StartPos < last || e.StartPos >= e.EndPos || row.Text[e.StartPos:e.EndPos] != e.Text || e.Confidence != 1 {
				t.Fatalf("Bad entity %+v", e)
			}
			last = e.EndPos
			got = append(got, [2]string{e.Label, e.Text})
		}
		if !reflect.DeepEqual(got, row.Want) {
			t.Errorf("%q: got %v, want %v", row.Text, got, row.Want)
		}
	}
}

func TestEmbeddedIBAN(t *testing.T) {
	const iban = "GB82WEST12345698765432"
	grouped := "GB82 WEST 1234 5698 7654 32"
	wide := strings.Map(func(r rune) rune {
		if r >= 0x21 && r <= 0x7e {
			return r + 0xfee0
		}
		return r
	}, ":25:BRANCH"+iban)
	tests := []struct {
		name, text, want string
	}{
		{"prefixed", ":25:BRANCH" + iban, iban},
		{"ordinary", "Bank: " + iban + ".", iban},
		{"crlf_indent", "🧾 明細\r\n\t:25:ABC123" + iban + " \t\r\n:28:next", iban},
		{"grouped", ":25:BRANCH" + grouped, grouped},
		{"fullwidth", wide, strings.TrimPrefix(wide, "：２５：ＢＲＡＮＣＨ")},
		{"max_field", ":25:" + strings.Repeat("A", 13) + iban, iban},
		{"too_long", ":25:" + strings.Repeat("A", 14) + iban, ""},
		{"invalid_checksum", ":25:BRANCHGB82WEST12345698765433", ""},
		{"invalid_country", ":25:BRANCHZZ82WEST12345698765432", ""},
		{"incomplete", ":25:BRANCH" + iban[:len(iban)-1], ""},
		{"longer_identifier", ":25:BRANCH" + iban + "X", ""},
		{"underscore", ":25:BRANCH" + iban + "_", ""},
		{"other_field", ":86:BRANCH" + iban, ""},
		{"prose", "The product :25:BRANCH" + iban, ""},
		{"product", "SKU-BRANCH" + iban, ""},
		{"punctuated_prefix", ":25:BRANCH/" + iban, iban}, // Existing ordinary boundary.
		{"trailing_content", ":25:BRANCH" + iban + "; SKU", ""},
		{"cjk_suffix", ":25:BRANCH" + iban + "参照", ""},
		{"unicode_prefix", ":25:参照" + iban, iban}, // Existing ordinary boundary.
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: tc.text})
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, e := range out.Entities {
				if e.Label != "IBAN" {
					continue
				}
				if !utf8.ValidString(e.Text) || tc.text[e.StartPos:e.EndPos] != e.Text {
					t.Fatal("invalid original offsets")
				}
				got = append(got, e.Text)
			}
			if tc.want == "" {
				if len(got) != 0 {
					t.Fatal("unexpected IBAN")
				}
			} else if !reflect.DeepEqual(got, []string{tc.want}) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func TestEmbeddedIBANProfileAndDuplicates(t *testing.T) {
	const iban = "GB82WEST12345698765432"
	d := NewStructuredDetector()
	input := DetectorInput{Text: ":25:BRANCH" + iban + "\n:25:OTHER" + iban}
	out, err := d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 2 {
		t.Fatalf("duplicates: %v %v", out, err)
	}
	input.DisabledEntities = map[string]struct{}{"IBAN": {}}
	out, err = d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 0 {
		t.Fatalf("disabled: %v %v", out, err)
	}
	input.DisabledEntities = nil
	d.SetEntityConfidenceThreshold(1.1)
	out, err = d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 0 {
		t.Fatalf("threshold: %v %v", out, err)
	}
	input.EntityConfidenceThreshold = 1
	out, err = d.Detect(t.Context(), input)
	if err != nil || len(out.Entities) != 2 {
		t.Fatalf("profile override: %v %v", out, err)
	}
}

func TestStructuredOverlay(t *testing.T) {
	text := "🧾X <name@example.org> M"
	model := &fakeDetector{entities: []Entity{{StartPos: 4, EndPos: len(text), Text: text[4:], Label: "PERSON"}}}
	d := NewCompositeDetector(model, NewStructuredDetector())
	input := DetectorInput{Text: text}
	out, err := d.Detect(t.Context(), input)
	if err != nil {
		t.Fatal(err)
	}
	if len(out.Entities) != 3 || out.Entities[0].Text != "X <" || out.Entities[1].Text != "name@example.org" || out.Entities[2].Text != "> M" {
		t.Fatalf("Uncovered fragment: %v", out.Entities)
	}
	input.DisabledEntities = map[string]struct{}{"EMAIL": {}}
	out, err = d.Detect(t.Context(), input)
	if err != nil || !reflect.DeepEqual(out.Entities, model.entities) {
		t.Fatalf("Disabled rule displaced the enabled model label: %v, %v", err, out)
	}
}

func TestStructuredThresholdAndCancellation(t *testing.T) {
	d := NewStructuredDetector()
	input := DetectorInput{Text: "a@example.org"}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := d.Detect(ctx, input); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	d.SetEntityConfidenceThreshold(1.1)
	if out, err := d.Detect(t.Context(), input); err != nil || len(out.Entities) != 0 {
		t.Fatalf("%v %v", err, out)
	}
	input.EntityConfidenceThreshold = 1
	if out, err := d.Detect(t.Context(), input); err != nil || len(out.Entities) != 1 {
		t.Fatalf("%v %v", err, out)
	}
}
