package pii

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestStructuredDetector(t *testing.T) {
	type want = [][2]string
	card := func(s string) [2]string { return [2]string{"CREDITCARDNUMBER", s} }
	iban := func(s string) [2]string { return [2]string{"IBAN", s} }
	email := func(s string) [2]string { return [2]string{"EMAIL", s} }
	tests := []struct {
		name, text string
		want       want
	}{
		{"emails", "Email <new.user+tag@example.org>, HELP@mail.example.co.uk. Or 'o'brien@example.com'", want{email("new.user+tag@example.org"), email("HELP@mail.example.co.uk"), email("o'brien@example.com")}},
		{"accented email", "L'adresse zoé@équipe.example.org", want{email("zoé@équipe.example.org")}},
		{"email next to cjk", "連絡先：info@example.orgまで", want{email("info@example.org")}},
		{"email with card digits", "4111111111111111@example.org 4111111111111111+tag@example.org user.4111111111111111.tag@example.org", want{email("4111111111111111@example.org"), email("4111111111111111+tag@example.org"), email("user.4111111111111111.tag@example.org")}},
		{"card running into email", "4111 1111 1111 1111@example.org", want{card("4111 1111 1111 1111@example.org")}},
		{"card between emails", "a@example.org 4111111111111111 b@example.org", want{email("a@example.org"), card("4111111111111111"), email("b@example.org")}},
		{"card before at sign", "4111111111111111@localhost", want{card("4111111111111111")}},
		{"whole email token", "user@example.com2 user@example.org_old user@example.co-uk foo@bar@example.org user@example.xn--p1ai", want{email("user@example.com2"), email("user@example.org_old"), email("user@example.co-uk"), email("foo@bar@example.org"), email("user@example.xn--p1ai")}},
		{"email in markup", "_user@example.com_ **user@example.com** -user@example.com", want{email("_user@example.com"), email("user@example.com"), email("user@example.com")}},
		{"malformed emails stay masked", "a..b@example.org bad@-ex.org bad@ex-.org .a@example.org", want{email("a..b@example.org"), email("bad@-ex.org"), email("bad@ex-.org"), email("a@example.org")}},
		{"email lookalikes", "@mention; root@localhost; x@y; a@b.c; 5 @ 3.50; user at example.org", nil},
		{"mixed order", "4111111111111111 a@example.org GB82WEST12345698765432", want{card("4111111111111111"), email("a@example.org"), iban("GB82WEST12345698765432")}},
		{"networks", "Visa 4111 1111 1111 1111; AMEX 378282246310005; MC 5555-5555-5555-4444", want{card("4111 1111 1111 1111"), card("378282246310005"), card("5555-5555-5555-4444")}},
		{"card then expiry", "4111 1111 1111 1111 12/27", want{card("4111 1111 1111 1111")}},
		{"card then cvv", "4111111111111111 123", want{card("4111111111111111")}},
		{"number before card", "2 4111 1111 1111 1111", want{card("4111 1111 1111 1111")}},
		{"consecutive cards", "4111111111111111 5555555555554444", want{card("4111111111111111"), card("5555555555554444")}},
		{"nonbreaking spaces", "4111\u00a01111\u00a01111\u00a01111", want{card("4111\u00a01111\u00a01111\u00a01111")}},
		{"fullwidth card", "カード４１１１　１１１１　１１１１　１１１１です", want{card("４１１１　１１１１　１１１１　１１１１")}},
		{"decimal fraction", "score 0.4532015112830366, 12.4111111111111111", nil},
		{"card after punctuation", "No.4111111111111111 1,4242424242424242 .5555555555554444", want{card("4111111111111111"), card("4242424242424242"), card("5555555555554444")}},
		{"card lookalikes", "4111111111111112, 0000000000000000, 41111111111111110000, ABC4111111111111111X, 2026-03-30", nil},
		{"ibans", "DE89 3704 0044 0532 0130 00; fr14 2004 1010 0505 0001 3m02 606; ES9121000418450200051332.", want{iban("DE89 3704 0044 0532 0130 00"), iban("fr14 2004 1010 0505 0001 3m02 606"), iban("ES9121000418450200051332")}},
		{"hyphenated iban", "DE89-3704-0044-0532-0130-00", want{iban("DE89-3704-0044-0532-0130-00")}},
		{"iban then bic", "GB82WEST12345698765432 BIC WESTGB2L", want{iban("GB82WEST12345698765432")}},
		{"iban next to cjk", "口座GB82WEST12345698765432です", want{iban("GB82WEST12345698765432")}},
		{"iban lookalikes", "DE00 3704 0044 0532 0130 00; DE89 3704 0044 0532 0130 01; DE893704004405320130001; GB82WEST1234569876543; SKU-BRANCHGB82WEST12345698765432; ZZ82WEST12345698765432", nil},
		{"prose is not an iban", "be 18 minutes early, be 50 dollars total, be 24 hours earlier, be 28 items in stock, at 98 south first street", nil},
		{"iban check digits", "DE0T370400440532013001", nil},
		{"misplaced iban separators", "D E89 3704 0044 0532 0130 00; DE 89 3704 0044 0532 0130 00; DE89 37 04 0044 0532 0130 00", nil},
		{"invalid utf8", "\xff4111111111111111\xff", want{card("4111111111111111")}},
		{"truncated", "GB82 WEST", nil},
		{"empty", "", nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: tc.text})
			if err != nil {
				t.Fatal(err)
			}
			var got want
			for _, e := range out.Entities {
				if tc.text[e.StartPos:e.EndPos] != e.Text || e.Confidence != 1 {
					t.Fatalf("bad entity %+v", e)
				}
				got = append(got, [2]string{e.Label, e.Text})
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("got %v, want %v", got, tc.want)
			}
		})
	}
}

// A model prediction that cuts a card short or runs past it must not leave any
// of the card visible, and the rule supplies the label.
func TestStructuredDetectorMergesWithModel(t *testing.T) {
	const text = "Pay 4111 1111 1111 1111 now"
	for _, model := range []Entity{
		{Text: text[4:13], Label: "PHONENUMBER", StartPos: 4, EndPos: 13, Confidence: .9},
		{Text: text[9:], Label: "PHONENUMBER", StartPos: 9, EndPos: len(text), Confidence: .9},
	} {
		d := NewCompositeDetector(&fakeDetector{entities: []Entity{model}}, NewStructuredDetector())
		out, err := d.Detect(t.Context(), DetectorInput{Text: text})
		if err != nil {
			t.Fatal(err)
		}
		if len(out.Entities) != 1 || out.Entities[0].StartPos != 4 || out.Entities[0].EndPos != max(23, model.EndPos) || out.Entities[0].Label != "CREDITCARDNUMBER" {
			t.Errorf("model %+v: got %+v", model, out.Entities)
		}
	}
}

func TestStructuredDetectorControls(t *testing.T) {
	d := NewStructuredDetector()
	input := DetectorInput{Text: "4111111111111111 GB82WEST12345698765432"}
	count := func(want int) {
		t.Helper()
		out, err := d.Detect(t.Context(), input)
		if err != nil || len(out.Entities) != want {
			t.Fatalf("got %+v, %v; want %d entities", out.Entities, err, want)
		}
	}
	count(2)
	input.DisabledEntities = map[string]struct{}{"IBAN": {}}
	count(1)
	input.DisabledEntities = nil
	d.SetEntityConfidenceThreshold(1.1)
	count(0)
	input.EntityConfidenceThreshold = 1
	count(2)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := d.Detect(ctx, input); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

// Turning emails off must not hide a card inside one.
func TestStructuredDetectorDisabledEmailKeepsCard(t *testing.T) {
	out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{
		Text:             "4111111111111111+tag@example.org",
		DisabledEntities: map[string]struct{}{"EMAIL": {}},
	})
	if err != nil || len(out.Entities) != 1 || out.Entities[0].Text != "4111111111111111" || out.Entities[0].Label != "CREDITCARDNUMBER" {
		t.Fatalf("got %+v, %v", out.Entities, err)
	}
}

func BenchmarkStructuredDetector(b *testing.B) {
	input := DetectorInput{Text: strings.Repeat("Order 4111-1111 DE12 3456 x @y a.b.c-d; be 18 minutes early; ", 1000)}
	d := NewStructuredDetector()
	for b.Loop() {
		if _, err := d.Detect(b.Context(), input); err != nil {
			b.Fatal(err)
		}
	}
}
