package pii

import (
	"context"
	"errors"
	"reflect"
	"strconv"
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

// The whole local part must be masked, but not the syntax around an address.
func TestStructuredDetectorEmailLocalPart(t *testing.T) {
	tests := []struct {
		name, text string
		want       []string
	}{
		{"ampersand", "ask tom&jerry@example.com now", []string{"tom&jerry@example.com"}},
		{"bounce address", "bounce+user=corp.com@x.org bounces-12-user=corp.com@x.org", []string{"bounce+user=corp.com@x.org", "bounces-12-user=corp.com@x.org"}},
		{"bounce address in url", "https://h.io/u/bounce+user=corp.com@x.org?to=bounce+user=corp.com@x.org", []string{"bounce+user=corp.com@x.org", "bounce+user=corp.com@x.org"}},
		{"slash", "dept/tom@example.com customer/department=shipping@example.com", []string{"dept/tom@example.com", "customer/department=shipping@example.com"}},
		{"combining marks", "zoe\u0301@example.org zoe\u0301@e\u0301quipe.cafe\u0301", []string{"zoe\u0301@example.org", "zoe\u0301@e\u0301quipe.cafe\u0301"}},
		{"mark is not a letter", "a@b.c\u0301", nil},
		{"mark of a preceding symbol", "\u2764\ufe0ftom@example.com", []string{"tom@example.com"}},
		{"key value", "email=tom@example.com email='tom@example.com' --user-email=tom.smith@example.com", []string{"tom@example.com", "tom@example.com", "tom.smith@example.com"}},
		{"url query", "https://host/path?email=tom@example.com&x=1 https://host/p?a=1&user-email=tom.smith@example.com", []string{"tom@example.com", "tom.smith@example.com"}},
		{"slash in query value", "https://host/p?email=a/b@example.com&next=/u/tom@example.com", []string{"a/b@example.com", "tom@example.com"}},
		{"url path", "https://host/users/tom@example.com/x /users/tom@example.com https://tom@example.com/ https://host/#tom@example.com", []string{"tom@example.com", "tom@example.com", "tom@example.com", "tom@example.com"}},
		{"mailto", "mailto:tom@example.com?cc=ann@example.com", []string{"tom@example.com", "ann@example.com"}},
		{"delimiters", "'tom@example.com' {tom@example.com} `tom@example.com` **tom@example.com** |tom@example.com| ~~tom@example.com~~", []string{"tom@example.com", "tom@example.com", "tom@example.com", "tom@example.com", "tom@example.com", "tom@example.com"}},
		{"joined addresses", "a@x.com/b@y.com to=a@x.com&cc=b@y.com a@x.com|b@y.com", []string{"a@x.com", "b@y.com", "a@x.com", "b@y.com", "a@x.com", "b@y.com"}},
		{"pipe-delimited fields", "id|name|tom@example.com|active 42|tom&jerry@example.com", []string{"tom@example.com", "tom&jerry@example.com"}},
		{"no local part", "{}@example.com email=@example.com /@example.com", nil},
	}
	// Every RFC 5322 atom character except =, which ends a key here, and |, which
	// separates fields.
	for _, c := range "!#$%&'*+/?^_`{}~-" {
		address := "a" + string(c) + "b@example.org"
		tests = append(tests, struct {
			name, text string
			want       []string
		}{"atom character " + string(c), "to " + address, []string{address}})
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: tc.text})
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, e := range out.Entities {
				if e.Label != "EMAIL" || tc.text[e.StartPos:e.EndPos] != e.Text {
					t.Fatalf("bad entity %+v", e)
				}
				got = append(got, e.Text)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

// A card in the syntax before an address is still a card.
func TestStructuredDetectorCardBeforeEmailKey(t *testing.T) {
	out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: "card=4111111111111111&email=tom@example.com"})
	if err != nil || len(out.Entities) != 2 || out.Entities[0].Text != "4111111111111111" || out.Entities[1].Text != "tom@example.com" {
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

// An earlier candidate that overlaps a valid card must not leave any of the
// card's digits visible. 4555555555555 is a Luhn-valid 13-digit Visa number.
func TestStructuredDetectorOverlappingCards(t *testing.T) {
	type want = [][2]string
	card := func(s string) [2]string { return [2]string{"CREDITCARDNUMBER", s} }
	tests := []struct {
		name, text string
		want       want
	}{
		{"spaces", "4 5555 5555 5555 4444", want{card("4 5555 5555 5555 4444")}},
		{"hyphens", "4-5555-5555-5555-4444", want{card("4-5555-5555-5555-4444")}},
		{"mixed separators", "4 5555-5555-5555-4444", want{card("4 5555-5555-5555-4444")}},
		{"nonbreaking spaces", "4\u00a05555\u00a05555\u00a05555\u00a04444", want{card("4\u00a05555\u00a05555\u00a05555\u00a04444")}},
		{"fullwidth", "４　５５５５　５５５５　５５５５　４４４４", want{card("４　５５５５　５５５５　５５５５　４４４４")}},
		{"in prose with expiry", "qty 4 5555 5555 5555 4444 12/27.", want{card("4 5555 5555 5555 4444")}},
		{"running into email", "4 5555 5555 5555 4444@example.org", want{card("4 5555 5555 5555 4444@example.org")}},
		{"13-digit visa", "Visa 4222222222222, 4222 2222 2222 2", want{card("4222222222222"), card("4222 2222 2222 2")}},
		{"13-digit visa then number", "4555555555555 4444", want{card("4555555555555")}},
		{"grouped cards stay separate", "4111 1111 1111 1111 5555 5555 5555 4444", want{card("4111 1111 1111 1111"), card("5555 5555 5555 4444")}},
		{"iban lookalike over card", "BE84 4111 1111 1111 1111", want{card("BE84 4111 1111 1111 1111")}},
		{"card lookalike inside iban", "ES65 4111 1111 1111 1111 0000", want{{"IBAN", "ES65 4111 1111 1111 1111 0000"}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: tc.text})
			if err != nil {
				t.Fatal(err)
			}
			var got want
			for _, e := range out.Entities {
				if tc.text[e.StartPos:e.EndPos] != e.Text {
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

func BenchmarkStructuredDetectorDigitGroups(b *testing.B) {
	d := NewStructuredDetector()
	for _, n := range []int{1000, 10000} {
		input := DetectorInput{Text: strings.Repeat("4 5555 5555 5555 4444 ", n)}
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			for b.Loop() {
				if _, err := d.Detect(b.Context(), input); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Punctuation and markup that touch a card or IBAN must not hide it.
func TestStructuredDetectorIdentifierContext(t *testing.T) {
	tests := []struct {
		name, text string
		want       []string
	}{
		{"non-breaking hyphen", "4111\u20111111\u20111111\u20111111 DE89\u20113704\u20110044\u20110532\u20110130\u201100", []string{"4111\u20111111\u20111111\u20111111", "DE89\u20113704\u20110044\u20110532\u20110130\u201100"}},
		{"other dashes", "4111\u20101111\u20121111\u20131111 4111\u22121111\u22121111\u22121111", []string{"4111\u20101111\u20121111\u20131111", "4111\u22121111\u22121111\u22121111"}},
		{"narrow spaces", "4111\u20091111\u20071111\u20091111", []string{"4111\u20091111\u20071111\u20091111"}},
		{"underscores", "_4111111111111111_ card_4111111111111111 _GB82WEST12345698765432_", []string{"4111111111111111", "4111111111111111", "GB82WEST12345698765432"}},
		{"list number", "1.4111 1111 1111 1111", []string{"4111 1111 1111 1111"}},
		{"fraction", "0.4532015112830366 1.4111111111111111", nil},
		{"escaped newline", `{"a":"Hi\n4111111111111111\tDE89370400440532013000\r4111 1111 1111 1111"}`, []string{"4111111111111111", "DE89370400440532013000", "4111 1111 1111 1111"}},
		{"lowercase iban after backslash", `\nl91abna0417164300`, []string{"nl91abna0417164300"}},
		{"letters still join", "n4111111111111111 4111111111111111n", nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := NewStructuredDetector().Detect(t.Context(), DetectorInput{Text: tc.text})
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, e := range out.Entities {
				if tc.text[e.StartPos:e.EndPos] != e.Text {
					t.Fatalf("bad entity %+v", e)
				}
				got = append(got, e.Text)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}
