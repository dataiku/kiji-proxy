package pii

import (
	"context"
	"math/rand"
	"reflect"
	"testing"
	"unicode/utf8"
)

func TestOverlapCoverage(t *testing.T) {
	text := "01234567890123456789"
	tests := []struct {
		name  string
		spans []Entity
		want  [][2]int
	}{
		{"Spanish card prefix", []Entity{{Label: "CREDITCARDNUMBER", StartPos: 0, EndPos: 1, Confidence: .698276}, {Label: "IBAN", StartPos: 0, EndPos: 20, Confidence: .678025}}, [][2]int{{0, 20}}},
		{"nested", []Entity{{Label: "IBAN", StartPos: 0, EndPos: 20, Confidence: .5}, {Label: "PHONENUMBER", StartPos: 4, EndPos: 14, Confidence: .9}}, [][2]int{{0, 20}}},
		{"crossing", []Entity{{Label: "IBAN", StartPos: 0, EndPos: 12, Confidence: .8}, {Label: "PHONENUMBER", StartPos: 8, EndPos: 20, Confidence: .9}}, [][2]int{{0, 20}}},
		{"chain", []Entity{{Label: "IBAN", StartPos: 0, EndPos: 8, Confidence: .9}, {Label: "PHONENUMBER", StartPos: 6, EndPos: 14, Confidence: .6}, {Label: "TAXNUM", StartPos: 12, EndPos: 20, Confidence: .7}}, [][2]int{{0, 20}}},
		{"equal confidence", []Entity{{Label: "IBAN", StartPos: 0, EndPos: 15, Confidence: .8}, {Label: "PHONENUMBER", StartPos: 5, EndPos: 20, Confidence: .8}}, [][2]int{{0, 20}}},
		{"adjacent", []Entity{{Label: "IBAN", StartPos: 0, EndPos: 10, Confidence: .8}, {Label: "PHONENUMBER", StartPos: 10, EndPos: 20, Confidence: .9}}, [][2]int{{0, 10}, {10, 20}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for i := range tt.spans {
				e := &tt.spans[i]
				e.Text = text[e.StartPos:e.EndPos]
			}
			initial := append([]Entity(nil), tt.spans...)
			var reference []Entity
			for seed := int64(0); seed < 24; seed++ {
				shuffled := append([]Entity(nil), tt.spans...)
				rand.New(rand.NewSource(seed)).Shuffle(len(shuffled), func(i, j int) { shuffled[i], shuffled[j] = shuffled[j], shuffled[i] })
				// Both one-chunk and cross-detector calls must normalize overlaps.
				groups := [][]Entity{shuffled}
				if seed%2 == 1 {
					groups = nil
					for _, e := range shuffled {
						groups = append(groups, []Entity{e})
					}
				}
				got := mergeChunkEntities(groups, text)
				if seed == 0 {
					reference = got
				} else if !reflect.DeepEqual(got, reference) {
					t.Fatal("order-dependent merge")
				}
				if len(got) != len(tt.want) {
					t.Fatalf("got %v", got)
				}
				for i, e := range got {
					if e.StartPos != tt.want[i][0] || e.EndPos != tt.want[i][1] || e.Text != text[e.StartPos:e.EndPos] {
						t.Fatalf("invalid merged span %+v", e)
					}
				}
				if !reflect.DeepEqual(got, mergeChunkEntities([][]Entity{got}, text)) {
					t.Fatal("merge is not idempotent")
				}
			}
			if !reflect.DeepEqual(initial, tt.spans) {
				t.Fatal("input mutated")
			}
		})
	}
}

func TestOverlapUnionProperty(t *testing.T) {
	text := "abcdefghijklmnopqrstuvwxyz0123456789"
	rng := rand.New(rand.NewSource(613))
	for trial := 0; trial < 500; trial++ {
		want := make([]bool, len(text))
		var groups [][]Entity
		for i := 0; i < 1+rng.Intn(20); i++ {
			a := rng.Intn(len(text))
			b := a + 1 + rng.Intn(len(text)-a)
			e := Entity{Text: text[a:b], Label: []string{"IBAN", "PHONENUMBER", "CREDITCARDNUMBER"}[rng.Intn(3)], StartPos: a, EndPos: b, Confidence: .25 + rng.Float64()*.75}
			groups = append(groups, []Entity{e})
			for p := a; p < b; p++ {
				want[p] = true
			}
		}
		got := make([]bool, len(text))
		prev := 0
		for _, e := range mergeChunkEntities(groups, text) {
			if e.StartPos < prev {
				t.Fatal("output overlaps")
			}
			prev = e.EndPos
			for p := e.StartPos; p < e.EndPos; p++ {
				got[p] = true
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatal("sensitive union changed")
		}
	}
}

func TestOverlapDisabledBeforeMerge(t *testing.T) {
	text := "01234567890123456789"
	short := Entity{Text: text[:1], Label: "CREDITCARDNUMBER", StartPos: 0, EndPos: 1, Confidence: .9}
	long := Entity{Text: text, Label: "IBAN", StartPos: 0, EndPos: 20, Confidence: .6}
	for _, disabled := range []string{"IBAN", "CREDITCARDNUMBER"} {
		c := NewCompositeDetector(&fakeDetector{entities: []Entity{short, long}})
		out, err := c.Detect(context.Background(), DetectorInput{Text: text, DisabledEntities: map[string]struct{}{disabled: {}}})
		if err != nil || len(out.Entities) != 1 {
			t.Fatalf("got %+v, %v", out, err)
		}
		want := long
		if disabled == "IBAN" {
			want = short
		}
		if out.Entities[0] != want {
			t.Fatalf("disabled label affected union: got %+v want %+v", out.Entities[0], want)
		}
	}
}

func TestOverlapUTF8(t *testing.T) {
	text := "前李민서é後"
	a := len("前")
	b := len("前李민서é")
	in := []Entity{{Label: "SURNAME", Text: "李민", StartPos: a, EndPos: len("前李민"), Confidence: .9}, {Label: "FIRSTNAME", Text: "민서é", StartPos: len("前李"), EndPos: b, Confidence: .7}}
	got := mergeChunkEntities([][]Entity{in}, text)
	if len(got) != 1 || got[0].Text != "李민서é" || !utf8.ValidString(got[0].Text) {
		t.Fatalf("bad UTF-8 union: %+v", got)
	}
}
