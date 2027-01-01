package pii

import (
	"errors"
	"slices"
	"testing"
)

func TestPaddingPolicy(t *testing.T) {
	for _, tc := range []struct {
		name                     string
		dynamic                  bool
		rejectShort, rejectFixed bool
		want                     []int
	}{
		{"default", false, false, false, []int{512, 512, 512}},
		{"dynamic", true, false, false, []int{4, 512, 65}},
		{"fixed export", true, true, false, []int{4, 512, 512, 512}},
		{"both fail", true, true, true, []int{4, 512, 512, 65, 512}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &ONNXModelDetectorSimple{dynamicPadding: tc.dynamic}
			var calls []int
			failure := errors.New("inference failed")
			for _, tokens := range []int{4, 512, 65} {
				got, err := d.runPadded(tokens, func(n int) ([]Entity, error) {
					calls = append(calls, n)
					if (n < 512 && tc.rejectShort) || (n == 512 && tc.rejectFixed) {
						return nil, failure
					}
					return []Entity{{Label: "EMAIL"}}, nil
				})
				if tc.rejectFixed {
					if !errors.Is(err, failure) {
						t.Fatalf("lost error: %v", err)
					}
				} else if err != nil || len(got) != 1 || got[0].Label != "EMAIL" {
					t.Fatalf("got %v, %v", got, err)
				}
			}
			if !slices.Equal(calls, tc.want) {
				t.Fatalf("got shapes %v, want %v", calls, tc.want)
			}
		})
	}
}
