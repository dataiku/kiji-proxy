//go:build integration && onnx

package pii

import (
	"context"
	"reflect"
	"strings"
	"sync"
	"testing"
)

// Exercise first-use initialization concurrently and check that a short request
// cannot observe another request's padding, logits or translated byte offsets.
func TestDynamicPaddingParity(t *testing.T) {
	skipIfNoONNX(t)
	load := func(flag string) *ONNXModelDetectorSimple {
		t.Helper()
		t.Setenv("ONNX_DYNAMIC_PADDING", flag)
		d, err := NewONNXModelDetectorSimple(testModelPath, testTokenizerPath)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := d.Close(); err != nil {
				t.Error(err)
			}
		})
		if d.dynamicPadding != (flag == "true") {
			t.Fatal("unexpected padding configuration")
		}
		return d
	}
	fixed := load("")
	inputs := []DetectorInput{
		{Text: ""},
		{Text: "Hello"},
		{Text: "Write to alice@example.org about the appointment."},
		{Text: "送信先は bob@example.org です。"},
		{Text: "연락처: cathy@example.org", EntityConfidenceThreshold: 0.9},
		{Text: strings.Repeat(" sample", 560) + " end@example.org"},
	}
	type span struct {
		begin, end int
		label      string
	}
	run := func(d *ONNXModelDetectorSimple, x DetectorInput) []span {
		out, err := d.Detect(context.Background(), x)
		if err != nil {
			t.Error(err)
			return nil
		}
		var spans []span
		for _, e := range out.Entities {
			if e.StartPos < 0 || e.EndPos > len(x.Text) || e.EndPos <= e.StartPos || x.Text[e.StartPos:e.EndPos] != e.Text {
				t.Error("invalid entity offsets")
				return nil
			}
			spans = append(spans, span{e.StartPos, e.EndPos, e.Label})
		}
		return spans
	}
	expected := make([][]span, len(inputs))
	for i, x := range inputs {
		expected[i] = run(fixed, x)
	}
	if len(expected[2]) == 0 || len(expected[5]) == 0 {
		t.Fatal("missing short or multi-chunk probe")
	}
	if err := fixed.Close(); err != nil {
		t.Fatal(err)
	}
	dynamic := load("true")
	for range 2 {
		var wg sync.WaitGroup
		for i, x := range inputs {
			wg.Go(func() {
				if !reflect.DeepEqual(run(dynamic, x), expected[i]) {
					t.Errorf("span mismatch for probe %d", i)
				}
			})
		}
		wg.Wait()
	}
	if dynamic.fixedOnly.Load() {
		t.Fatal("expected variable-length inference without fallback")
	}
	if err := dynamic.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := dynamic.Detect(context.Background(), inputs[1]); err == nil {
		t.Error("expected closed detector to reject work")
	}
}
