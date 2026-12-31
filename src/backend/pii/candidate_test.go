package pii

import (
	detectors "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
	"os"
	"testing"
)

func TestCandidateRequiresInventory(t *testing.T) {
	if _, err := NewCandidateManager(t.TempDir()); err == nil {
		t.Fatal("accepted missing inventory")
	}
}

func TestCandidateInference(t *testing.T) {
	dir := os.Getenv("KIJI_CANDIDATE_TEST_DIR")
	if dir == "" {
		t.Skip("set KIJI_CANDIDATE_TEST_DIR to a verified candidate")
	}
	mm, err := NewCandidateManager(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer mm.Close()
	if !mm.IsHealthy() {
		t.Fatal("candidate unhealthy")
	}
	if err := mm.ReloadModel(t.TempDir()); err == nil {
		t.Fatal("accepted unverified reload")
	}
	d, err := mm.GetDetector()
	if err != nil {
		t.Fatal(err)
	}
	out, err := d.Detect(t.Context(), detectors.DetectorInput{Text: "〒100-0001 / contact@example.org"})
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, e := range out.Entities {
		seen[e.Label] = true
	}
	if !seen["ZIP"] || !seen["EMAIL"] {
		t.Fatalf("missing structured labels, found %v", seen)
	}
}
