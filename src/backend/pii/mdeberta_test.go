package pii

import (
	"os"
	"testing"

	detectors "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
)

func TestMDeBERTaRequiresInventory(t *testing.T) {
	if _, err := NewMDeBERTaManager(t.TempDir()); err == nil {
		t.Fatal("accepted missing inventory")
	}
}

func TestMDeBERTaInference(t *testing.T) {
	dir := os.Getenv("KIJI_MDEBERTA_TEST_DIR")
	if dir == "" {
		t.Skip("set KIJI_MDEBERTA_TEST_DIR to the verified model directory")
	}
	mm, err := NewMDeBERTaManager(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer mm.Close()
	if !mm.IsHealthy() {
		t.Fatal("pinned model is unhealthy")
	}
	if err := mm.ReloadModel(t.TempDir()); err == nil {
		t.Fatal("accepted unverified reload")
	}
	d, err := mm.GetDetector()
	if err != nil {
		t.Fatal(err)
	}
	out, err := d.Detect(t.Context(), detectors.DetectorInput{Text: "4111 1111 1111 1111 / contact@example.org"})
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, e := range out.Entities {
		seen[e.Label] = true
	}
	if !seen["CREDITCARDNUMBER"] || !seen["EMAIL"] {
		t.Fatalf("missing structured labels, found %v", seen)
	}
}
