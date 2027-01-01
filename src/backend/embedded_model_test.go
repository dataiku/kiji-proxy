//go:build embed && !trained

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/dataiku/kiji-proxy/src/backend/pii"
	detectors "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
)

// TestEmbeddedModel runs the model that a packaged build ships. It needs the
// staged model (make stage-model) and UI (src/backend/frontend/dist).
func TestEmbeddedModel(t *testing.T) {
	dir := t.TempDir()
	if err := extractEmbeddedModelFiles(modelFiles, dir); err != nil {
		t.Fatal(err)
	}
	mm, err := pii.NewEmbeddedModelManager(dir, detectors.NewStructuredDetector())
	if err != nil {
		t.Fatal(err)
	}
	defer mm.Close()

	if name, hash := mm.GetModelIdentity(); name == "onnx-pii" || hash == "" {
		t.Errorf("model_manifest.json doesn't identify the model: name %q, hash %q", name, hash)
	}

	detector, err := mm.GetDetector()
	if err != nil {
		t.Fatal(err)
	}
	out, err := detector.Detect(t.Context(), detectors.DetectorInput{
		Text: "Mein Name ist Jonas Weber, meine E-Mail-Adresse ist jonas.weber@example.org.",
	})
	if err != nil {
		t.Fatal(err)
	}
	found := map[string]bool{}
	for _, e := range out.Entities {
		found[e.Label] = true
	}
	// Only the model labels names. The structured rules would find the email alone.
	for _, label := range []string{"FIRSTNAME", "SURNAME", "EMAIL"} {
		if !found[label] {
			t.Errorf("%s not detected, found %v", label, found)
		}
	}

	if err := os.Remove(filepath.Join(dir, "model.onnx.data")); err != nil {
		t.Fatal(err)
	}
	if err := mm.ReloadModel(dir); err == nil {
		t.Error("loaded a model without its weights")
	}
	if !mm.IsHealthy() {
		t.Error("failed reload discarded the running model")
	}
}
