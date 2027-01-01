//go:build embed && !trained

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/dataiku/kiji-proxy/src/backend/pii"
)

func TestEmbeddedMDeBERTa(t *testing.T) {
	dir := t.TempDir()
	if err := extractEmbeddedModelFiles(modelFiles, dir); err != nil {
		t.Fatal(err)
	}
	mm, err := pii.NewMDeBERTaManager(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer mm.Close()
	if !mm.IsHealthy() {
		t.Fatal("embedded model failed validation inference")
	}
	if err := os.WriteFile(filepath.Join(dir, "crf_transitions.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := mm.ReloadModel(dir); err == nil {
		t.Fatal("accepted modified CRF transitions")
	}
	if !mm.IsHealthy() {
		t.Fatal("failed integrity check discarded the running model")
	}
}
