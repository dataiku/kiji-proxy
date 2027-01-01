package pii

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/dataiku/kiji-proxy/src/backend/config"
	detectors "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
)

// writeManifest writes model_manifest.json with the given contents into a fresh
// temp dir and returns the dir path.
func writeManifest(t *testing.T, contents string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model_manifest.json"), []byte(contents), 0o600); err != nil {
		t.Fatalf("write manifest: %v", err)
	}
	return dir
}

func TestReadModelIdentity(t *testing.T) {
	tests := []struct {
		name     string
		manifest string // when empty, no manifest file is written
		wantSig  string
		wantHash string
	}{
		{
			name:     "missing manifest falls back to default signature",
			manifest: "",
			wantSig:  "onnx-pii",
			wantHash: "",
		},
		{
			name:     "malformed json falls back to default signature",
			manifest: "{ not json",
			wantSig:  "onnx-pii",
			wantHash: "",
		},
		{
			name:     "model field wins as signature",
			manifest: `{"model":"distilbert-pii","name":"ignored","version":"9"}`,
			wantSig:  "distilbert-pii",
			wantHash: "",
		},
		{
			name:     "name used when model absent",
			manifest: `{"name":"pii-ner","version":"9"}`,
			wantSig:  "pii-ner",
			wantHash: "",
		},
		{
			name:     "version used when model and name absent",
			manifest: `{"version":"2026.06"}`,
			wantSig:  "2026.06",
			wantHash: "",
		},
		{
			name:     "sha256 is truncated to 7 chars",
			manifest: `{"model":"m","hashes":{"sha256":"2b657df1f9a2deadbeef"}}`,
			wantSig:  "m",
			wantHash: "2b657df",
		},
		{
			name:     "no recognized signature key but a hash (mirrors the quantized model)",
			manifest: `{"hashes":{"sha256":"2b657df1f9a2"}}`,
			wantSig:  "onnx-pii",
			wantHash: "2b657df",
		},
		{
			name:     "short sha256 is ignored",
			manifest: `{"model":"m","hashes":{"sha256":"abc"}}`,
			wantSig:  "m",
			wantHash: "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var dir string
			if tc.manifest == "" {
				dir = t.TempDir() // exists, but contains no manifest
			} else {
				dir = writeManifest(t, tc.manifest)
			}
			sig, hash := readModelIdentity(dir)
			if sig != tc.wantSig {
				t.Errorf("signature = %q, want %q", sig, tc.wantSig)
			}
			if hash != tc.wantHash {
				t.Errorf("hash = %q, want %q", hash, tc.wantHash)
			}
		})
	}
}

// TestReadModelIdentity_TracksDirectory is the regression guard for the bug fix:
// identity is derived from the directory passed in, so two different model
// directories yield their own signature/hash rather than a single cached value.
func TestReadModelIdentity_TracksDirectory(t *testing.T) {
	dirA := writeManifest(t, `{"model":"model-a","hashes":{"sha256":"aaaaaaa0000"}}`)
	dirB := writeManifest(t, `{"model":"model-b","hashes":{"sha256":"bbbbbbb1111"}}`)

	sigA, hashA := readModelIdentity(dirA)
	sigB, hashB := readModelIdentity(dirB)

	if sigA != "model-a" || hashA != "aaaaaaa" {
		t.Errorf("dir A identity = (%q,%q), want (model-a, aaaaaaa)", sigA, hashA)
	}
	if sigB != "model-b" || hashB != "bbbbbbb" {
		t.Errorf("dir B identity = (%q,%q), want (model-b, bbbbbbb)", sigB, hashB)
	}
}

// TestGetModelIdentity confirms the accessor returns the fields set at load time.
func TestGetModelIdentity(t *testing.T) {
	mm := &ModelManager{modelSignature: "sig-x", modelHash: "hash-y"}
	sig, hash := mm.GetModelIdentity()
	if sig != "sig-x" || hash != "hash-y" {
		t.Errorf("GetModelIdentity() = (%q,%q), want (sig-x, hash-y)", sig, hash)
	}
}

// labelDetector is a stubDetector reporting fixed entity types, standing in for
// a loaded ONNX model.
type labelDetector struct {
	stubDetector
	labels []string
}

func (d *labelDetector) EntityTypes() []string { return d.labels }

// disableLabel saves a profile that disables label, validated against mm.
func disableLabel(t *testing.T, mm *ModelManager, label string) error {
	t.Helper()
	store, err := NewProfileStore(&config.PIIProfiles{
		DefaultProfile: "default",
		Profiles:       []config.PIIProfile{{ID: "default", Name: "Default", Confidence: 0.25}},
	}, true, NewMaskingService(mm, NewGeneratorService(), nil).GetAvailableEntityTypes, nil)
	if err != nil {
		t.Fatalf("NewProfileStore: %v", err)
	}
	_, err = store.Update("default", config.PIIProfile{Name: "Default", Confidence: 0.25, DisabledEntities: []string{label}})
	return err
}

// TestEmbeddedModelManager checks that a packaged build never drops to its extra
// detectors alone. They keep answering without the model, so nothing else would
// show that names and addresses are no longer masked.
func TestEmbeddedModelManager(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "no-such-model")

	t.Run("unloadable model is an error", func(t *testing.T) {
		if _, err := NewEmbeddedModelManager(missing, detectors.NewStructuredDetector()); err == nil {
			t.Fatal("expected an error for a missing model")
		}
	})

	t.Run("failed reload keeps the running model", func(t *testing.T) {
		mm := &ModelManager{
			embedded:        true,
			onnxEnabled:     true,
			isHealthy:       true,
			currentDetector: &labelDetector{labels: []string{"SURNAME"}},
			extraDetectors:  []detectors.Detector{detectors.NewStructuredDetector()},
		}
		if err := mm.ReloadModel(missing); err == nil {
			t.Fatal("expected reload to fail")
		}
		if !mm.IsHealthy() {
			t.Error("model marked unhealthy after a failed reload")
		}
		got, err := mm.EntityTypes()
		want := []string{"CREDITCARDNUMBER", "EMAIL", "IBAN", "SURNAME"}
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("EntityTypes() = %v, %v; want %v", got, err, want)
		}
	})
}

// TestDisabledEntityValidation_ModelState checks that labels are validated
// strictly only when the label list is complete: a model that is enabled but
// down must not get its labels rejected just because another detector runs.
func TestDisabledEntityValidation_ModelState(t *testing.T) {
	newManager := func(t *testing.T, onnxEnabled bool) *ModelManager {
		t.Helper()
		mm, err := NewModelManager(filepath.Join(t.TempDir(), "no-such-model"), onnxEnabled, detectors.NewStructuredDetector())
		if err != nil {
			t.Fatalf("NewModelManager: %v", err)
		}
		return mm
	}
	model := &labelDetector{labels: []string{"EMAIL", "SURNAME"}}

	t.Run("unhealthy model accepts a model label", func(t *testing.T) {
		mm := newManager(t, true)
		if err := disableLabel(t, mm, "SURNAME"); err != nil {
			t.Errorf("disabling SURNAME: %v", err)
		}
		// Detection still degrades to the structured detector.
		if d, err := mm.GetDetectorWith(); err != nil || d.GetName() != detectors.NewStructuredDetector().GetName() {
			t.Errorf("GetDetectorWith() = %v, %v; want the structured detector", d, err)
		}
	})

	t.Run("failed reload accepts labels of the replacement model", func(t *testing.T) {
		mm := newManager(t, true)
		mm.currentDetector, mm.isHealthy = model, true
		if err := mm.ReloadModel(filepath.Join(t.TempDir(), "no-such-model")); err == nil {
			t.Fatal("expected reload to fail")
		}
		if err := disableLabel(t, mm, "NEW_MODEL_LABEL"); err != nil {
			t.Errorf("disabling NEW_MODEL_LABEL: %v", err)
		}
	})

	t.Run("model not enabled stays strict", func(t *testing.T) {
		mm := newManager(t, false)
		if err := disableLabel(t, mm, "SURNAME"); !errors.Is(err, ErrInvalidProfile) {
			t.Errorf("disabling SURNAME: error = %v, want ErrInvalidProfile", err)
		}
		if err := disableLabel(t, mm, "EMAIL"); err != nil {
			t.Errorf("disabling EMAIL: %v", err)
		}
	})

	t.Run("healthy model stays strict over all labels", func(t *testing.T) {
		mm := newManager(t, true)
		mm.currentDetector, mm.isHealthy = model, true
		got, err := NewMaskingService(mm, NewGeneratorService(), nil).GetAvailableEntityTypes()
		want := []string{"CREDITCARDNUMBER", "EMAIL", "IBAN", "SURNAME"}
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("GetAvailableEntityTypes() = %v, %v; want %v", got, err, want)
		}
		for _, label := range []string{"SURNAME", "IBAN"} {
			if err := disableLabel(t, mm, label); err != nil {
				t.Errorf("disabling %s: %v", label, err)
			}
		}
		if err := disableLabel(t, mm, "NOT_A_LABEL"); !errors.Is(err, ErrInvalidProfile) {
			t.Errorf("disabling NOT_A_LABEL: error = %v, want ErrInvalidProfile", err)
		}
	})
}
