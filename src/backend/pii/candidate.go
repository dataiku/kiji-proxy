package pii

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	detectors "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
)

// NewCandidateManager pins the entire external-tensor export on startup and reload.
func NewCandidateManager(dir string) (*ModelManager, error) {
	return newManager(dir, true, true, detectors.NewStructuredDetector())
}

func verifyCandidate(dir string) error {
	data, err := os.ReadFile(filepath.Join(dir, "candidate.json"))
	if err != nil {
		return fmt.Errorf("read candidate inventory: %w", err)
	}
	if fmt.Sprintf("%x", sha256.Sum256(data)) != "c520e4a18c5cb443fc183ce090b75795d477158914f904c51f22d7c5a3866ca6" {
		return fmt.Errorf("unexpected mDeBERTa inventory")
	}
	var files map[string]string
	if err := json.Unmarshal(data, &files); err != nil {
		return err
	}
	for name, want := range files {
		f, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			return err
		}
		h := sha256.New()
		_, err = io.Copy(h, f)
		closeErr := f.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
		if fmt.Sprintf("%x", h.Sum(nil)) != want {
			return fmt.Errorf("candidate checksum mismatch for %s", name)
		}
	}
	return nil
}
