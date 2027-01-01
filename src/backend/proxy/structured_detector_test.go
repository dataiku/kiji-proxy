package proxy

import (
	"testing"

	"github.com/dataiku/kiji-proxy/src/backend/config"
)

func TestStructuredDetectorOptIn(t *testing.T) {
	if enabledDetectorSet(nil)[config.DetectorTypeStructured] {
		t.Fatal("structured detection should be opt-in")
	}
	enabled := enabledDetectorSet([]string{"onnx", "regex", "structured"})
	for _, d := range []string{config.DetectorTypeONNX, config.DetectorTypeRegex, config.DetectorTypeStructured} {
		if !enabled[d] {
			t.Errorf("%s ignored", d)
		}
	}
}
