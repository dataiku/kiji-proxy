package pii

// DetectorInput represents the input for PII detection
type DetectorInput struct {
	Text string `json:"text"`
	// DisabledEntities excludes labels before overlap resolution, so a disabled
	// prediction cannot suppress or extend an enabled prediction.
	DisabledEntities map[string]struct{} `json:"-"`
	// EntityConfidenceThreshold, when > 0, overrides the detector's default
	// minimum confidence for this call only. It lets each request apply its PII
	// profile's sensitivity without mutating shared detector state.
	EntityConfidenceThreshold float64 `json:"entity_confidence_threshold,omitempty"`
}

// effectiveThreshold returns the per-call threshold when set, else fallback.
func (in DetectorInput) effectiveThreshold(fallback float64) float64 {
	if in.EntityConfidenceThreshold > 0 {
		return in.EntityConfidenceThreshold
	}
	return fallback
}

// DetectorOutput represents the output of PII detection
type DetectorOutput struct {
	Text     string   `json:"text"`
	Entities []Entity `json:"entities"`
	// Candidates retain enabled predictions for duplicate masking after overlap
	// normalization. They are internal and never used as replacement offsets.
	Candidates []Entity `json:"-"`
}

// Entity represents a detected PII entity
type Entity struct {
	Text       string  `json:"text"`
	Label      string  `json:"label"`
	StartPos   int     `json:"start_pos"`
	EndPos     int     `json:"end_pos"`
	Confidence float64 `json:"confidence"`
}

// enabledEntities filters before any lossy aggregation of labels and offsets.
// Keep the caller's detector output untouched because it may be reused.
func enabledEntities(entities []Entity, disabled map[string]struct{}) []Entity {
	if len(disabled) == 0 {
		return entities
	}
	out := make([]Entity, 0, len(entities))
	for _, e := range entities {
		if _, off := disabled[e.Label]; !off {
			out = append(out, e)
		}
	}
	return out
}
