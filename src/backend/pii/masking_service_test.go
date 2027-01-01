package pii

import (
	"context"
	"errors"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/dataiku/kiji-proxy/src/backend/config"
	detectors "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
)

// --- test doubles ---

// stubDetector returns a fixed, pre-computed set of entities regardless of the
// text it's asked to scan. This is deliberate per the issue's own hint: masking
// orchestration (position math, dummy generation/reuse, the duplicate-sweep) is
// what this file tests, not real NER/regex detection, which is already covered
// under pii/detectors.
type stubDetector struct {
	entities  []detectors.Entity
	err       error
	lastInput detectors.DetectorInput
}

func (d *stubDetector) GetName() string                        { return "stub" }
func (d *stubDetector) Close() error                           { return nil }
func (d *stubDetector) SetEntityConfidenceThreshold(_ float64) {}
func (d *stubDetector) EntityTypes() []string                  { return nil }
func (d *stubDetector) Detect(_ context.Context, input detectors.DetectorInput) (detectors.DetectorOutput, error) {
	d.lastInput = input
	if d.err != nil {
		return detectors.DetectorOutput{}, d.err
	}
	return detectors.DetectorOutput{Text: input.Text, Entities: d.entities}, nil
}

// stubDetectorProvider implements DetectorProvider, optionally failing.
type stubDetectorProvider struct {
	detector  detectors.Detector
	err       error
	lastExtra []detectors.Detector
}

func (p *stubDetectorProvider) GetDetectorWith(extra ...detectors.Detector) (detectors.Detector, error) {
	p.lastExtra = extra
	if p.err != nil {
		return nil, p.err
	}
	return p.detector, nil
}

func (p *stubDetectorProvider) EntityTypes() ([]string, error) {
	if p.err != nil {
		return nil, p.err
	}
	return p.detector.EntityTypes(), nil
}

// resolveTestProfile builds a ResolvedProfile through a ProfileStore (no
// persistence, regex detector enabled) so tests exercise the real compilation.
func resolveTestProfile(t *testing.T, p config.PIIProfile) *ResolvedProfile {
	t.Helper()
	p.ID = "test"
	if p.Name == "" {
		p.Name = "Test"
	}
	if p.Confidence == 0 {
		p.Confidence = config.DefaultPIIConfidence
	}
	store, err := NewProfileStore(&config.PIIProfiles{DefaultProfile: "test", Profiles: []config.PIIProfile{p}}, true, nil, nil)
	if err != nil {
		t.Fatalf("NewProfileStore: %v", err)
	}
	r, err := store.Resolve("")
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	return r
}

// newTestMaskingService wires a MaskingService around a stub detector and a
// real SQLite-backed PIIMapping (reusing the newTestDB helper from
// database_test.go), so dummy-reuse across calls is exercised against the same
// storage path production uses, not a fake.
func newTestMaskingService(t *testing.T, entities []detectors.Entity) *MaskingService {
	t.Helper()
	db := newTestDB(t)
	mapping := NewPIIMappingWithDB(db, true)
	provider := &stubDetectorProvider{detector: &stubDetector{entities: entities}}
	return NewMaskingService(provider, NewGeneratorService(), mapping)
}

// entity is a small constructor to keep test tables readable: Text, Label, byte
// offsets.
func entity(text, label string, start, end int) detectors.Entity {
	return detectors.Entity{Text: text, Label: label, StartPos: start, EndPos: end, Confidence: 0.9}
}

// entityAt builds an entity for the first occurrence of value in text, with
// byte offsets computed from the text so they cannot drift out of sync with it.
// Tests that exercise the position-based path should use this; hardcoded
// offsets that miss silently fall through to the strings.Replace fallback.
func entityAt(t *testing.T, text, value, label string) detectors.Entity {
	t.Helper()
	start := strings.Index(text, value)
	if start < 0 {
		t.Fatalf("test setup: %q not found in %q", value, text)
	}
	return entity(value, label, start, start+len(value))
}

// --- MaskText: core masking behavior ---

// TestMaskText_MultiplePIITypes covers the issue's headline scenario: several
// distinct PII types in one string. Each must be masked to something different
// from the original, and the returned mapping must let every masked value be
// traced back to exactly the original it replaced.
func TestMaskText_MultiplePIITypes(t *testing.T) {
	text := "Contact John at john@example.com or 555-123-4567."
	entities := []detectors.Entity{
		entityAt(t, text, "John", "FIRSTNAME"),
		entityAt(t, text, "john@example.com", "EMAIL"),
		entityAt(t, text, "555-123-4567", "PHONENUMBER"),
	}
	svc := newTestMaskingService(t, entities)

	result := mustMaskText(t, svc, text, "[test]")

	if len(result.Entities) != 3 {
		t.Fatalf("expected 3 entities to survive filtering, got %d", len(result.Entities))
	}
	if len(result.MaskedToOriginal) != 3 {
		t.Fatalf("expected 3 mapping entries, got %d", len(result.MaskedToOriginal))
	}

	originals := []string{"John", "john@example.com", "555-123-4567"}
	for _, original := range originals {
		if strings.Contains(result.MaskedText, original) {
			t.Errorf("masked text still contains original PII %q: %q", original, result.MaskedText)
		}
	}

	// Every mapping entry must round-trip to one of the known originals, and the
	// masked value actually appears in the output text (not just recorded).
	seenOriginals := make(map[string]bool)
	for masked, original := range result.MaskedToOriginal {
		if !strings.Contains(result.MaskedText, masked) {
			t.Errorf("masked value %q for original %q is not present in masked text %q", masked, original, result.MaskedText)
		}
		seenOriginals[original] = true
	}
	for _, original := range originals {
		if !seenOriginals[original] {
			t.Errorf("expected mapping to cover original %q, got %v", original, result.MaskedToOriginal)
		}
	}
}

// TestMaskText_NoPII_PassesThroughUnchanged covers the "clean" input path: when
// the detector finds nothing, the text must be returned byte-for-byte identical
// and no bookkeeping (mappings) should be fabricated for it.
func TestMaskText_NoPII_PassesThroughUnchanged(t *testing.T) {
	svc := newTestMaskingService(t, nil)
	text := "Just a normal sentence with no sensitive data."

	result := mustMaskText(t, svc, text, "[test]")

	if result.MaskedText != text {
		t.Errorf("MaskedText = %q, want unchanged %q", result.MaskedText, text)
	}
	if len(result.MaskedToOriginal) != 0 {
		t.Errorf("expected empty mapping for PII-free text, got %v", result.MaskedToOriginal)
	}
	if result.MaskedToOriginal == nil {
		t.Error("MaskedToOriginal must be a non-nil empty map, not nil (callers range over it / serialize it)")
	}
	if result.Entities == nil {
		t.Error("Entities must be a non-nil empty slice, not nil")
	}
}

// TestMaskText_EmptyInput covers the degenerate empty-string case: it must not
// panic and must behave the same as any other PII-free input.
func TestMaskText_EmptyInput(t *testing.T) {
	svc := newTestMaskingService(t, nil)

	result := mustMaskText(t, svc, "", "[test]")

	if result.MaskedText != "" {
		t.Errorf("MaskedText = %q, want empty", result.MaskedText)
	}
	if len(result.MaskedToOriginal) != 0 {
		t.Errorf("expected no mappings for empty input, got %v", result.MaskedToOriginal)
	}
}

// TestMaskText_RepeatedIdenticalPII_SweepsAllOccurrences is the regression test
// for the sweep step documented in MaskText: the detector commonly emits a
// single entity for a repeated PII string even when it appears multiple times
// in the input. Without the post-pass sweep, the second (and later) occurrence
// of "Jane" would leak to the upstream provider unmasked. This also checks
// that every occurrence collapses to the SAME dummy value, which is what makes
// downstream restoration (a single find/replace per dummy) correct.
func TestMaskText_RepeatedIdenticalPII_SweepsAllOccurrences(t *testing.T) {
	text := "Jane called. Please call Jane back at your convenience."
	// Detector reports only the first occurrence, mirroring real-world behavior.
	entities := []detectors.Entity{entityAt(t, text, "Jane", "FIRSTNAME")}
	svc := newTestMaskingService(t, entities)

	result := mustMaskText(t, svc, text, "[test]")

	if strings.Contains(result.MaskedText, "Jane") {
		t.Fatalf("expected every occurrence of the repeated PII to be masked, got %q", result.MaskedText)
	}
	if len(result.MaskedToOriginal) != 1 {
		t.Fatalf("expected a single mapping entry for the one distinct original, got %v", result.MaskedToOriginal)
	}
	var dummy string
	for masked := range result.MaskedToOriginal {
		dummy = masked
	}
	if count := strings.Count(result.MaskedText, dummy); count != 2 {
		t.Errorf("expected the same dummy to replace both occurrences (count=2), got count=%d in %q", count, result.MaskedText)
	}
}

// TestMaskText_SweepDoesNotRemaskInsideDummy: the generic placeholder for an
// unknown label contains "REDACTED". When "REDACTED" is itself the original
// PII, the duplicate sweep must not re-mask the copy inside the dummy, or
// restoration cannot recover the text (issue #691).
func TestMaskText_SweepDoesNotRemaskInsideDummy(t *testing.T) {
	text := "Code REDACTED and again REDACTED here."
	entities := []detectors.Entity{entityAt(t, text, "REDACTED", "SOMETHINGELSE")}
	svc := newTestMaskingService(t, entities)

	result := mustMaskText(t, svc, text, "[test]")

	if len(result.MaskedToOriginal) != 1 {
		t.Fatalf("expected one mapping entry, got %v", result.MaskedToOriginal)
	}
	var dummy string
	for masked := range result.MaskedToOriginal {
		dummy = masked
	}
	want := "Code " + dummy + " and again " + dummy + " here."
	if result.MaskedText != want {
		t.Errorf("sweep re-masked inside a dummy:\n got %q\nwant %q", result.MaskedText, want)
	}
}

// TestSweepOutsideDummies_ShortDummyPrefixOfOriginalStillMasked: a dummy that
// is a textual prefix of an original repeated elsewhere must not shield that
// copy; only the span actually placed is protected.
func TestSweepOutsideDummies_ShortDummyPrefixOfOriginalStillMasked(t *testing.T) {
	sweeps := []sweep{{original: "1234567", masked: "12"}}
	// "12" at [0,2) is the placed dummy; the later "1234567" is a leftover copy.
	got := sweepOutsideDummies("12 and 1234567", [][2]int{{0, 2}}, sweeps)
	if want := "12 and 12"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestSweepOutsideDummies_MatchMayNotCrossPlacedSpan: an original that starts
// outside a dummy and ends inside it must not be swept. "123" plus the dummy
// "456" reads as "123456", and taking that match deletes the dummy.
func TestSweepOutsideDummies_MatchMayNotCrossPlacedSpan(t *testing.T) {
	got := sweepOutsideDummies("123456 y 123456", [][2]int{{3, 6}}, []sweep{
		{original: "123456", masked: "ZZZ"},
	})
	if want := "123456 y ZZZ"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestSweepOutsideDummies_ShorterOriginalFitsBeforeSpan: when the longest
// original overlaps the next dummy, a shorter one that fits in the gap is
// still replaced.
func TestSweepOutsideDummies_ShorterOriginalFitsBeforeSpan(t *testing.T) {
	got := sweepOutsideDummies("PRE456 and QQQ", [][2]int{{3, 6}}, []sweep{
		{original: "PRE456", masked: "ZZZZZZ"},
		{original: "PRE", masked: "QQQ"},
	})
	if want := "QQQ456 and QQQ"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestMaskText_ShortDummyPrefixStillSweepsDuplicate is the prefix case entered
// through MaskText, so a span recorded by the positional loop is what protects
// the dummy (not a span the test hands to the helper).
func TestMaskText_ShortDummyPrefixStillSweepsDuplicate(t *testing.T) {
	text := "id 1234567; id 1234567"
	svc := newTestMaskingService(t, []detectors.Entity{entityAt(t, text, "1234567", "ACCOUNT")})
	pinMapping(t, svc, "1234567", "12", "ACCOUNT")

	result := mustMaskText(t, svc, text, "[test]")
	if want := "id 12; id 12"; result.MaskedText != want {
		t.Errorf("got %q, want %q", result.MaskedText, want)
	}
}

// TestMaskText_SweepDoesNotEatDummyThatCompletesOriginal: valid, non-overlapping
// entities. The building-number dummy "456" completes the longer original
// "PRE456". The sweep must keep that dummy and still mask the other copies.
func TestMaskText_SweepDoesNotEatDummyThatCompletesOriginal(t *testing.T) {
	text := "PRE999 and PRE and PRE456"
	pre := strings.Index(text, " and PRE and ") + len(" and ")
	svc := newTestMaskingService(t, []detectors.Entity{
		entityAt(t, text, "999", "BUILDING"),
		entity("PRE", "CODE", pre, pre+len("PRE")),
		entityAt(t, text, "PRE456", "ID"),
	})
	pinMapping(t, svc, "999", "456", "BUILDING")
	pinMapping(t, svc, "PRE", "QQQ", "CODE")
	pinMapping(t, svc, "PRE456", "ZZZZZZ", "ID")

	result := mustMaskText(t, svc, text, "[test]")
	if want := "QQQ456 and QQQ and ZZZZZZ"; result.MaskedText != want {
		t.Fatalf("got %q, want %q", result.MaskedText, want)
	}
	if restored := svc.RestorePII(result.MaskedText, result.MaskedToOriginal); restored != text {
		t.Errorf("RestorePII = %q, want %q", restored, text)
	}
}

// TestMaskText_InvalidIndexDoesNotCutOrShiftPlacedDummy: with unusable offsets
// the fallback search can land inside a dummy already placed, or to its right.
// Cutting that dummy, or shifting every span by the later edit, lets the sweep
// re-mask inside it.
func TestMaskText_InvalidIndexDoesNotCutOrShiftPlacedDummy(t *testing.T) {
	text := "LONGWORD ALPHA"
	svc := newTestMaskingService(t, []detectors.Entity{
		entity("LONGWORD", "ORG", 100, 200),
		entity("ALPHA", "CODE", -1, 0),
	})
	pinMapping(t, svc, "LONGWORD", "ALPHA", "ORG")
	pinMapping(t, svc, "ALPHA", "BETA!", "CODE")

	result := mustMaskText(t, svc, text, "[test]")
	if want := "ALPHA BETA!"; result.MaskedText != want {
		t.Fatalf("got %q, want %q", result.MaskedText, want)
	}
	if result.MaskedToOriginal["ALPHA"] != "LONGWORD" {
		t.Fatalf("dummy ALPHA maps to %q, want LONGWORD (%v)", result.MaskedToOriginal["ALPHA"], result.MaskedToOriginal)
	}
}

// TestMaskText_IndexEditDoesNotMoveSpansToItsLeft: a later fallback match sits
// to the right of a dummy. Shifting that dummy's span by the edit uncovers an
// original embedded in it ("ALPHA" inside "ZZZALPHA"), and the sweep re-masks it.
func TestMaskText_IndexEditDoesNotMoveSpansToItsLeft(t *testing.T) {
	text := "WIDEWORD MIDDLX ALPHA"
	svc := newTestMaskingService(t, []detectors.Entity{
		entity("WIDEWORD", "ORG", 300, 400),
		entity("MIDDLX", "CODE", 200, 300),
		entity("ALPHA", "CODE", -1, 0),
	})
	pinMapping(t, svc, "WIDEWORD", "ZZZALPHA", "ORG")
	pinMapping(t, svc, "MIDDLX", "B", "CODE")
	pinMapping(t, svc, "ALPHA", "QQ", "CODE")

	result := mustMaskText(t, svc, text, "[test]")
	if want := "ZZZALPHA B QQ"; result.MaskedText != want {
		t.Fatalf("got %q, want %q (mapping %v)", result.MaskedText, want, result.MaskedToOriginal)
	}
}

// TestMaskText_SweepDoesNotRemaskInsideDummyNextToAlias: an absorbed fragment
// ("Zev") repeats in the text, and both its dummy and the dummy of the full
// value contain another original ("ALPHA"). Neither dummy may be swept.
func TestMaskText_SweepDoesNotRemaskInsideDummyNextToAlias(t *testing.T) {
	text := "Zev Quill met Zev. ALPHA, ALPHA"
	c := detectors.NewCompositeDetector(&stubDetector{entities: []detectors.Entity{
		entityAt(t, text, "Zev Quill", "SURNAME"),
		entityAt(t, text, "Zev", "FIRSTNAME"),
		entityAt(t, text, "ALPHA", "CODE"),
	}})
	svc := NewMaskingService(&stubDetectorProvider{detector: c}, NewGeneratorService(), NewPIIMappingWithDB(newTestDB(t), true))
	pinMapping(t, svc, "Zev Quill", "ZZALPHA", "SURNAME")
	pinMapping(t, svc, "Zev", "QALPHA", "FIRSTNAME")
	pinMapping(t, svc, "ALPHA", "BETA", "CODE")

	result := mustMaskText(t, svc, text, "[test]")
	if want := "ZZALPHA met QALPHA. BETA, BETA"; result.MaskedText != want {
		t.Fatalf("got %q, want %q", result.MaskedText, want)
	}
	if restored := svc.RestorePII(result.MaskedText, result.MaskedToOriginal); restored != text {
		t.Errorf("RestorePII = %q, want %q", restored, text)
	}
}

func pinMapping(t *testing.T, svc *MaskingService, original, dummy, label string) {
	t.Helper()
	got, err := svc.mapping.AddMapping(context.Background(), original, dummy, label, 0.9)
	if err != nil {
		t.Fatalf("pin %q -> %q: %v", original, dummy, err)
	}
	if got != dummy {
		t.Fatalf("pin %q stored %q, want %q", original, got, dummy)
	}
}

// TestMaskText_RepeatedIdenticalPII_SameDummyAcrossSession covers session-level
// reuse: MaskText is called twice (as it would be across two different requests
// hitting the same MaskingService), each time with a *fresh* detector result for
// the same original PII string. Because the service is backed by a persistent
// PIIMapping, the second call must reuse the dummy assigned on the first call
// rather than minting a new one — otherwise a user's PII would map to a
// different dummy every request, which breaks any client-side correlation of
// masked identifiers across a conversation.
func TestMaskText_RepeatedIdenticalPII_SameDummyAcrossSession(t *testing.T) {
	db := newTestDB(t)
	mapping := NewPIIMappingWithDB(db, true)
	provider := &stubDetectorProvider{}
	svc := NewMaskingService(provider, NewGeneratorService(), mapping)

	text1 := "My name is Alice."
	provider.detector = &stubDetector{entities: []detectors.Entity{entityAt(t, text1, "Alice", "FIRSTNAME")}}
	result1 := mustMaskText(t, svc, text1, "[req1]")

	text2 := "Alice signed the form again."
	provider.detector = &stubDetector{entities: []detectors.Entity{entityAt(t, text2, "Alice", "FIRSTNAME")}}
	result2 := mustMaskText(t, svc, text2, "[req2]")

	var dummy1, dummy2 string
	for masked := range result1.MaskedToOriginal {
		dummy1 = masked
	}
	for masked := range result2.MaskedToOriginal {
		dummy2 = masked
	}
	if dummy1 == "" || dummy2 == "" {
		t.Fatalf("expected both requests to produce a mapping, got %q and %q", dummy1, dummy2)
	}
	if dummy1 != dummy2 {
		t.Errorf("expected the same original to reuse its dummy across requests: first call got %q, second got %q", dummy1, dummy2)
	}
}

// TestMaskText_PIIAtStringBoundaries covers entities that sit at the very start
// and the very end of the input (StartPos 0 and EndPos == len(text)) — the
// off-by-one case most likely to break position-based slicing.
func TestMaskText_PIIAtStringBoundaries(t *testing.T) {
	text := "555-000-1111 is Marley"
	entities := []detectors.Entity{
		entityAt(t, text, "555-000-1111", "PHONENUMBER"),
		entityAt(t, text, "Marley", "SURNAME"),
	}
	if entities[0].StartPos != 0 || entities[1].EndPos != len(text) {
		t.Fatalf("test setup: entities must sit at the string boundaries, got %+v", entities)
	}
	svc := newTestMaskingService(t, entities)

	result := mustMaskText(t, svc, text, "[test]")

	if strings.Contains(result.MaskedText, "555-000-1111") || strings.Contains(result.MaskedText, "Marley") {
		t.Errorf("boundary entities were not fully masked: %q", result.MaskedText)
	}
	if !strings.Contains(result.MaskedText, " is ") {
		t.Errorf("expected the untouched middle of the string to survive intact, got %q", result.MaskedText)
	}
}

// TestMaskText_InvalidPositionsFallsBackToStringReplace covers the defensive
// fallback: when a detector reports StartPos/EndPos that don't fit the text
// (a detector bug, or the text having been mutated since detection), MaskText
// must not panic or corrupt the string — it falls back to a plain
// strings.Replace keyed on the entity's Text.
func TestMaskText_InvalidPositionsFallsBackToStringReplace(t *testing.T) {
	text := "call Frank Miller today"
	tests := []struct {
		name   string
		entity detectors.Entity
	}{
		{"end beyond text length", entity("Frank Miller", "FIRSTNAME", 5, 999)},
		{"start after end", entity("Frank Miller", "FIRSTNAME", 20, 10)},
		{"negative start", entity("Frank Miller", "FIRSTNAME", -1, 17)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			svc := newTestMaskingService(t, []detectors.Entity{tc.entity})
			result := mustMaskText(t, svc, text, "[test]")
			if strings.Contains(result.MaskedText, "Frank Miller") {
				t.Errorf("expected fallback string-replace to still mask the entity, got %q", result.MaskedText)
			}
			if !strings.HasPrefix(result.MaskedText, "call ") || !strings.HasSuffix(result.MaskedText, " today") {
				t.Errorf("expected surrounding text to survive the fallback replace, got %q", result.MaskedText)
			}
		})
	}
}

// TestMaskText_UnicodeInput exercises multi-byte input: the entity's StartPos
// and EndPos are byte offsets (see regex_detector.go), so PII following
// multi-byte runes must still land on the correct byte boundary and must not
// panic or corrupt neighboring characters.
func TestMaskText_UnicodeInput(t *testing.T) {
	// "Résumé from " is ASCII except "é" (2 bytes each in UTF-8), so the name
	// starts at a byte offset past two 2-byte runes.
	text := "Résumé from Zoë Müller, thanks 🎉"
	name := "Zoë Müller"
	// entityAt uses byte offsets, matching how a real detector reports positions.
	entities := []detectors.Entity{entityAt(t, text, name, "SURNAME")}
	svc := newTestMaskingService(t, entities)

	result := mustMaskText(t, svc, text, "[test]")

	if !strings.HasPrefix(result.MaskedText, "Résumé from ") {
		t.Fatalf("expected unicode prefix to survive intact, got %q", result.MaskedText)
	}
	if !strings.HasSuffix(result.MaskedText, ", thanks 🎉") {
		t.Fatalf("expected unicode suffix (incl. emoji) to survive intact, got %q", result.MaskedText)
	}
	if strings.Contains(result.MaskedText, name) {
		t.Errorf("expected the unicode name to be masked, got %q", result.MaskedText)
	}
	if !utf8.ValidString(result.MaskedText) {
		t.Errorf("masked text is not valid UTF-8: %q", result.MaskedText)
	}
}

// TestMaskText_DisabledEntityTypePassesThrough covers the interaction between
// filterDisabledEntities and masking: with one entity type disabled, PII of
// that type must reach the output verbatim while other PII in the same string
// is still masked.
func TestMaskText_DisabledEntityTypePassesThrough(t *testing.T) {
	text := "Email jane@example.com, phone 555-999-8888"
	entities := []detectors.Entity{
		entityAt(t, text, "jane@example.com", "EMAIL"),
		entityAt(t, text, "555-999-8888", "PHONENUMBER"),
	}
	svc := newTestMaskingService(t, entities)
	profile := resolveTestProfile(t, config.PIIProfile{DisabledEntities: []string{"EMAIL"}})

	result := mustMaskText(t, svc, text, "[test]", profile)

	if !strings.Contains(result.MaskedText, "jane@example.com") {
		t.Errorf("expected disabled entity type EMAIL to pass through unmasked, got %q", result.MaskedText)
	}
	if strings.Contains(result.MaskedText, "555-999-8888") {
		t.Errorf("expected non-disabled PHONENUMBER to still be masked, got %q", result.MaskedText)
	}
	if len(result.Entities) != 1 || result.Entities[0].Label != "PHONENUMBER" {
		t.Errorf("expected only the PHONENUMBER entity to survive filtering, got %v", result.Entities)
	}
}

// TestMaskText_DetectorFailure_ReturnsUnmaskedTextUnflagged documents a real
// fail-open gap: when the detector provider or Detect() itself errors,
// MaskText falls back to returning the ORIGINAL text with an empty mapping and
// zero entities. There is nothing in MaskedResult to signal "detection failed,
// this text was never actually scanned for PII" — a caller only sees the same
// shape as the "no PII found" case. For a privacy proxy, failing open on a
// detector error means PII passes straight through unmasked whenever the model
// is unhealthy, which is inconsistent with the fail-closed policy the package
// applies to entity-disabling elsewhere (see filterDisabledEntities). This test
// pins down the current behavior; see PR discussion for a suggested follow-up
// (surface a "detection failed" signal so callers can choose to block instead
// of forwarding unmasked text).
func TestMaskText_DetectorFailure_ReturnsUnmaskedTextUnflagged(t *testing.T) {
	text := "My SSN is 123-45-6789"
	provider := &stubDetectorProvider{err: errors.New("model unavailable")}
	svc := NewMaskingService(provider, NewGeneratorService(), nil)

	result := mustMaskText(t, svc, text, "[test]")

	if result.MaskedText != text {
		t.Errorf("MaskedText = %q, want original text unchanged on detector error", result.MaskedText)
	}
	if len(result.MaskedToOriginal) != 0 || len(result.Entities) != 0 {
		t.Errorf("expected empty mapping/entities on detector error, got %v / %v", result.MaskedToOriginal, result.Entities)
	}
}

// TestMaskText_DetectFailure_SameFailOpenBehavior covers the second error path:
// GetDetector succeeds but Detect() itself fails.
func TestMaskText_DetectFailure_SameFailOpenBehavior(t *testing.T) {
	text := "call 555-000-0000"
	provider := &stubDetectorProvider{detector: &stubDetector{err: errors.New("inference failed")}}
	svc := NewMaskingService(provider, NewGeneratorService(), nil)

	result := mustMaskText(t, svc, text, "[test]")

	if result.MaskedText != text {
		t.Errorf("MaskedText = %q, want original text unchanged when Detect() errors", result.MaskedText)
	}
}

// --- profile-driven detection ---

// TestMaskText_EmptyDisabledMasksEverything covers the fail-closed default: a
// profile with no disabled entities masks every detected type.
func TestMaskText_EmptyDisabledMasksEverything(t *testing.T) {
	text := "Email jane@example.com"
	svc := newTestMaskingService(t, []detectors.Entity{entityAt(t, text, "jane@example.com", "EMAIL")})
	profile := resolveTestProfile(t, config.PIIProfile{})

	result := mustMaskText(t, svc, text, "[test]", profile)

	if strings.Contains(result.MaskedText, "jane@example.com") {
		t.Errorf("expected EMAIL to be masked with no disabled entities, got %q", result.MaskedText)
	}
}

// TestMaskText_PassesProfileThresholdAndRegexDetector checks that the profile's
// confidence reaches the detector call and its regex detector is added to the
// detectors for this call only.
func TestMaskText_PassesProfileThresholdAndRegexDetector(t *testing.T) {
	stub := &stubDetector{}
	provider := &stubDetectorProvider{detector: stub}
	svc := NewMaskingService(provider, NewGeneratorService(), nil)
	profile := resolveTestProfile(t, config.PIIProfile{
		Confidence:    0.6,
		CustomRegexes: []config.RegexPatternConfig{{Name: "TICKET", Pattern: `TICK-\d+`}},
	})

	mustMaskText(t, svc, "TICK-42", "[test]", profile)

	if stub.lastInput.EntityConfidenceThreshold != 0.6 {
		t.Errorf("EntityConfidenceThreshold = %v, want 0.6", stub.lastInput.EntityConfidenceThreshold)
	}
	if len(provider.lastExtra) != 1 || provider.lastExtra[0] != profile.regex {
		t.Errorf("expected the profile's regex detector as the only extra detector, got %v", provider.lastExtra)
	}

	mustMaskText(t, svc, "TICK-42", "[test]")
	if stub.lastInput.EntityConfidenceThreshold != 0 || len(provider.lastExtra) != 0 {
		t.Errorf("nil profile should use detector defaults and no extras, got threshold %v extras %v",
			stub.lastInput.EntityConfidenceThreshold, provider.lastExtra)
	}
}

// --- RestorePII on MaskingService ---

func TestMaskingServiceRestorePII_IndependentKeys(t *testing.T) {
	svc := &MaskingService{}
	got := svc.RestorePII("Hello [PERSON_1], your code is [CODE_1]", map[string]string{
		"[PERSON_1]": "Alice",
		"[CODE_1]":   "42",
	})
	want := "Hello Alice, your code is 42"
	if got != want {
		t.Errorf("RestorePII = %q, want %q", got, want)
	}
}

func TestMaskingServiceRestorePII_EmptyMapping(t *testing.T) {
	svc := &MaskingService{}
	text := "nothing to restore here"
	if got := svc.RestorePII(text, map[string]string{}); got != text {
		t.Errorf("RestorePII with empty mapping = %q, want unchanged %q", got, text)
	}
	if got := svc.RestorePII(text, nil); got != text {
		t.Errorf("RestorePII with nil mapping = %q, want unchanged %q", got, text)
	}
}

// TestMaskingServiceRestorePII_NoChainedSubstitution guards against restoring
// with sequential ReplaceAll calls: when one entry's original equals another
// entry's dummy, a restored value must not be re-substituted. A swap cycle
// corrupts under either map iteration order, so a regression fails
// deterministically.
func TestMaskingServiceRestorePII_NoChainedSubstitution(t *testing.T) {
	svc := &MaskingService{}
	got := svc.RestorePII("mentions [DUMMY_JOHN] and [DUMMY_MARY]", map[string]string{
		"[DUMMY_JOHN]": "[DUMMY_MARY]",
		"[DUMMY_MARY]": "[DUMMY_JOHN]",
	})
	want := "mentions [DUMMY_MARY] and [DUMMY_JOHN]"
	if got != want {
		t.Errorf("RestorePII = %q, want %q", got, want)
	}
}

func mustMaskText(t *testing.T, svc *MaskingService, text, prefix string, profiles ...*ResolvedProfile) MaskedResult {
	t.Helper()
	var profile *ResolvedProfile
	if len(profiles) > 0 {
		profile = profiles[0]
	}
	result, err := svc.MaskText(context.Background(), text, profile, prefix)
	if err != nil {
		t.Fatal(err)
	}
	return result
}

// Exercise actual replacement and restoration after cross-label normalization.
func TestMaskText_OverlapUnionRoundTrip(t *testing.T) {
	for _, value := range []string{"48372610592847361059", "李민서é", "FrançoisMartin"} {
		t.Run(value, func(t *testing.T) {
			text := "📨 " + value + " / public"
			a := len("📨 ")
			b := a + len(value)
			shortEnd := a + len(string([]rune(value)[:1]))
			es := []detectors.Entity{
				{Text: value, Label: "IBAN", StartPos: a, EndPos: b, Confidence: .6},
				{Text: text[a:shortEnd], Label: "CREDITCARDNUMBER", StartPos: a, EndPos: shortEnd, Confidence: .9},
			}
			c := detectors.NewCompositeDetector(&stubDetector{entities: es}, detectors.NewStructuredDetector())
			svc := NewMaskingService(&stubDetectorProvider{detector: c}, NewGeneratorService(), nil)
			got, err := svc.MaskText(context.Background(), text, nil, "")
			if err != nil {
				t.Fatal(err)
			}
			if len(got.Entities) != 1 || got.Entities[0].StartPos != a || got.Entities[0].EndPos != b {
				t.Fatalf("lost coverage: %+v", got.Entities)
			}
			if !utf8.ValidString(got.MaskedText) || !strings.HasPrefix(got.MaskedText, "📨 ") || !strings.HasSuffix(got.MaskedText, " / public") {
				t.Fatal("damaged context")
			}
			if restored := svc.RestorePII(got.MaskedText, got.MaskedToOriginal); restored != text {
				t.Fatalf("restoration failed: %q", restored)
			}
			for _, disabled := range []string{"IBAN", "CREDITCARDNUMBER"} {
				p := resolveTestProfile(t, config.PIIProfile{DisabledEntities: []string{disabled}})
				result, err := svc.MaskText(context.Background(), text, p, "")
				if err != nil || len(result.Entities) != 1 {
					t.Fatalf("disabled path: %v %+v", err, result.Entities)
				}
				wantEnd := b
				if disabled == "IBAN" {
					wantEnd = shortEnd
				}
				if result.Entities[0].EndPos != wantEnd {
					t.Fatal("disabled prediction altered coverage")
				}
				if svc.RestorePII(result.MaskedText, result.MaskedToOriginal) != text {
					t.Fatal("disabled path restoration failed")
				}
			}
		})
	}
}

func TestMaskText_RegexOnlyOverlap(t *testing.T) {
	text := "public 48372610592847361059 done"
	regex, err := detectors.NewRegexDetector([]detectors.RegexPattern{{Name: "IBAN", Pattern: `48372610592847361059`}, {Name: "CREDITCARDNUMBER", Pattern: `483726`}})
	if err != nil {
		t.Fatal(err)
	}
	svc := NewMaskingService(&stubDetectorProvider{detector: regex}, NewGeneratorService(), nil)
	for _, disabled := range []string{"", "IBAN", "CREDITCARDNUMBER"} {
		var profile *ResolvedProfile
		if disabled != "" {
			profile = resolveTestProfile(t, config.PIIProfile{DisabledEntities: []string{disabled}})
		}
		got, err := svc.MaskText(context.Background(), text, profile, "")
		if err != nil {
			t.Fatal(err)
		}
		if len(got.Entities) != 1 {
			t.Fatalf("unresolved overlaps: %+v", got.Entities)
		}
		wantEnd := 27
		if disabled == "IBAN" {
			wantEnd = 13
		}
		if got.Entities[0].StartPos != 7 || got.Entities[0].EndPos != wantEnd {
			t.Fatalf("wrong coverage: %+v", got.Entities)
		}
		if svc.RestorePII(got.MaskedText, got.MaskedToOriginal) != text {
			t.Fatal("regex restoration failed")
		}
	}
}

func TestMaskText_OverlapInvalidUTF8OffsetsUseFallback(t *testing.T) {
	text := "前李後"
	broken := detectors.Entity{Text: "李", Label: "FIRSTNAME", StartPos: 4, EndPos: 5, Confidence: .9}
	composite := detectors.NewCompositeDetector(&stubDetector{entities: []detectors.Entity{broken}})
	svc := NewMaskingService(&stubDetectorProvider{detector: composite}, NewGeneratorService(), nil)
	got, err := svc.MaskText(context.Background(), text, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if !utf8.ValidString(got.MaskedText) || strings.Contains(got.MaskedText, "李") {
		t.Fatal("invalid offsets corrupted output")
	}
	if svc.RestorePII(got.MaskedText, got.MaskedToOriginal) != text {
		t.Fatal("restoration failed")
	}
}

func TestMaskText_OverlapRetainsRepeatedName(t *testing.T) {
	text := "ZevQuill met Zev."
	for _, disabled := range []string{"", "FIRSTNAME", "SURNAME"} {
		c := detectors.NewCompositeDetector(&stubDetector{entities: []detectors.Entity{
			{Text: "ZevQuill", Label: "SURNAME", StartPos: 0, EndPos: 8, Confidence: .6},
			{Text: "Zev", Label: "FIRSTNAME", StartPos: 0, EndPos: 3, Confidence: .9},
		}}, detectors.NewStructuredDetector())
		svc := NewMaskingService(&stubDetectorProvider{detector: c}, NewGeneratorService(), nil)
		var p *ResolvedProfile
		if disabled != "" {
			p = resolveTestProfile(t, config.PIIProfile{DisabledEntities: []string{disabled}})
		}
		got, err := svc.MaskText(context.Background(), text, p, "")
		if err != nil {
			t.Fatal(err)
		}
		if disabled == "FIRSTNAME" {
			if !strings.HasSuffix(got.MaskedText, " met Zev.") {
				t.Fatal("disabled alias was masked")
			}
		} else if strings.HasSuffix(got.MaskedText, "Zev.") {
			t.Fatal("repeat name exposed after normalization")
		}
		if svc.RestorePII(got.MaskedText, got.MaskedToOriginal) != text {
			t.Fatal("alias restoration failed")
		}
	}
}

// A fragment absorbed by a longer detection is masked where it repeats as a
// whole word, never inside an unrelated word. In want, {x} is x's dummy.
func TestMaskText_AliasWholeWordsOnly(t *testing.T) {
	tests := []struct {
		name, text, full, fragment, want string
	}{
		{"inside other words", "Johnson is a person with a reason", "Johnson", "son", "{Johnson} is a person with a reason"},
		{"standalone repeat", "Johnson is a person, son. (son) son's", "Johnson", "son", "{Johnson} is a person, {son}. ({son}) {son}'s"},
		{"repeat of the full value", "Zev Quill met Zev. Zev Quill left", "Zev Quill", "Zev", "{Zev Quill} met {Zev}. {Zev Quill} left"},
		{"digits and underscore", "Johnson son2 2son son_id son", "Johnson", "son", "{Johnson} son2 2son son_id {son}"},
		{"accented letters", "Johnson éson soné son", "Johnson", "son", "{Johnson} éson soné {son}"},
		{"combining marks", "Johnson e\u0301son son\u0301 son", "Johnson", "son", "{Johnson} e\u0301son son\u0301 {son}"},
		{"cyrillic", "Иванов, Ивановка, Иван", "Иванов", "Иван", "{Иванов}, {Иванов}ка, {Иван}"},
		{"cyrillic inside word", "Петрович Петрушка Петр", "Петрович", "Петр", "{Петрович} Петрушка {Петр}"},
		{"chinese", "王小明说小明来了", "王小明", "小明", "{王小明}说{小明}来了"},
		{"japanese", "山田太郎です。太郎さんは", "山田太郎", "太郎", "{山田太郎}です。{太郎}さんは"},
		{"japanese long vowel", "メアリー・スミスとメアリー3人", "メアリー・スミス", "メアリー", "{メアリー・スミス}と{メアリー}3人"},
		{"japanese combining mark", "Zev Quillか\u3099Zevと", "Zev Quill", "Zev", "{Zev Quill}か\u3099{Zev}と"},
		{"korean", "이민서가 왔고 민서는 갔다", "이민서", "민서", "{이민서}가 왔고 {민서}는 갔다"},
		{"latin next to cjk", "Zev QuillとZevさん", "Zev Quill", "Zev", "{Zev Quill}と{Zev}さん"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			full := entityAt(t, tc.text, tc.full, "SURNAME")
			at := strings.Index(tc.full, tc.fragment)
			c := detectors.NewCompositeDetector(&stubDetector{entities: []detectors.Entity{
				full, entity(tc.fragment, "FIRSTNAME", full.StartPos+at, full.StartPos+at+len(tc.fragment)),
			}})
			svc := NewMaskingService(&stubDetectorProvider{detector: c}, NewGeneratorService(), NewPIIMappingWithDB(newTestDB(t), true))

			got := mustMaskText(t, svc, tc.text, "[test]")

			want := tc.want
			for masked, original := range got.MaskedToOriginal {
				want = strings.ReplaceAll(want, "{"+original+"}", masked)
			}
			if got.MaskedText != want {
				t.Errorf("MaskedText = %q, want %q", got.MaskedText, want)
			}
			if restored := svc.RestorePII(got.MaskedText, got.MaskedToOriginal); restored != tc.text {
				t.Errorf("restored %q, want %q", restored, tc.text)
			}
		})
	}
}

// The original text decides the boundary, not a dummy that replaced a neighbor.
func TestMaskText_AliasNextToReplacedEntity(t *testing.T) {
	text := "Zev Quill 田中Zev"
	c := detectors.NewCompositeDetector(&stubDetector{entities: []detectors.Entity{
		entityAt(t, text, "Zev Quill", "SURNAME"),
		entityAt(t, text, "Zev", "FIRSTNAME"),
		entityAt(t, text, "田中", "SURNAME"),
	}})
	// Without a mapping store, every repeat must still share one dummy.
	svc := NewMaskingService(&stubDetectorProvider{detector: c}, NewGeneratorService(), nil)
	got := mustMaskText(t, svc, text, "[test]")
	if strings.HasSuffix(got.MaskedText, "Zev") {
		t.Fatalf("repeated name exposed: %q", got.MaskedText)
	}
}
