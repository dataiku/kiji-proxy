package pii

import (
	"context"
	"log"
	"slices"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	detectors "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
	"github.com/dataiku/kiji-proxy/src/backend/processor"
)

// minSweepLen is the smallest original-PII length we will mass-replace.
// Short strings (e.g., a possessive "s" tokenizer artifact) would cause
// runaway false replacements.
const minSweepLen = 3

// MaskedResult represents the result of masking PII in text
type MaskedResult struct {
	MaskedText       string
	MaskedToOriginal map[string]string
	Entities         []detectors.Entity
}

// DetectorProvider is an interface for getting the current detector
// This allows MaskingService to always use the latest detector after hot reloads.
// extra detectors (e.g. a profile's regex detector) run alongside the model.
type DetectorProvider interface {
	GetDetectorWith(extra ...detectors.Detector) (detectors.Detector, error)
	// EntityTypes returns the complete set of labels the configured detectors can
	// emit, or an error when it can't be determined (e.g. the model is down).
	EntityTypes() ([]string, error)
}

// MaskingService handles PII detection and masking
type MaskingService struct {
	detectorProvider DetectorProvider
	generator        *GeneratorService
	mapping          *PIIMapping // optional persistent original<->dummy store; nil disables reuse
}

// NewMaskingService creates a new masking service.
// The detectorProvider should be a ModelManager that provides the current detector.
// mapping may be nil to disable cross-request dummy reuse.
func NewMaskingService(detectorProvider DetectorProvider, generator *GeneratorService, mapping *PIIMapping) *MaskingService {
	return &MaskingService{
		detectorProvider: detectorProvider,
		generator:        generator,
		mapping:          mapping,
	}
}

// MaskText detects PII in text and returns masked text with mappings
func (s *MaskingService) MaskText(ctx context.Context, text string, profile *ResolvedProfile, logPrefix string) (MaskedResult, error) {
	request, err := s.BeginRequest(ctx, profile)
	if err != nil {
		return MaskedResult{}, err
	}
	defer request.Close()
	result := request.MaskText(text, logPrefix)
	return result, request.Err()
}

// MaskingRequest pins reuse decisions across detection and all fields of one
// request. Returned mappings belong to that request until its response finishes.
type MaskingRequest struct {
	service *MaskingService
	ctx     context.Context
	err     error
	session *mappingSession
	profile *ResolvedProfile
}

func (s *MaskingService) BeginRequest(ctx context.Context, profile *ResolvedProfile) (*MaskingRequest, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r := &MaskingRequest{service: s, ctx: ctx, profile: profile}
	if s.mapping != nil {
		var err error
		r.session, err = s.mapping.beginMasking(ctx)
		if err != nil {
			return nil, err
		}
	}
	return r, nil
}

// Close releases the database view after all fields have been masked.
// Already returned maps remain valid throughout the response.
func (r *MaskingRequest) Close() {
	if r.session != nil {
		r.session.close()
	}
}

// Err retains the first mapping failure so provider callbacks cannot turn it
// into a missing value and continue creating mappings in later fields.
func (r *MaskingRequest) Err() error {
	if r.err != nil {
		return r.err
	}
	return r.ctx.Err()
}

func (r *MaskingRequest) MaskText(text string, logPrefix string) MaskedResult {
	if r.Err() != nil {
		return MaskedResult{}
	}
	s := r.service
	profile := r.profile
	var extra []detectors.Detector
	input := detectors.DetectorInput{Text: text}
	if profile != nil {
		if profile.regex != nil {
			extra = append(extra, profile.regex)
		}
		input.EntityConfidenceThreshold = profile.Confidence
		input.DisabledEntities = profile.disabled
	}
	detector, err := s.detectorProvider.GetDetectorWith(extra...)

	if err != nil {
		log.Printf("%s ❌ Failed to get detector: %v", logPrefix, err)
		return MaskedResult{
			MaskedText:       text,
			MaskedToOriginal: make(map[string]string),
			Entities:         []detectors.Entity{},
		}
	}

	piiFound, err := detector.Detect(r.ctx, input)
	if err != nil {
		log.Printf("%s ❌ Failed to detect PII: %v", logPrefix, err)
		return MaskedResult{
			MaskedText:       text,
			MaskedToOriginal: make(map[string]string),
			Entities:         []detectors.Entity{},
		}
	}

	if err := r.ctx.Err(); err != nil {
		r.err = err
		return MaskedResult{}
	}

	// Drop entities whose type the profile has disabled. Disabled types pass
	// through unmasked. This runs before any masking so both the masked text and
	// the returned Entities reflect only the active selection.
	if profile != nil {
		piiFound.Entities = filterDisabledEntities(piiFound.Entities, profile.disabled)
	}

	if len(piiFound.Entities) == 0 {
		log.Printf("%s No PII detected", logPrefix)
		return MaskedResult{
			MaskedText:       text,
			MaskedToOriginal: make(map[string]string),
			Entities:         []detectors.Entity{},
		}
	}

	log.Printf("%s ⚠️  PII detected: %d entities", logPrefix, len(piiFound.Entities))

	// Create mapping of original text to masked text
	maskedToOriginal := make(map[string]string)
	maskedText := text

	// Sort entities by start position in descending order to avoid position shifts
	entities := piiFound.Entities
	for i := 0; i < len(entities)-1; i++ {
		for j := 0; j < len(entities)-i-1; j++ {
			if entities[j].StartPos < entities[j+1].StartPos {
				entities[j], entities[j+1] = entities[j+1], entities[j]
			}
		}
	}

	// Keep constituent aliases when they also occur outside the merged spans.
	// They are replaced by position, never by the duplicate sweep, because only
	// the original text shows whether an occurrence is a whole word.
	aliases := duplicateAliases(text, entities, piiFound.Candidates, input.DisabledEntities)
	aliasDummies := make(map[string]string, len(aliases))
	for _, a := range aliases {
		aliasDummies[a.Text] = ""
	}
	mappings := append([]detectors.Entity(nil), entities...)
	mappings = append(mappings, aliases...)
	sort.SliceStable(mappings, func(i, j int) bool {
		return mappings[i].StartPos > mappings[j].StartPos
	})

	// Text after each replaced alias, last piece first. Cutting the text at
	// aliases keeps the duplicate sweep from rewriting their dummies.
	type aliasTail struct{ dummy, after string }
	var tails []aliasTail

	// Replace PII with masked text and create mapping
	// Mappings are sorted by StartPos descending, so replacing from end to start
	// preserves earlier byte offsets.
	for _, entity := range mappings {
		if err := r.ctx.Err(); err != nil {
			r.err = err
			return MaskedResult{}
		}
		originalText := entity.Text
		if originalText == "" {
			continue
		}
		aliasDummy, isAlias := aliasDummies[originalText]

		maskedEntityText := r.replacementFor(entity, aliasDummy)
		if r.err != nil {
			return MaskedResult{}
		}

		// Store mapping for restoration
		maskedToOriginal[maskedEntityText] = originalText
		if isAlias {
			aliasDummies[originalText] = maskedEntityText
			tails = append(tails, aliasTail{maskedEntityText, maskedText[entity.EndPos:]})
			maskedText = maskedText[:entity.StartPos]
			continue
		}

		// Use position-based replacement to avoid matching the wrong occurrence
		// (e.g., a single letter "s" from a possessive suffix)
		start := entity.StartPos
		end := entity.EndPos
		if start >= 0 && end <= len(maskedText) && start < end {
			maskedText = maskedText[:start] + maskedEntityText + maskedText[end:]
		} else {
			// Fallback to string replacement if positions are invalid
			maskedText = strings.Replace(maskedText, originalText, maskedEntityText, 1)
		}
	}

	// Sweep duplicate occurrences. The detector often emits one entity per
	// unique PII string even when it appears multiple times in the input,
	// so position-based replacement alone leaves the duplicates intact and
	// they leak to the upstream provider. Replace longest-first so a short
	// string (e.g. "Tim") cannot clobber a longer one it's a substring of
	// (e.g. "Timothy").
	type sweep struct{ original, masked string }
	sweeps := make([]sweep, 0, len(maskedToOriginal))
	for masked, original := range maskedToOriginal {
		if _, isAlias := aliasDummies[original]; !isAlias && len(original) >= minSweepLen {
			sweeps = append(sweeps, sweep{original, masked})
		}
	}
	sort.Slice(sweeps, func(i, j int) bool {
		return len(sweeps[i].original) > len(sweeps[j].original)
	})
	sweepAll := func(piece string) string {
		for _, s := range sweeps {
			piece = strings.ReplaceAll(piece, s.original, s.masked)
		}
		return piece
	}
	maskedText = sweepAll(maskedText)
	for i := len(tails) - 1; i >= 0; i-- {
		maskedText += tails[i].dummy + sweepAll(tails[i].after)
	}

	return MaskedResult{
		MaskedText:       maskedText,
		MaskedToOriginal: maskedToOriginal,
		Entities:         entities,
	}
}

// replacementFor returns the dummy for an entity and records it for reuse. Without
// a mapping store it returns fallback, if set, so that repeats within one text
// share a dummy. On failure it sets r.err.
func (r *MaskingRequest) replacementFor(entity detectors.Entity, fallback string) string {
	generate := func() string {
		return r.service.generator.GenerateReplacement(entity.Label, entity.Text)
	}
	if r.session == nil {
		if fallback != "" {
			return fallback
		}
		return generate()
	}

	// Reuse a previously assigned dummy if we have one, so the same original
	// PII maps to the same dummy across requests. Generate + persist on miss.
	dummy, ok, err := r.session.dummy(r.ctx, entity.Text)
	if err != nil {
		r.err = err
		return ""
	}
	if ok {
		return dummy
	}
	dummy, err = r.service.mapping.AddMapping(r.ctx, entity.Text, generate(), entity.Label, entity.Confidence, generate)
	if err != nil {
		if r.ctx.Err() != nil {
			r.err = r.ctx.Err()
			return ""
		}
		// Never emit a reused token if storage failed: it could unmask to someone
		// else's value. Only this request can restore an unrecorded fresh token.
		dummy = freshMappingPlaceholder()
	}
	r.session.remember(entity.Text, dummy)
	return dummy
}

// duplicateAliases returns one entity, positioned in text, for every whole-word
// repeat of a source value that normalization absorbed. Occurrences overlapping
// an entity, or a repeat of a longer value, are left to that replacement.
func duplicateAliases(text string, entities, candidates []detectors.Entity, disabled map[string]struct{}) []detectors.Entity {
	type value struct {
		entity detectors.Entity
		alias  bool
	}
	var values []value
	seen := make(map[string]bool, len(entities))
	covered := make([]bool, len(text))
	cover := func(start, end int) {
		for i := max(start, 0); i < min(end, len(text)); i++ {
			covered[i] = true
		}
	}
	for _, e := range entities {
		cover(e.StartPos, e.EndPos)
		if len(e.Text) >= minSweepLen && !seen[e.Text] {
			values = append(values, value{entity: e})
		}
		seen[e.Text] = true
	}
	fullValues := len(values)
	for _, e := range candidates {
		if _, off := disabled[e.Label]; off {
			continue
		}
		if len(e.Text) < minSweepLen || seen[e.Text] {
			continue
		}
		seen[e.Text] = true
		values = append(values, value{entity: e, alias: true})
	}
	if len(values) == fullValues {
		return nil
	}

	// Longest first, like the duplicate sweep.
	sort.SliceStable(values, func(i, j int) bool {
		return len(values[i].entity.Text) > len(values[j].entity.Text)
	})
	var aliases []detectors.Entity
	for _, v := range values {
		e := v.entity
		for pos := 0; pos < len(text); {
			at := strings.Index(text[pos:], e.Text)
			if at < 0 {
				break
			}
			at += pos
			end := at + len(e.Text)
			if slices.Contains(covered[at:end], true) || (v.alias && !isWholeWord(text, at, end)) {
				pos = at + 1
				continue
			}
			cover(at, end)
			if v.alias {
				e.StartPos, e.EndPos = at, end
				aliases = append(aliases, e)
			}
			pos = end
		}
	}
	return aliases
}

// isWholeWord reports whether text[start:end] is not part of a longer word.
func isWholeWord(text string, start, end int) bool {
	// A combining mark after the value changes its last letter.
	next, _ := utf8.DecodeRuneInString(text[end:])
	if unicode.IsMark(next) {
		return false
	}
	first, _ := utf8.DecodeRuneInString(text[start:])
	joinsBefore := isSpacedWordRune(lastBaseRune(text[:start])) && isSpacedWordRune(first)
	joinsAfter := isSpacedWordRune(lastBaseRune(text[:end])) && isSpacedWordRune(next)
	return !joinsBefore && !joinsAfter
}

// lastBaseRune returns the last rune of s that is not a combining mark.
func lastBaseRune(s string) rune {
	r, _ := utf8.DecodeLastRuneInString(strings.TrimRightFunc(s, unicode.IsMark))
	return r
}

// isSpacedWordRune reports whether r belongs to a word in a script that puts
// spaces between words. Like isWordRune in the structured detector, it treats
// Japanese, Chinese and Korean letters as boundaries, but it accepts letters of
// every other spaced script, since names are not limited to Latin.
func isSpacedWordRune(r rune) bool {
	switch r {
	case '_':
		return true
	case 'ー', 'ｰ', 'ﾞ', 'ﾟ': // kana marks that Unicode assigns to no single script
		return false
	}
	return (unicode.IsLetter(r) || unicode.IsDigit(r)) &&
		!unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul,
			unicode.Thai, unicode.Lao, unicode.Khmer, unicode.Myanmar)
}

// filterDisabledEntities removes entities whose base label is in disabled
// (those pass through unmasked). An empty exclusion set means "nothing is
// disabled", so everything is masked — the fail-closed default.
func filterDisabledEntities(entities []detectors.Entity, disabled map[string]struct{}) []detectors.Entity {
	if len(disabled) == 0 {
		return entities
	}

	filtered := make([]detectors.Entity, 0, len(entities))
	for _, e := range entities {
		if _, ok := disabled[e.Label]; !ok {
			filtered = append(filtered, e)
		}
	}
	return filtered
}

// GetAvailableEntityTypes returns the entity labels the configured detectors
// can emit, excluding any profile's custom regexes. It returns an error rather
// than a partial list when the model is enabled but unavailable.
func (s *MaskingService) GetAvailableEntityTypes() ([]string, error) {
	return s.detectorProvider.EntityTypes()
}

// RestorePII restores using the mappings captured while masking this request,
// even if their global lifetime ended while waiting for the response.
// It uses a single-pass replacer so a restored value is never
// re-substituted; see processor.BuildRestorer.
func (s *MaskingService) RestorePII(text string, maskedToOriginal map[string]string) string {
	return processor.BuildRestorer(maskedToOriginal).Replace(text)
}

// GenerateReplacement generates a replacement for the given PII label and original text
func (s *MaskingService) GenerateReplacement(label, originalText string) string {
	return s.generator.GenerateReplacement(label, originalText)
}
