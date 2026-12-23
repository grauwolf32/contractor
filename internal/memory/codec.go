// Package memory defines the language-neutral stored Memory note contract.
// It deliberately contains no tool, scheduling, HTTP or persistence policy.
package memory

import (
	"bytes"
	"encoding/json"
	"errors"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/memorycontract"
	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	SchemaVersion       = "contractor.memory-note/v1"
	MediaType           = "application/vnd.contractor.memory-note+json"
	ArtifactNamePrefix  = artifactpolicy.MemoryArtifactPrefix // a reserved Memory binding (ART-R19)
	MaximumPayloadBytes = 32 * 1024
	MaximumNameBytes    = memorycontract.MaximumNoteNameBytes
	MaximumDescription  = 512
	MaximumTags         = 3
	MaximumTagBytes     = 64
	MaximumExactOrdinal = uint64(exactinteger.Max)
)

var tagPattern = regexp.MustCompile(`^[a-z][a-z0-9_-]*$`)

type ErrorReason string

const (
	ReasonName            ErrorReason = "name"
	ReasonContent         ErrorReason = "content"
	ReasonDescription     ErrorReason = "description"
	ReasonTags            ErrorReason = "tags"
	ReasonOrdinal         ErrorReason = "ordinal"
	ReasonPayloadTooLarge ErrorReason = "payload_too_large"
	ReasonMalformed       ErrorReason = "malformed"
	ReasonSchema          ErrorReason = "schema"
	ReasonBindingMismatch ErrorReason = "binding_mismatch"
	ReasonNonCanonical    ErrorReason = "noncanonical"
)

// CodecError intentionally retains only a closed reason. Caller-provided note
// text can therefore never enter an error, log or metric through this type.
type CodecError struct {
	Reason ErrorReason
}

func (e *CodecError) Error() string { return "invalid memory note (" + string(e.Reason) + ")" }

func ErrorReasonOf(err error) (ErrorReason, bool) {
	var codecError *CodecError
	if !errors.As(err, &codecError) {
		return "", false
	}
	return codecError.Reason, true
}

func invalid(reason ErrorReason) error { return &CodecError{Reason: reason} }

// noteProvenance is private to the Run. Workers bind references from
// observed operations. Stored references never grant a new read.
type noteProvenance struct {
	Author           string                  `json:"author"`
	StageExecutionID string                  `json:"stageExecutionId"`
	Kind             string                  `json:"kind"`
	Sources          []contracts.ArtifactRef `json:"sources"`
}

func (p *noteProvenance) valid() bool {
	if !contracts.ValidName(p.Author) || !contracts.ValidResourceID(p.StageExecutionID) || len(p.Sources) < 1 || len(p.Sources) > 4 {
		return false
	}
	switch p.Kind {
	case "assumption", "measurement", "reviewed":
	default:
		return false
	}
	for i, ref := range p.Sources {
		if ref.ValidateExact() != nil || !utf8.ValidString(*ref.Revision) || artifactpolicy.IsModelHiddenBinding(ref.Namespace, ref.Name) {
			return false
		}
		for _, prev := range p.Sources[:i] {
			if prev.SameExact(ref) {
				return false
			}
		}
	}
	return true
}

// StoredNote is the exact timestamp-free Artifact payload. Tags may be
// supplied in arbitrary order to Encode; the returned bytes always contain a
// sorted unique array.
type StoredNote struct {
	SchemaVersion string          `json:"schemaVersion"`
	Name          string          `json:"name"`
	Content       string          `json:"content"`
	Description   string          `json:"description"`
	Tags          []string        `json:"tags"`
	Ordinal       uint64          `json:"ordinal"`
	Provenance    *noteProvenance `json:"provenance,omitempty"`
}

type noteAttribution struct {
	Author       string   `json:"author"`
	Kind         string   `json:"kind"`
	SourceStates []string `json:"source_states"`
}

// Note and Preview are model-facing projections. Storage identity and
// revision are structurally unrepresentable.
type Note struct {
	Provenance  *noteAttribution `json:"provenance,omitempty"`
	Name        string           `json:"name"`
	Content     string           `json:"content"`
	Description string           `json:"description"`
	Tags        []string         `json:"tags"`
	Ordinal     uint64           `json:"ordinal"`
	CreatedAt   time.Time        `json:"created_at"`
	UpdatedAt   time.Time        `json:"updated_at"`
}

type Preview struct {
	Name        string    `json:"name"`
	Description string    `json:"description"`
	Tags        []string  `json:"tags"`
	Ordinal     uint64    `json:"ordinal"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
}

func FullProjection(note StoredNote, createdAt, updatedAt time.Time) Note {
	var attribution *noteAttribution
	if p := note.Provenance; p != nil {
		// A Planner has no Worker observations or assigned read capability.
		states := make([]string, len(p.Sources))
		for i := range states {
			states[i] = "unavailable"
		}
		attribution = &noteAttribution{Author: p.Author, Kind: p.Kind, SourceStates: states}
	}
	return Note{
		Provenance: attribution,
		Name:       note.Name, Content: note.Content, Description: note.Description,
		Tags: append([]string{}, note.Tags...), Ordinal: note.Ordinal,
		CreatedAt: createdAt.UTC(), UpdatedAt: updatedAt.UTC(),
	}
}

func PreviewProjection(note StoredNote, createdAt, updatedAt time.Time) Preview {
	return Preview{
		Name: note.Name, Description: note.Description,
		Tags: append([]string{}, note.Tags...), Ordinal: note.Ordinal,
		CreatedAt: createdAt.UTC(), UpdatedAt: updatedAt.UTC(),
	}
}

func ArtifactName(name string) (string, error) {
	if err := validateName(name); err != nil {
		return "", err
	}
	return ArtifactNamePrefix + name, nil
}

func NameFromArtifact(artifactName string) (string, error) {
	if !strings.HasPrefix(artifactName, ArtifactNamePrefix) {
		return "", invalid(ReasonName)
	}
	name := strings.TrimPrefix(artifactName, ArtifactNamePrefix)
	if err := validateName(name); err != nil {
		return "", err
	}
	return name, nil
}

// Normalize validates author input and returns a detached canonical logical
// value. It is the only path that deduplicates/reorders tags.
func Normalize(note StoredNote) (StoredNote, error) {
	if note.SchemaVersion != SchemaVersion {
		return StoredNote{}, invalid(ReasonSchema)
	}
	if err := validateName(note.Name); err != nil {
		return StoredNote{}, err
	}
	if err := validateContent(note.Content); err != nil {
		return StoredNote{}, invalid(ReasonContent)
	}
	if !utf8.ValidString(note.Description) || len([]byte(note.Description)) > MaximumDescription {
		return StoredNote{}, invalid(ReasonDescription)
	}
	if note.Ordinal > MaximumExactOrdinal {
		return StoredNote{}, invalid(ReasonOrdinal)
	}
	tags, err := normalizeTags(note.Tags)
	if err != nil {
		return StoredNote{}, err
	}
	var provenance *noteProvenance
	if p := note.Provenance; p != nil {
		if !p.valid() {
			return StoredNote{}, invalid(ReasonSchema)
		}
		cloned := *p
		cloned.Sources = make([]contracts.ArtifactRef, len(p.Sources))
		for i, ref := range p.Sources {
			cloned.Sources[i] = ref.Clone()
		}
		provenance = &cloned
	}
	return StoredNote{
		Provenance:    provenance,
		SchemaVersion: SchemaVersion,
		Name:          note.Name,
		Content:       note.Content,
		Description:   note.Description,
		Tags:          tags,
		Ordinal:       note.Ordinal,
	}, nil
}

// Encode returns RFC 8785 canonical JSON and enforces the complete 32-KiB
// payload bound after tag normalization.
func Encode(note StoredNote) ([]byte, error) {
	normalized, err := Normalize(note)
	if err != nil {
		return nil, err
	}
	encoded, err := canonicalBytes(normalized)
	if err != nil {
		return nil, invalid(ReasonMalformed)
	}
	if len(encoded) > MaximumPayloadBytes {
		return nil, invalid(ReasonPayloadTooLarge)
	}
	return encoded, nil
}

// Decode accepts only the exact canonical stored representation. In
// particular, it does not silently repair tag order or duplicate tags.
func Decode(artifactName string, payload []byte) (StoredNote, error) {
	if len(payload) > MaximumPayloadBytes {
		return StoredNote{}, invalid(ReasonPayloadTooLarge)
	}
	var fields map[string]json.RawMessage
	if !utf8.Valid(payload) || strictjson.Decode(payload, &fields) != nil || fields == nil {
		return StoredNote{}, invalid(ReasonMalformed)
	}
	if !storedFields(fields) {
		return StoredNote{}, invalid(ReasonSchema)
	}
	var note StoredNote
	if raw, ok := fields["provenance"]; ok {
		p := new(noteProvenance)
		if strictjson.Decode(raw, p) != nil || !p.valid() {
			return StoredNote{}, invalid(ReasonSchema)
		}
		note.Provenance = p
	}
	var validString bool
	if note.SchemaVersion, validString = decodeString(fields["schemaVersion"]); !validString {
		return StoredNote{}, invalid(ReasonMalformed)
	}
	if note.Name, validString = decodeString(fields["name"]); !validString {
		return StoredNote{}, invalid(ReasonMalformed)
	}
	if note.Content, validString = decodeString(fields["content"]); !validString {
		return StoredNote{}, invalid(ReasonMalformed)
	}
	if note.Description, validString = decodeString(fields["description"]); !validString {
		return StoredNote{}, invalid(ReasonMalformed)
	}
	if bytes.Equal(fields["tags"], []byte("null")) ||
		json.Unmarshal(fields["tags"], &note.Tags) != nil {
		return StoredNote{}, invalid(ReasonMalformed)
	}
	ordinal, ordinalReason := decodeOrdinal(fields["ordinal"])
	if ordinalReason != "" {
		return StoredNote{}, invalid(ordinalReason)
	}
	note.Ordinal = ordinal
	if note.SchemaVersion != SchemaVersion {
		return StoredNote{}, invalid(ReasonSchema)
	}
	if err := validateName(note.Name); err != nil {
		return StoredNote{}, err
	}
	if err := validateContent(note.Content); err != nil {
		return StoredNote{}, invalid(ReasonContent)
	}
	if !utf8.ValidString(note.Description) || len([]byte(note.Description)) > MaximumDescription {
		return StoredNote{}, invalid(ReasonDescription)
	}
	if note.Ordinal > MaximumExactOrdinal {
		return StoredNote{}, invalid(ReasonOrdinal)
	}
	normalizedTags, err := normalizeTags(note.Tags)
	if err != nil || note.Tags == nil || !slices.Equal(note.Tags, normalizedTags) {
		return StoredNote{}, invalid(ReasonTags)
	}
	bindingName, err := NameFromArtifact(artifactName)
	if err != nil {
		return StoredNote{}, err
	}
	if bindingName != note.Name {
		return StoredNote{}, invalid(ReasonBindingMismatch)
	}
	canonical, err := canonicalBytes(note)
	if err != nil {
		return StoredNote{}, invalid(ReasonMalformed)
	}
	if !bytes.Equal(payload, canonical) {
		return StoredNote{}, invalid(ReasonNonCanonical)
	}
	return note, nil
}

func validateName(name string) error {
	if !memorycontract.ValidNoteName(name) {
		return invalid(ReasonName)
	}
	return nil
}

func validateContent(content string) error {
	if content == "" || !utf8.ValidString(content) {
		return invalid(ReasonContent)
	}
	return nil
}

func normalizeTags(tags []string) ([]string, error) {
	unique := make(map[string]struct{}, len(tags))
	for _, tag := range tags {
		if !utf8.ValidString(tag) || len([]byte(tag)) > MaximumTagBytes || !tagPattern.MatchString(tag) {
			return nil, invalid(ReasonTags)
		}
		unique[tag] = struct{}{}
	}
	if len(unique) > MaximumTags {
		return nil, invalid(ReasonTags)
	}
	result := make([]string, 0, len(unique))
	for tag := range unique {
		result = append(result, tag)
	}
	sort.Strings(result)
	return result, nil
}

// Normalize and Decode enforce exact-integer ordinals before canonicalization.
func canonicalBytes(note StoredNote) ([]byte, error) {
	return strictjson.Canonical(note)
}

func storedFields(fields map[string]json.RawMessage) bool {
	expected := 6
	if _, ok := fields["provenance"]; ok {
		expected++
	}
	if len(fields) != expected {
		return false
	}
	for _, name := range []string{"schemaVersion", "name", "content", "description", "tags", "ordinal"} {
		if _, ok := fields[name]; !ok {
			return false
		}
	}
	return true
}

func decodeString(raw json.RawMessage) (string, bool) {
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return "", false
	}
	result, ok := value.(string)
	return result, ok
}

func decodeOrdinal(raw json.RawMessage) (uint64, ErrorReason) {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var value json.Number
	if err := decoder.Decode(&value); err != nil || strictjson.RequireEOF(decoder) != nil {
		return 0, ReasonMalformed
	}
	text := value.String()
	if strings.HasPrefix(text, "-") {
		return 0, ReasonOrdinal
	}
	if strings.ContainsAny(text, ".eE") {
		return 0, ReasonMalformed
	}
	ordinal, err := strconv.ParseUint(text, 10, 64)
	if err != nil {
		return 0, ReasonOrdinal
	}
	return ordinal, ""
}
