package contracts

import "fmt"

const (
	MaxResultArtifactCheckBytes    = 1 << 20
	MaxResultArtifactFeedbackBytes = 4 << 10
)

// ResultArtifactCheck contains only exact, invocation-observed material. The
// grant supplies the Stage, result bindings and accepted media independently.
type ResultArtifactCheck struct {
	Artifacts []NamedResultArtifact `json:"artifacts" strictjson:"required"`
}

type NamedResultArtifact struct {
	Slot     string      `json:"slot" strictjson:"required"`
	Artifact ArtifactRef `json:"artifact" strictjson:"required"`
}

func (r ResultArtifactCheck) Validate() error {
	if r.Artifacts == nil || len(r.Artifacts) > MaxWorkerResultArtifacts {
		return Invalidf("result artifact check exceeds its bound")
	}
	seen := make(map[string]bool, len(r.Artifacts))
	for _, item := range r.Artifacts {
		if !ValidName(item.Slot) || seen[item.Slot] || item.Artifact.ValidateExact() != nil {
			return Invalidf("result artifact check has an invalid slot or exact revision")
		}
		seen[item.Slot] = true
	}
	return nil
}

// ResultArtifactFeedback reports eligibility of these exact artifacts only.
// Expected is one accepted canonical media type, never an unbounded list.
type ResultArtifactFeedback struct {
	Kind     string  `json:"kind" strictjson:"required"`
	Slot     *string `json:"slot,omitempty"`
	Expected *string `json:"expected,omitempty"`
	Actual   *string `json:"actual,omitempty"`
}

func (r ResultArtifactFeedback) Validate() error {
	switch r.Kind {
	case "eligible":
		if r.Slot == nil && r.Expected == nil && r.Actual == nil {
			return nil
		}
	case "missing_required":
		if r.Slot != nil && ValidName(*r.Slot) && r.Expected == nil && r.Actual == nil {
			return nil
		}
	case "wrong_media":
		if r.Slot != nil && ValidName(*r.Slot) && r.Expected != nil && r.Actual != nil && ValidMediaType(*r.Expected) && ValidMediaType(*r.Actual) && *r.Expected != *r.Actual {
			return nil
		}
	}
	return Invalidf("invalid result artifact feedback")
}

func (r ResultArtifactFeedback) Message() string {
	if r.Validate() != nil {
		return ""
	}
	switch r.Kind {
	case "missing_required":
		return fmt.Sprintf("Required result %q is missing.", *r.Slot)
	case "wrong_media":
		return fmt.Sprintf("Result %q has media type %s. An accepted media type is %s.", *r.Slot, *r.Actual, *r.Expected)
	default:
		return ""
	}
}
