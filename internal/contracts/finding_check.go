package contracts

import (
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const MaxFindingCheckAssertionBytes = 32 << 10

// FindingCheck binds one assertion and immutable source to an ordinary Run.
// Identity, source membership and revision authority are checked by the owner.
type FindingCheck struct {
	Source    *ArtifactRef `json:"source,omitempty"`
	Baseline  *ArtifactRef `json:"baseline,omitempty"`
	FindingID string       `json:"findingId"`
	Revision  uint64       `json:"revision"`
	ReceiptID string       `json:"receiptId"`
	Assertion string       `json:"assertion"`
}

func (v FindingCheck) Validate() error {
	if v.Source != nil && v.Source.ValidateExact() != nil {
		return Invalidf("invalid exact Finding source archive")
	}
	if v.Baseline != nil && v.Baseline.ValidateExact() != nil {
		return Invalidf("invalid Finding baseline")
	}
	if !ValidResourceID(v.FindingID) || !ValidResourceID(v.ReceiptID) || v.Revision < 1 || v.Revision > MaxExactInteger || !utf8.ValidString(v.Assertion) || strings.TrimSpace(v.Assertion) == "" || len(v.Assertion) > MaxFindingCheckAssertionBytes || strings.ContainsRune(v.Assertion, 0) {
		return Invalidf("invalid Finding check")
	}
	return nil
}

func (v *FindingCheck) UnmarshalJSON(data []byte) error {
	type wire FindingCheck
	var decoded wire
	if err := strictjson.DecodeNonNull(data, &decoded); err != nil {
		return err
	}
	value := FindingCheck(decoded)
	if err := value.Validate(); err != nil {
		return err
	}
	*v = value
	return nil
}

func (v FindingCheck) Clone() FindingCheck {
	if v.Source != nil {
		ref := v.Source.Clone()
		v.Source = &ref
	}
	if v.Baseline != nil {
		ref := v.Baseline.Clone()
		v.Baseline = &ref
	}
	return v
}
