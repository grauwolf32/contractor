package findingintake

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func TestSharedWorkerOperationHistory(t *testing.T) {
	var fixture struct {
		Record                                         map[string]any
		RunRef                                         contracts.ArtifactRef
		History                                        findinghistory.Record
		MaxRecordBytes, MaxHistoryBytes, MaxOperations int
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "operation-history.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	raw, err := strictjson.Canonical(fixture.Record)
	if err != nil {
		t.Fatal(err)
	}
	digest := auditdomain.DigestBytes(raw)
	if fixture.MaxRecordBytes != maxOperationBytes || fixture.MaxHistoryBytes != maxOperationHistoryBytes || fixture.MaxOperations != MaxEvidenceRefs {
		t.Fatal("operation limits disagree")
	}
	if fixture.RunRef.Name != operationName(fixture.Record["allocationId"].(string), fixture.Record["invocationId"].(string), digest) || ValidateOperationRefs([]contracts.ArtifactRef{fixture.RunRef}) != nil {
		t.Fatal("operation binding mismatch")
	}
	if fixture.History.ID != auditdomain.FindingSourceHistoryName(fixture.History.ReceiptID, fixture.History.Kind, fixture.History.RunID) || fixture.History.CreatedAt.IsZero() || fixture.History.Kind != "operations" || len(fixture.History.Operations) != 1 {
		t.Fatal("invalid history projection")
	}
	meta := fixture.History.Operations[0]
	if meta.Validate() != nil || meta.MediaType != operationMediaType || meta.Digest != digest || meta.SizeBytes != int64(len(raw)) {
		t.Fatal("record metadata mismatch")
	}
}

func TestOperationHeaderAndReplayBounds(t *testing.T) {
	revision := "rev-1"
	refs := make([]contracts.ArtifactRef, MaxEvidenceRefs+1)
	for i := range refs {
		refs[i] = contracts.ArtifactRef{Namespace: "worker", Name: fmt.Sprintf("operation-%064x", i), Revision: &revision}
	}
	if ValidateOperationRefs(refs[:MaxEvidenceRefs]) != nil {
		t.Fatal("declared maximum rejected")
	}
	for _, bad := range [][]contracts.ArtifactRef{{}, refs, {refs[0], refs[0]}, {{Namespace: "worker", Name: refs[0].Name}}, {{Namespace: "worker", Name: "operation-" + strings.Repeat("X", 64), Revision: &revision}}} {
		if ValidateOperationRefs(bad) == nil {
			t.Fatal("accepted invalid operation reference")
		}
	}
	input := testSubmission("invocation-1", "one", []contracts.ArtifactRef{{Namespace: "inputs", Name: "document", Revision: &revision}})
	input.OperationRefs = refs[:2]
	if _, err := canonicalize(input); err == nil {
		t.Fatal("more calls than selected materials")
	}
	for _, raw := range []string{`{"operationRefs":null}`, `{"operationRefs":[]}`} {
		var malformed Submission
		if strictjson.Decode([]byte(raw), &malformed) == nil {
			t.Fatal("explicit empty selection accepted")
		}
	}
}
