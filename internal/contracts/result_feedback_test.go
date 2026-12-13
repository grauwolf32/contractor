package contracts

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedResultArtifactFeedback(t *testing.T) {
	type testCase struct {
		Valid bool
		Value json.RawMessage
	}
	var fixture struct {
		Checks, Feedback                   []testCase
		MaxRefs, CheckBytes, FeedbackBytes int
	}
	err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "result-artifact-feedback-cases.json"), &fixture)
	if err != nil || len(fixture.Checks) == 0 || len(fixture.Feedback) == 0 || fixture.MaxRefs != MaxWorkerResultArtifacts || fixture.CheckBytes != MaxResultArtifactCheckBytes || fixture.FeedbackBytes != MaxResultArtifactFeedbackBytes {
		t.Fatalf("invalid shared fixture: %v", err)
	}
	for _, test := range fixture.Checks {
		_, err := DecodePrivateStrict[ResultArtifactCheck](test.Value)
		if (err == nil) != test.Valid {
			t.Errorf("check %s valid=%t, err=%v", test.Value, test.Valid, err)
		}
	}
	for _, test := range fixture.Feedback {
		_, err := DecodePrivateStrict[ResultArtifactFeedback](test.Value)
		if (err == nil) != test.Valid {
			t.Errorf("feedback %s valid=%t, err=%v", test.Value, test.Valid, err)
		}
	}
	revision := "v1"
	check := ResultArtifactCheck{}
	for i := range fixture.MaxRefs + 1 {
		check.Artifacts = append(check.Artifacts, NamedResultArtifact{Slot: fmt.Sprintf("slot-%d", i), Artifact: ArtifactRef{Namespace: "builder", Name: "report", Revision: &revision}})
	}
	if check.Validate() == nil {
		t.Fatal("over-limit check accepted")
	}
	check.Artifacts = check.Artifacts[:fixture.MaxRefs]
	if err := check.Validate(); err != nil {
		t.Fatalf("maximum-sized check refused: %v", err)
	}
}
