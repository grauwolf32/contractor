package evalservice

import (
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
)

func TestCallFeedbackExecutionPin(t *testing.T) {
	pins := func(enabled bool) map[string]any {
		return bindingPinValues(BindingSnapshot{}, map[string]resolved.ResolvedWorkflow{"run": {Stages: map[string]resolved.ResolvedStage{"write": {CheckBeforeNext: enabled}}}})
	}
	a, b := pins(false), pins(true)
	const key = "run/write/$checkBeforeNext"
	exec := b["execution"].(map[string]any)
	if exec[key] != true {
		t.Fatal("unchecked execution difference")
	}
	delete(exec, key)
	if !reflect.DeepEqual(a, b) {
		t.Fatal("changed another comparison dimension or control pin")
	}
}
