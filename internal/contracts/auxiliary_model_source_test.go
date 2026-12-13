package contracts_test

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func TestSharedAuxiliaryModelSource(t *testing.T) {
	var cases struct {
		Valid, Invalid, InvariantInvalid []json.RawMessage
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "auxiliary-model-source.json"), &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases.Valid) == 0 || len(cases.Invalid) < 4 || len(cases.InvariantInvalid) == 0 {
		t.Fatal("incomplete composition fixture")
	}
	compiler, ids := privateSchemaCompiler(t)
	schema, err := compiler.Compile(ids["common.schema.json"] + "#/$defs/workerSummarizerModelPolicy")
	if err != nil {
		t.Fatal(err)
	}
	for _, group := range []struct {
		values        []json.RawMessage
		valid, schema bool
	}{
		{cases.Valid, true, true}, {cases.Invalid, false, true}, {cases.InvariantInvalid, false, false},
	} {
		for _, raw := range group.values {
			var policy contracts.ResolvedModelPolicy
			err := strictjson.Decode(raw, &policy)
			if err == nil {
				err = policy.ValidateForWorkerSummarizer()
			}
			if (err == nil) != group.valid {
				t.Fatalf("valid=%t: %v", group.valid, err)
			}
			if group.schema {
				var value any
				if err := json.Unmarshal(raw, &value); err != nil {
					t.Fatal(err)
				}
				if err := schema.Validate(value); (err == nil) != group.valid {
					t.Fatalf("schema valid=%t: %v", group.valid, err)
				}
			}
			if group.valid {
				if policy.InferencePolicy().Ref != policy.ModelSource.Ref {
					t.Fatal("wrong source")
				}
				copy := policy.Clone()
				copy.ModelSource.Model = "changed"
				if policy.ModelSource.Model == "changed" {
					t.Fatal("clone shares source")
				}
				if policy.ValidateForWorker(false) == nil || policy.ValidateForPlanner() == nil {
					t.Fatal("primary model accepted a source")
				}
			}
		}
	}
}
