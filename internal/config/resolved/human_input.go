package resolved

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// HumanInputForm contains the public authoring template. Only the authenticated
// Run owner receives the instantiated request, its deadline and identity.
type HumanInputForm struct {
	Question       string   `json:"question" yaml:"question"`
	Options        []string `json:"options" yaml:"options"`
	TimeoutSeconds int      `json:"timeoutSeconds" yaml:"timeoutSeconds"`
}

func (f HumanInputForm) Validate() error {
	invalid := fmt.Errorf("invalid bounded human input form")
	if len(f.Question) > 2048 || !utf8.ValidString(f.Question) || strings.TrimSpace(f.Question) == "" || f.TimeoutSeconds < 1 || f.TimeoutSeconds > 86400 || !contracts.ValidHumanOptions(f.Options) {
		return invalid
	}
	if b, err := json.Marshal(f); err != nil || len(b) > 4096 {
		return invalid
	}
	return nil
}

func InputForm(args map[string]contracts.ToolArgumentBinding) (HumanInputForm, error) {
	var f HumanInputForm
	if len(args) != 3 {
		return f, fmt.Errorf("human input requires question, options and timeout_seconds")
	}
	for _, b := range args {
		if _, ok := b.Value.(string); b.Source != "literal" || !ok {
			return f, fmt.Errorf("human input requires literal strings")
		}
	}
	f.Question, _ = args["question"].Value.(string)
	choices, _ := args["options"].Value.(string)
	if len(choices) > 8*65 {
		return f, fmt.Errorf("oversized human input options")
	}
	f.Options = strings.Split(choices, ",")
	timeout, _ := args["timeout_seconds"].Value.(string)
	n, err := strconv.Atoi(timeout)
	if err != nil || strconv.Itoa(n) != timeout {
		return f, fmt.Errorf("invalid human input timeout")
	}
	f.TimeoutSeconds = n
	return f, f.Validate()
}

// Only an explicit, sole incoming success edge may convey the decision.
// A consumer cannot fetch a previous answer by a user-selected Run ID.
func validateInputConsumers(w ResolvedWorkflow, edges map[string]map[string]struct{}) error {
	for name, s := range w.Stages {
		if s.Operation == nil {
			continue
		}
		if s.Operation.Ref == contracts.HumanInputOperation {
			if source := w.Stages[w.EntryStage]; source.CanAskHuman() && name == source.ActionGate.Choices[AskHumanAction].NextStage {
				continue
			}
			reader := w.Stages[s.On.Succeeded.NextStage].Operation
			if reader == nil || reader.Ref != contracts.OpenAPIDiff || reader.Arguments["format_from"].Value != name {
				return fmt.Errorf("human input requires a declared format consumer")
			}
			form, err := InputForm(s.Operation.Arguments)
			if err != nil {
				return err
			}
			for _, option := range form.Options {
				if option != "markdown" && option != "json" && option != "both" {
					return fmt.Errorf("unsupported comparison format")
				}
			}
		}
		if s.Operation.Ref != contracts.OpenAPIDiff || len(s.Operation.Arguments) == 0 {
			continue
		}
		source, _ := s.Operation.Arguments["format_from"].Value.(string)
		question := w.Stages[source]
		if name == w.EntryStage || question.Operation == nil || question.Operation.Ref != contracts.HumanInputOperation || question.On.Succeeded.NextStage != name {
			return fmt.Errorf("comparison requires its immediate input stage")
		}
		for from, targets := range edges {
			if _, ok := targets[name]; ok && from != source {
				return fmt.Errorf("comparison cannot bypass its human input stage")
			}
		}
		for output := range s.WorkflowOutputs {
			if w.Outputs[output].Required {
				return fmt.Errorf("selectable report formats must be optional outputs")
			}
		}
	}
	return nil
}
