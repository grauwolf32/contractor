package resolved

import (
	"fmt"
	"reflect"
	"strconv"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// No concurrent Stages or new kind of execution. Positions are immutable
// in the compiled graph and independent of placement and allocation IDs.
const MaxForkBranches = 8

type ForkStep struct {
	Count    int  `json:"count" strictjson:"required"`
	Position int  `json:"position" strictjson:"required"`
	Resume   bool `json:"resume" strictjson:"required"`
}

func (f *ForkStep) Capture() bool   { return f != nil && f.Position == 0 }
func (f *ForkStep) Join() bool      { return f != nil && f.Position == f.Count+1 }
func ForkInput(position int) string { return "branch_" + strconv.Itoa(position) }

func (s ResolvedStage) CanCheckpoint() bool { return s.CanAskHuman() || s.Fork.Capture() }

func branchInput(s ResolvedStage) (ContextArtifact, error) {
	if len(s.Result.Artifacts) == 1 {
		for _, slot := range s.Result.Artifacts {
			if slot.Required && slot.From != nil {
				return ContextArtifact{Namespace: slot.From.Namespace, Name: slot.From.Name, Required: true}, nil
			}
		}
	}
	return ContextArtifact{}, fmt.Errorf("each branch requires one bound result")
}

// CompileFork makes an explicit sequence or repeats one branch definition.
// The ordinary success edges of the authored graph must agree with the plan.
func (w *ResolvedWorkflow) CompileFork(count int, names []string, join string, resume bool) error {
	if count < 1 || count > MaxForkBranches || len(names) != 1 && len(names) != count || len(w.Stages) != len(names)+2 {
		return fmt.Errorf("fork requires 1..%d branches and one join", MaxForkBranches)
	}
	seen := map[string]bool{}
	prev := ""
	for _, name := range append(append([]string{w.EntryStage}, names...), join) {
		stage, ok := w.Stages[name]
		if !ok || seen[name] || stage.Fork != nil || prev != "" && w.Stages[prev].On.Succeeded.NextStage != name {
			return fmt.Errorf("fork order or participant mismatch at %q", name)
		}
		seen[name] = true
		prev = name
	}
	if len(names) == 1 && count > 1 {
		base := w.Stages[names[0]]
		if _, err := branchInput(base); err != nil {
			return err
		}
		for i := 2; i <= count; i++ {
			name := names[0] + "_" + strconv.Itoa(i)
			if _, ok := w.Stages[name]; ok || ValidateWorkflowName("branch", name) != nil {
				return fmt.Errorf("invalid repeated branch name")
			}
			stage := cloneStage(base)
			for k, a := range stage.Agents {
				a.Namespace += "_" + strconv.Itoa(i)
				if ValidateArtifactComponent("branch namespace", a.Namespace) != nil {
					return fmt.Errorf("invalid repeated namespace")
				}
				stage.Agents[k] = a
				for _, slot := range stage.Result.Artifacts {
					slot.From.Namespace = a.Namespace
				}
			}
			prior := names[len(names)-1]
			last := w.Stages[prior]
			last.On.Succeeded.NextStage = name
			w.Stages[prior] = last
			w.Stages[name] = stage
			names = append(names, name)
		}
	}
	receiver := w.Stages[join]
	if len(receiver.Context.Artifacts) != 0 {
		return fmt.Errorf("join inputs are derived from the fork")
	}
	receiver.Context.Artifacts = map[string]ContextArtifact{}
	for i, name := range names {
		input, err := branchInput(w.Stages[name])
		if err != nil {
			return err
		}
		receiver.Context.Artifacts[ForkInput(i+1)] = input
	}
	w.Stages[join] = receiver
	for i, name := range append(append([]string{w.EntryStage}, names...), join) {
		stage := w.Stages[name]
		stage.Fork = &ForkStep{Position: i, Count: count, Resume: resume}
		w.Stages[name] = stage
	}
	return nil
}

// Validate again after Run overrides and when reading a durable snapshot.
// Identical model, gateway and credential are the initial disclosure policy.
// The only shared data are read excerpts pinned by the source Stage.
func (w ResolvedWorkflow) validateFork() error {
	entry := w.Stages[w.EntryStage]
	f := entry.Fork
	if f == nil {
		for _, s := range w.Stages {
			if s.Fork != nil {
				return fmt.Errorf("orphaned fork participant")
			}
		}
		return nil
	}
	if !f.Capture() || f.Count < 1 || f.Count > MaxForkBranches || len(w.Stages) != f.Count+2 ||
		w.AuditTask != nil || w.StageTimeoutSeconds == 0 || w.TokenBudget == nil || w.TokenBudget.VerificationReserve != 0 ||
		len(entry.Context.Artifacts) == 0 || len(entry.Result.Artifacts) != 0 {
		return fmt.Errorf("fork requires a standalone source, ordinary token budget and exact inputs")
	}
	for _, ref := range entry.Context.Artifacts {
		if ref.Namespace != "inputs" || !ref.Required {
			return fmt.Errorf("fork requires mandatory input bindings")
		}
	}
	var origin ResolvedConsumerExecutionConfig
	var author ResolvedAgentBinding
	names := map[string]bool{}
	spaces := map[string]bool{}
	want := map[string]ContextArtifact{}
	left := w.TokenBudget.MaxTotalTokens
	name := w.EntryStage
	for i := 0; i <= f.Count+1; i++ {
		s, ok := w.Stages[name]
		if !ok || names[name] || s.Fork == nil || *s.Fork != (ForkStep{Count: f.Count, Position: i, Resume: f.Resume}) ||
			s.Operation != nil || s.Planner.Selector() != PassthroughPlanner || len(s.Agents) != 1 || len(s.ExecutionConfig.Agents) != 1 ||
			s.ActionGate != nil || s.ResultGate != nil || s.On.Failed.Kind != TransitionFail || s.On.Interrupted.Kind != TransitionFail ||
			s.On.Summarized != nil || s.Context.Workspace != nil || len(s.Context.Documents) > 0 || s.CheckBeforeNext ||
			s.TokenGrant == nil || s.TokenGrant.Verification || s.PlannerContextManagement != nil {
			return fmt.Errorf("invalid fork participant %q", name)
		}
		names[name] = true
		cost, err := s.TokenAmount()
		if err != nil || cost <= 0 || cost > left {
			return fmt.Errorf("fork exceeds the Workflow token budget at %q", name)
		}
		left -= cost
		branch := i > 0 && i <= f.Count
		for k, a := range s.Agents {
			if err := contracts.ValidateForkWorker(a.Template, s.Session, contracts.EffectiveContextManagement(a.ContextManagement, a.Template), branch); err != nil {
				return fmt.Errorf("fork %s: %w", name, err)
			}
			config := s.ExecutionConfig.Agents[k]
			config.Origins = ExecutionConfigOrigins{}
			if i == 0 {
				origin, author = config, a
			}
			if config.ModelPolicy.IsZero() || !reflect.DeepEqual(config, origin) || config.ModelPolicy.MaxTotalTokens <= 0 || int64(config.ModelPolicy.MaxTotalTokens) > cost {
				return fmt.Errorf("fork requires the same funded model destination at %q", name)
			}
			if s.Fork.Join() && f.Resume {
				if !reflect.DeepEqual(a, author) {
					return fmt.Errorf("fork resume requires the original author")
				}
			} else if spaces[a.Namespace] {
				return fmt.Errorf("shared fork namespace %q", a.Namespace)
			}
			spaces[a.Namespace] = true
			if branch {
				in, err := branchInput(s)
				if err != nil || in.Namespace != a.Namespace || len(s.Context.Artifacts) != 0 {
					return fmt.Errorf("invalid branch bindings at %q", name)
				}
				want[ForkInput(i)] = in
			}
		}
		if s.Fork.Join() {
			if !reflect.DeepEqual(want, s.Context.Artifacts) || !s.ChecksWorkerResults() {
				return fmt.Errorf("invalid fork join")
			}
		} else if s.On.Succeeded.Kind != TransitionNext || len(s.WorkflowOutputs) != 0 || strings.TrimSpace(s.On.Succeeded.NextStage) == "" {
			return fmt.Errorf("missing fork continuation")
		}
		name = s.On.Succeeded.NextStage
	}
	return nil
}
