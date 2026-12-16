package main

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	c "github.com/grauwolf32/contractor/internal/contracts"
)

// Authoring metadata only. The resolved loader and domain modules still own
// conditional validation. An empty input group accepts no files, "*" denotes
// user-named slots. Separate groups are mutually exclusive alternatives.
type slot struct {
	Name     string   `json:"name"`
	Required bool     `json:"required"`
	Types    []string `json:"types,omitempty"`
}

type operation struct {
	Ref       string   `json:"ref"`
	Group     string   `json:"group"`
	Title     string   `json:"title"`
	Purpose   string   `json:"purpose"`
	Inputs    [][]slot `json:"inputs"`
	Binding   string   `json:"binding"`
	Arguments []slot   `json:"arguments"`
	Outputs   []slot   `json:"outputs"`
	Project   bool     `json:"project"`
	Write     string   `json:"write"`
	Conflict  string   `json:"conflict"`
}

func slots(required bool, names ...string) []slot {
	result := make([]slot, 0, len(names))
	for _, name := range names {
		result = append(result, slot{Name: name, Required: required})
	}
	return result
}

func catalog() ([]operation, error) {
	const (
		compare  = "Compare"
		docs     = "Documents"
		files    = "Files and memory"
		api      = "Maps and API contracts"
		common   = "Prediction tables"
		fixed    = "Fixed pool"
		binary   = "Binary forecasts"
		budget   = "Action selection"
		sitemap  = "application/vnd.contractor.project-sitemap+json"
		jsonType = "application/json"
	)
	source := c.ArtifactTransforms()
	var list []operation
	add := func(ref, group, title, purpose string) *operation {
		op := operation{Ref: ref, Group: group, Title: title, Purpose: purpose, Binding: "string", Arguments: []slot{}, Outputs: []slot{}}
		if shape, ok := source[ref]; ok {
			delete(source, ref)
			inputs := []slot{}
			if shape.Inputs == nil {
				inputs = slots(true, "*")
			}
			for _, name := range slices.Sorted(maps.Keys(shape.Inputs)) {
				inputs = append(inputs, slot{Name: name, Required: shape.Inputs[name]})
			}
			op.Inputs = [][]slot{inputs}
			for _, name := range slices.Sorted(maps.Keys(shape.Outputs)) {
				op.Outputs = append(op.Outputs, slot{name, true, shape.Outputs[name]})
			}
		}
		list = append(list, op)
		return &list[len(list)-1]
	}
	add(c.ArtifactTextDiff, compare, "Text", "Compare two UTF-8 documents. Without a baseline the patch explains why comparison was skipped.")
	add(c.SourceDiff, compare, "Source", "Compare two source ZIPs by path and digest. Only text changes produce patch lines.")
	comparison := add(c.OpenAPIDiff, compare, "OpenAPI", "Compare YAML or JSON contracts by method and path. Set format_from to the preceding question and make both outputs optional to let the owner choose the formats.")
	comparison.Binding = "literal"
	comparison.Arguments = slots(false, "format_from")
	op := add(c.DocumentMergeReview, docs, "Merge with review", "Merge edits to one document type. A conflict leaves only the Run report.")
	op.Conflict = "report"
	add(c.JSONMerge, docs, "Merge JSON by field", "Merge independent edits to JSON objects against a common base. Arrays are indivisible. Conflicting edits produce no document.")
	for _, ref := range []string{c.DocumentRebase, c.DocumentApply} {
		if ref == c.DocumentRebase {
			op = add(ref, docs, "Rebase", "Rebase a Run output on the current Project document. A conflict leaves only the Run report.")
			op.Conflict = "report"
		} else {
			op = add(ref, docs, "Apply", "Adopt the reviewed Run output only at the selected revision. A conflict leaves no report.")
			op.Conflict = "fail"
			op.Write = "Replaces the current Project document with a new revision."
		}
		op.Project = true
		op.Binding = "parameter"
		op.Arguments = slots(true, "source_run", "source_output", "source_revision", "base_input")
	}
	add(c.DocumentValidate, docs, "Validate document", "Check the syntax of one JSON or YAML document. Return a report tied to its exact revision.")
	op = add(c.DocumentCompose, docs, "Compose Markdown", "Combine named Markdown sections in slot order or use one verified materials set. Filter the set by text/markdown and cite the original revisions.")
	op.Inputs = [][]slot{slots(true, "materials"), slots(true, "*")}
	op = add(c.HumanInputOperation, docs, "Ask the owner", "Wait for one choice. Use comma-separated report formats and a reply timeout of 1 to 86400 seconds.")
	op.Inputs = [][]slot{{}}
	op.Binding = "literal"
	op.Arguments = slots(true, "question", "options", "timeout_seconds")
	op = add(c.ArtifactCopyOperation, files, "Copy", "Fork one visible artifact in this Run. The copy keeps its source media type.")
	op.Inputs = [][]slot{slots(true, "source")}
	op.Outputs = slots(true, "copied")
	op = add(c.MemorySnapshotOperation, files, "Memory snapshot", "Export selected notes from the Run as JSON.")
	op.Inputs = [][]slot{{}}
	op.Arguments = slots(true, "namespace", "notes")
	op.Outputs = []slot{{"snapshot", true, []string{jsonType}}}
	add(c.ArtifactManifest, files, "Manifest", "List exact revisions, sizes, media types and digests for named files.")
	op = add(c.ManifestCheck, files, "Check manifest", "Compare required named files by size, media type and digest. Use exact for a complete match, or subset to permit extra entries. Only subset allows an optional manifest.")
	op.Inputs = [][]slot{slots(true, "manifest", "*")}
	op.Arguments = slots(true, "mode")
	op.Binding = "literal"
	add(c.ArtifactArchive, files, "Archive", "Package named files and a manifest in a ZIP.")
	add(c.MaterialSetMerge, files, "Merge material sets", "Combine two distinct material-set inputs into one flat JSON selection without duplicates.")
	add(c.WorkspaceOverlayMerge, files, "Merge workspace changes", "Merge two overlay states against the same source ZIP. Conflicting edits fail.")
	for _, ref := range []string{c.SitemapReconcileOperation, c.SitemapApplyOperation} {
		if ref == c.SitemapReconcileOperation {
			op = add(ref, api, "Preview map changes", "Compare the selected map and OpenAPI contract. The live map stays unchanged.")
		} else {
			op = add(ref, api, "Apply map changes", "Apply one contract to the live map. A stale selection fails without refreshing it.")
			op.Write = "Updates the Project map even when no output files are requested."
		}
		op.Project = true
		op.Inputs = [][]slot{slots(true, "sitemap", "openapi")}
		op.Arguments = append(slots(true, "origin", "contract"), slots(false, "deployment")...)
		op.Outputs = []slot{{"sitemap", false, []string{sitemap}}, {"report", false, []string{jsonType}}}
	}
	op = add(c.OpenAPIPrepareWorkOperation, api, "Prepare work", "Prepare a list from an OpenAPI contract. Request selection uses additional string parameters and optional JSON request values.")
	op.Project = true
	op.Inputs = [][]slot{append(slots(true, "openapi"), slots(false, "request_values")...)}
	op.Arguments = append(slots(true, "workflow", "selection", "max_items"), slots(false, "scanner", "server", "operations", "test_parameters", "credential_id")...)
	op.Outputs = []slot{{"work", true, []string{jsonType}}}
	op = add(c.PublishFindingsOperation, "Findings", "Publish findings", "Record selected candidates and evidence or one flat material set. Counts appear in the Stage summary.")
	op.Inputs = [][]slot{slots(true, "candidates", "evidence"), slots(true, "materials")}
	op.Project = true
	op.Write = "Writes Project findings. Items already committed remain if a later item fails."
	add(c.RegistrySnapshot, common, "Registry snapshot", "Freeze selected Project hypotheses in a JSON registry.").Project = true
	op = add(c.EvaluateRules, common, "Evaluate rules", "Use a required vocabulary for a typed prediction table. Omit the slot for Run-local binary forecasts with integer rules.")
	op.Inputs = [][]slot{slots(true, "menu", "registry", "rules", "vocabulary"), slots(true, "menu", "registry", "rules")}
	op = add(c.ComparePredictions, common, "Compare predictions", "Compare a table with selected Project observations or prepare a Reviewer evidence table from one exact Run state.")
	op.Inputs = [][]slot{slots(true, "selection", "tree"), slots(true, "state")}
	op.Project = true
	add(c.SelectQuestion, budget, "Select question", "Choose an open question by separated pairs and forecast coverage from a generated JSON menu.")
	op = add(c.SelectCheck, fixed, "Select check", "Choose from a fixed JSON proposal pool with a literal strategy.")
	op.Binding = "literal"
	op.Arguments = slots(true, "strategy")
	add(c.RecordObservation, fixed, "Record observation", "Check the JSON decision and measurement and update the proposal pool.")
	add(c.ResolveObservations, binary, "Resolve observations", "Resolve a Project selection against the frozen JSON tree into facts and evidence.").Project = true
	add(c.RankCandidates, binary, "Rank candidates", "Rank binary forecasts using JSON facts and evidence, accounting for shared noise.")
	op = add(c.ParameterToArtifact, budget, "JSON from a parameter", "Bind collected to one required string parameter at entry stage handoff. Keep the exact JSON object or array private to this Run.")
	op.Binding = "parameter"
	op.Arguments = slots(true, c.ParameterArtifactArgument)
	op = add(c.SelectAction, budget, "Select action", "Choose a permitted action from JSON state and a pinned source within the token budget. Use cutoff only with explore-verify. Only epsilon-greedy requires seed and epsilonPpm. By default stop abstains. To accept a scoped conclusion pin evidence, calibration and origins on both exits.")
	op.Binding = "literal"
	op.Arguments = append(slots(true, "strategy"), slots(false, "mode", "cutoff", "epsilonPpm", "seed", "evidence", "calibration", "origins")...)
	op = add(c.ApplyActionResult, budget, "Apply action result", "Apply the selected action result to the exact previous state, or seed from a retained Project comparison. Both paths require a pinned source and a Run token budget.")
	op.Inputs = [][]slot{slots(true, "decision", "result", "source", "state"), slots(true, "comparison", "selection", "source", "state", "tree")}
	if len(source) > 0 {
		return nil, fmt.Errorf("missing descriptions for %v", slices.Sorted(maps.Keys(source)))
	}
	seen := map[string]bool{}
	for _, op := range list {
		if seen[op.Ref] || len(op.Inputs) == 0 || strings.TrimSpace(op.Purpose) == "" {
			return nil, fmt.Errorf("duplicate or incomplete description for %s", op.Ref)
		}
		seen[op.Ref] = true
	}
	return list, nil
}
