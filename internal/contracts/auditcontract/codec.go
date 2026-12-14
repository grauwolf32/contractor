// Package auditcontract validates the common Audit document boundary. Offline
// validation checks shape and supplied context; it never grants execution authority.
package auditcontract

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"sync"
	"unicode/utf8"

	"strings"

	auditschema "github.com/grauwolf32/contractor/api/audit/v1"
	wireschema "github.com/grauwolf32/contractor/api/v1alpha1"
	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	jsonschema "github.com/santhosh-tekuri/jsonschema/v6"
)

// MaximumDocumentBytes retains the existing Audit JSON-document ceiling.
// Hypotheses, programs and mutation slices have tighter per-kind bounds.
const MaximumDocumentBytes = 8 << 20

var schema = sync.OnceValues(func() (*jsonschema.Schema, error) {
	c, err := auditSchemaCompiler()
	if err != nil {
		return nil, err
	}
	return c.Compile("urn:contractor:audit:v1")
})
var seedSchema = sync.OnceValues(func() (*jsonschema.Schema, error) {
	c, err := auditSchemaCompiler()
	if err != nil {
		return nil, err
	}
	return c.Compile("urn:contractor:audit:v1#/$defs/seed")
})

func auditSchemaCompiler() (*jsonschema.Compiler, error) {
	c := jsonschema.NewCompiler()
	c.UseLoader(localSchemas{})
	var common any
	if err := strictjson.Decode(wireschema.Common, &common); err != nil {
		return nil, err
	}
	if err := c.AddResource("https://contractor.local/schema/v1alpha1/common.schema.json", common); err != nil {
		return nil, err
	}
	var material any
	if err := strictjson.Decode(wireschema.MaterialSet, &material); err != nil {
		return nil, err
	}
	if err := c.AddResource("https://contractor.local/schema/v1alpha1/material-set.schema.json", material); err != nil {
		return nil, err
	}
	var document any
	if err := strictjson.Decode(auditschema.Document, &document); err != nil {
		return nil, err
	}
	if err := c.AddResource("urn:contractor:audit:v1", document); err != nil {
		return nil, err
	}
	return c, nil
}

type localSchemas struct{}

func (localSchemas) Load(string) (any, error) { return nil, errors.New("schema is not embedded") }

var errInvalid = apierror.New(apierror.AuditDocumentInvalid, "audit_document_invalid")

// ValidateResultShape checks the bounded structure of a retained result for
// native Eval json-schema checks. It neither authenticates provenance nor
// evaluates assertions. Acceptance and assembly still require Decode's trusted context.
func ValidateResultShape(kind string, data []byte) error {
	if kind != "contractor.audit.result.v1" && kind != "contractor.audit.conclusions.v1" {
		return errInvalid
	}
	value, err := decode(data)
	if err != nil {
		return err
	}
	if value["schema"] != kind {
		return errInvalid
	}
	return nil
}

// Decode validates a strict, bounded document. For conclusions/results, context
// must be the caller's exact trusted context, never a field of model output.
// Conclusions receive system-derived provenance; results must match it exactly.
// Returned bytes are canonical ordinary JSON, with no storage or execution effects.
func Decode(data, context []byte) ([]byte, error) {
	value, err := decode(data)
	if err != nil {
		return nil, err
	}
	kind := value["schema"]
	if len(context) > 0 && kind != "contractor.audit.result.v1" && kind != "contractor.audit.conclusions.v1" && kind != "contractor.audit.proposals.v1" && kind != PreparedWorkSchema {
		return nil, errInvalid
	}
	switch kind {
	case "contractor.audit.assertions.v1":
		keys := map[string]bool{}
		for _, raw := range value["items"].([]any) {
			item := raw.(map[string]any)
			key := item["key"].(string)
			if keys[key] {
				return nil, errInvalid
			}
			keys[key] = true
			for _, field := range []string{"allowed_methods", "required_evidence"} {
				prior := ""
				for _, entry := range item[field].([]any) {
					text := entry.(string)
					if text <= prior {
						return nil, errInvalid
					}
					prior = text
				}
			}
			seed := map[string]any{"statement": item["statement"], "scope": item["scope"], "grounds": item["grounds"]}
			data, err := strictjson.Canonical(seed)
			if err != nil || len(data) > 32768 {
				return nil, errInvalid
			}
		}
	case PreparedContextSchema:
		if !validPreparedContext(value) {
			return nil, errInvalid
		}
	case PreparedWorkSchema:
		var trusted map[string]any
		if len(context) > 0 {
			trusted, err = decode(context)
			if err != nil || trusted["schema"] != PreparedContextSchema || !validPreparedContext(trusted) {
				return nil, errInvalid
			}
		}
		if !validPreparedWork(value, trusted) {
			return nil, errInvalid
		}
	case "contractor.audit.program.v1":
		if !validProgram(value) {
			return nil, errInvalid
		}
	case "contractor.audit.proposal-context.v1":
		if !validProposalContext(value) {
			return nil, errInvalid
		}
	case "contractor.audit.proposals.v1":
		trusted, contextErr := decode(context)
		if contextErr != nil || trusted["schema"] != "contractor.audit.proposal-context.v1" || !validProposalContext(trusted) {
			return nil, errInvalid
		}
		program := trusted["program"].(map[string]any)
		if !validProposalBudget(value, trusted) || !validProposalMaterialCount(value, trusted) || !validProposals(value, program, trusted["materials"].(map[string]any)) {
			return nil, errInvalid
		}
	case "contractor.audit.context.v1":
		if !validContext(value) {
			return nil, errInvalid
		}
	case "contractor.audit.result.v1", "contractor.audit.conclusions.v1":
		trusted, contextErr := decode(context)
		if contextErr != nil || trusted["schema"] != "contractor.audit.context.v1" || !validContext(trusted) || !assemble(value, trusted) {
			return nil, errInvalid
		}
	}
	result, err := strictjson.Canonical(value)
	if err != nil || len(result) > documentLimit(value["schema"].(string)) {
		return nil, errInvalid
	}
	return result, nil
}

func documentLimit(kind string) int {
	switch kind {
	case PreparedWorkSchema, "contractor.audit.assertions.v1":
		return MaxPreparedWorkBytes
	case "contractor.audit.hypothesis.v1":
		return 32768
	case "contractor.audit.mutation.v1", ProposalsSchema:
		return MaxMutationBytes
	case "contractor.audit.program.v1":
		return 4 << 20
	default:
		return MaximumDocumentBytes
	}
}

func decode(data []byte) (map[string]any, error) {
	if len(data) == 0 || len(data) > MaximumDocumentBytes || !utf8.Valid(data) || !strictjson.ValidUnicodeEscapes(data) {
		return nil, errInvalid
	}
	raw, parseErr := strictjson.DecodeBounded(data, strictjson.Bounds{
		MaxDepth: 64, MaxNodes: 250000, MaxStringBytes: 65536,
	}, func(s string) (float64, bool) {
		n, err := strconv.ParseInt(s, 10, 64)
		return float64(n), err == nil && n >= -contracts.MaxExactInteger && n <= contracts.MaxExactInteger
	})
	value, ok := raw.(map[string]any)
	if parseErr != nil || !ok {
		return nil, errInvalid
	}
	validator, err := schema()
	if err != nil {
		return nil, err
	}
	if validator.Validate(value) != nil || !validBytes(value) || !validSelectors(value) || !validHypothesisSizes(value) {
		return nil, errInvalid
	}
	if len(data) > documentLimit(value["schema"].(string)) {
		return nil, errInvalid
	}

	if value["schema"] == "contractor.audit.mutation.v1" {
		seen := map[string]bool{}
		for _, record := range value["records"].([]any) {
			item := record.(map[string]any)
			identity := fmt.Sprint(item["schema"], "/", item["id"], "/", item["revision"], "/", item["task_id"])
			if seen[identity] {
				return nil, errInvalid
			}
			seen[identity] = true
			encoded, e := strictjson.Canonical(record)
			if e != nil {
				return nil, errInvalid
			}
			if _, e = decode(encoded); e != nil {
				return nil, errInvalid
			}
		}
	}
	return value, nil
}

func validHypothesisSizes(value map[string]any) bool {
	switch value["schema"] {
	case HypothesisSchema:
		return validParentRef(value)
	case "contractor.audit.program.v1", "contractor.audit.proposals.v1":
		for _, seed := range value["hypotheses"].(map[string]any) {
			if !withinHypothesisByteLimit(seed) {
				return false
			}
		}
	case ProposalContextSchema:
		if observations, ok := value["observations"].([]any); ok {
			for _, raw := range observations {
				if h, found := raw.(map[string]any)["hypothesis"]; found && !withinHypothesisByteLimit(h) {
					return false
				}
			}
		}
	case "contractor.audit.context.v1":
		for _, raw := range value["items"].([]any) {
			if hypothesis, ok := raw.(map[string]any)["hypothesis"]; ok && !withinHypothesisByteLimit(hypothesis) {
				return false
			}
		}
	}
	return true
}

func validParentRef(h map[string]any) bool {
	parent, ok := h["parent"].(map[string]any)
	if !ok {
		return true
	}
	origin, ok := h["origin"].(map[string]any)
	return ok && origin["kind"] == "run" && parent["id"] != h["id"] && parent["revision"] == float64(1)
}

func withinHypothesisByteLimit(value any) bool {
	data, err := strictjson.Canonical(value)
	h, ok := value.(map[string]any)
	return ok && err == nil && len(data) <= documentLimit(HypothesisSchema) && validParentRef(h)
}

func checkingBinding(binding map[string]any) bool {
	if _, ok := binding["outputs"].(map[string]any)["result"]; !ok {
		return false
	}
	for _, raw := range binding["inputs"].(map[string]any) {
		if raw.(map[string]any)["source"] == "task-context" {
			return true
		}
	}
	return false
}

func validSelectors(value map[string]any) bool {
	valid := func(raw string) bool {
		id, version, found := strings.Cut(raw, "@")
		return found && contracts.ValidConfigID(id) && contracts.ValidConfigVersion(version)
	}
	switch value["schema"] {
	case "contractor.audit.context.v1":
		return valid(value["workflow_ref"].(string))
	case "contractor.audit.program.v1":
		for _, raw := range value["workflows"].(map[string]any) {
			if !valid(raw.(map[string]any)["ref"].(string)) {
				return false
			}
		}
	}
	return true
}

func validBytes(value any) bool {
	switch v := value.(type) {
	case string:
		return len(v) <= 65536 && !strings.ContainsRune(v, '\x00')
	case []any:
		for _, item := range v {
			if !validBytes(item) {
				return false
			}
		}
	case map[string]any:
		for key, item := range v {
			if key == "parameters" {
				if parameters, ok := item.(map[string]any); ok {
					for _, raw := range parameters {
						if text, ok := raw.(string); ok && len(text) > 4096 {
							return false
						}
					}
				}
			}
			if key == "limitations" {
				if values, ok := item.([]any); ok {
					for _, raw := range values {
						if text, ok := raw.(string); ok && len(text) > 512 {
							return false
						}
					}
				}
			}
			if !validBytes(key) || !validBytes(item) {
				return false
			}
		}
	}
	return true
}

func validProgram(v map[string]any) bool {
	parameters, _ := v["parameters"].(map[string]any)
	usedParameters := map[string]bool{}
	workflows := v["workflows"].(map[string]any)
	inputs := v["inputs"].(map[string]any)
	hypotheses := v["hypotheses"].(map[string]any)
	if v["policy"].(map[string]any)["hypothesis_tree"] == "single_seed" && (len(hypotheses) != 1 || v["seed_source"] != nil) {
		return false
	}
	limits := v["limits"].(map[string]any)
	if limits["batch_size"].(float64) > limits["max_tasks_per_iteration"].(float64) ||
		limits["max_tasks_per_iteration"].(float64) > limits["max_tasks"].(float64) ||
		limits["max_submitted_runs"].(float64) < math.Ceil(limits["max_tasks"].(float64)/limits["batch_size"].(float64)) ||
		limits["max_hypothesis_revisions"].(float64) < limits["max_hypotheses"].(float64) ||
		len(hypotheses) > int(limits["max_hypotheses"].(float64)) ||
		len(v["initial_work"].([]any)) > int(limits["max_tasks_per_iteration"].(float64)) {
		return false
	}
	for _, raw := range workflows {
		binding := raw.(map[string]any)
		parameterInputs, _ := binding["parameter_inputs"].(map[string]any)
		for _, raw := range parameterInputs {
			name := raw.(string)
			if _, exists := parameters[name]; !exists {
				return false
			}
			usedParameters[name] = true
		}
		if ceiling, exists := binding["max_attempts"]; exists && ceiling.(float64) > limits["max_attempts"].(float64) {
			return false
		}
		for _, item := range binding["inputs"].(map[string]any) {
			source := item.(map[string]any)
			if source["source"] == "audit-input" {
				if _, ok := inputs[source["name"].(string)]; !ok {
					return false
				}
			}
		}
	}
	if len(usedParameters) != len(parameters) {
		return false
	}
	if source, exists := v["seed_source"].(map[string]any); exists {
		binding, found := workflows[source["workflow"].(string)].(map[string]any)
		if !found || !checkingBinding(binding) {
			return false
		}
		if input, ok := source["input"].(string); ok {
			slot, found := inputs[input].(map[string]any)
			if !found || slot["required"] != true {
				return false
			}
		}
	}
	seen := map[string]bool{}
	for _, raw := range v["initial_work"].([]any) {
		task := raw.(map[string]any)
		key := task["key"].(string)
		if seen[key] {
			return false
		}
		seen[key] = true
		if _, ok := workflows[task["workflow"].(string)]; !ok {
			return false
		}
		if !validInputSelections(task, workflows[task["workflow"].(string)].(map[string]any), inputs, nil) {
			return false
		}
		if h, ok := task["hypothesis"]; ok {
			if !checkingBinding(workflows[task["workflow"].(string)].(map[string]any)) {
				return false
			}
			if _, ok = hypotheses[h.(string)]; !ok {
				return false
			}
		}
	}
	if c, ok := v["continuation"].(map[string]any); ok {
		if _, ok := workflows[c["workflow"].(string)]; !ok {
			return false
		}
	}
	return true
}

func validProposalContext(value map[string]any) bool {
	remaining := value["remaining_budget"].(map[string]any)
	limits := value["program"].(map[string]any)["limits"].(map[string]any)
	for field, limit := range map[string]string{"tasks": "max_tasks", "hypotheses": "max_hypotheses", "hypothesis_revisions": "max_hypothesis_revisions", "hypothesis_bytes": "max_hypothesis_bytes", "submitted_runs": "max_submitted_runs"} {
		if remaining[field].(float64) > limits[limit].(float64) {
			return false
		}
	}
	materials := value["materials"].(map[string]any)
	originals := value["input_sources"].(map[string]any)
	if len(materials) != len(originals) {
		return false
	}
	budget := &contracts.MaterialBudget{}
	for key, raw := range originals {
		local, exists := materials[key].(map[string]any)
		if !exists || local["scope_kind"] != "run" || local["scope_id"] != value["run_id"] {
			return false
		}
		data, err := strictjson.Canonical(raw)
		var m contracts.MaterialDescriptor
		if err != nil || strictjson.Decode(data, &m) != nil || budget.Add(m) != nil {
			return false
		}
	}
	tasks := map[string]bool{}
	origins := map[string]ObservationOrigin{}
	revisions := map[int]ObservationOrigin{}
	if observations, ok := value["observations"].([]any); ok {
		for _, raw := range observations {
			item := raw.(map[string]any)
			bindings := value["program"].(map[string]any)["workflows"].(map[string]any)
			binding, found := bindings[item["workflow"].(string)].(map[string]any)
			if !found {
				return false
			}
			if _, hypothesis := item["hypothesis"]; hypothesis {
				if _, result := binding["outputs"].(map[string]any)["result"]; !result {
					return false
				}
			}
			key, task := item["key"].(string), item["task_id"].(string)
			if tasks[task] {
				return false
			}
			tasks[task] = true
			if candidates, ok := item["direct_inputs"].(map[string]any); ok {
				if _, checking := binding["outputs"].(map[string]any)["result"]; !checking || materials[key] == nil {
					return false
				}
				for handle, candidate := range candidates {
					fields := candidate.(map[string]any)
					origin := ObservationOrigin{Binding: int(fields["binding"].(float64)), Revision: int(fields["revision"].(float64)), CreatedUS: int64(fields["created_us"].(float64))}
					if prior, found := origins[handle]; found && prior != origin {
						return false
					}
					if prior, found := revisions[origin.Revision]; found && prior != origin {
						return false
					}
					origins[handle], revisions[origin.Revision] = origin, origin
				}
			}
			if _, found := value["materials"].(map[string]any)[key]; !found {
				if _, gap := item["gap"]; !gap {
					return false
				}
			}
		}
	}
	data, err := strictjson.Canonical(value["program"])
	if err != nil {
		return false
	}
	_, err = Decode(data, nil)
	return err == nil
}

func validProposalBudget(value, context map[string]any) bool {
	remaining := context["remaining_budget"].(map[string]any)
	return len(value["work"].([]any)) <= int(remaining["tasks"].(float64)) &&
		len(value["hypotheses"].(map[string]any)) <= int(min(remaining["hypotheses"].(float64), remaining["hypothesis_revisions"].(float64)))
}

func validInputSelections(task, binding, inputs, materials map[string]any) bool {
	selected, ok := task["inputs"].(map[string]any)
	if !ok {
		return true
	}
	for slot, raw := range selected {
		mapping, ok := binding["inputs"].(map[string]any)[slot].(map[string]any)
		if !ok || mapping["source"] != "audit-input" && mapping["source"] != "task-input" {
			return false
		}
		name := raw.(string)
		if materials == nil {
			selected, ok := inputs[name].(map[string]any)
			if !ok {
				return false
			}
			if mapping["source"] == "task-input" {
				continue // The loaded Workflow owns this slot's media contract.
			}
			target := inputs[mapping["name"].(string)].(map[string]any)
			allowed := []string{}
			for _, raw := range target["media_types"].([]any) {
				allowed = append(allowed, raw.(string))
			}
			for _, raw := range selected["media_types"].([]any) {
				if !contracts.AcceptsMediaType(allowed, raw.(string)) {
					return false
				}
			}
			continue
		}
		material, ok := materials[name].(map[string]any)
		if !ok {
			return false
		}
		if mapping["source"] == "task-input" || material["media_type"] == "" {
			continue // Actual selected-ref media is enforced at intake.
		}
		declaration := inputs[mapping["name"].(string)].(map[string]any)
		allowed := []string{}
		for _, media := range declaration["media_types"].([]any) {
			allowed = append(allowed, media.(string))
		}
		if !contracts.AcceptsMediaType(allowed, material["media_type"].(string)) {
			return false
		}
	}
	return true
}

// Exact local aliases deduplicate against their trusted original input identity.
// Metadata/descriptor-byte accounting for new Run selections belongs to intake.
func validProposalMaterialCount(value, context map[string]any) bool {
	selected := map[string]bool{}
	local := map[string]string{}
	for key, original := range context["input_sources"].(map[string]any) {
		data, _ := strictjson.Canonical(original)
		identity := string(data)
		selected[identity] = true
		ref, _ := strictjson.Canonical(context["materials"].(map[string]any)[key].(map[string]any)["ref"])
		local[string(ref)] = identity
	}
	if refs, ok := value["selected_materials"].(map[string]any); ok {
		for _, ref := range refs {
			data, _ := strictjson.Canonical(ref)
			identity, exists := local[string(data)]
			if !exists {
				identity = "selected:" + string(data)
			}
			selected[identity] = true
		}
	}
	return len(selected) <= contracts.MaxSelectedMaterials
}

func validProposals(v, program, materials map[string]any) bool {
	seeds := v["hypotheses"].(map[string]any)
	work := v["work"].([]any)
	if len(seeds)+len(work) > 128 {
		return false
	}
	aliases := map[string]bool{}
	for key := range program["hypotheses"].(map[string]any) {
		aliases[key] = true
	}
	for key := range seeds {
		if aliases[key] {
			return false
		}
		aliases[key] = true
	}
	available := map[string]any{}
	for key, raw := range materials {
		available[key] = raw
	}
	if selected, ok := v["selected_materials"].(map[string]any); ok {
		for key := range selected {
			if _, collision := available[key]; collision {
				return false
			}
			// Metadata and authority are resolved by the accepting owner.
			available[key] = map[string]any{"media_type": ""}
		}
	}
	parents := make(map[string]string)
	for alias, raw := range seeds {
		if parent, ok := raw.(map[string]any)["parent"].(string); ok {
			if !aliases[parent] {
				return false
			}
			parents[alias] = parent
		} else if program["policy"].(map[string]any)["hypothesis_tree"] == "single_seed" {
			// All links resolve and cycles are rejected below. Requiring an
			// edge on each proposal leaves exactly the pinned seed as a sink.
			return false
		}
		if sources, ok := raw.(map[string]any)["sources"].([]any); ok {
			for _, key := range sources {
				if _, found := available[key.(string)]; !found {
					return false
				}
			}
		}
	}
	if !AcyclicParents(parents) {
		return false
	}
	seen := map[string]bool{}
	contents := map[string]bool{}
	for _, raw := range work {
		task := raw.(map[string]any)
		key := task["key"].(string)
		if seen[key] {
			return false
		}
		seen[key] = true
		if _, ok := program["workflows"].(map[string]any)[task["workflow"].(string)]; !ok {
			return false
		}
		if _, producer := program["workflows"].(map[string]any)[task["workflow"].(string)].(map[string]any)["outputs"].(map[string]any)["proposals"]; producer {
			return false
		}
		if !validInputSelections(task, program["workflows"].(map[string]any)[task["workflow"].(string)].(map[string]any), program["inputs"].(map[string]any), available) {
			return false
		}
		if key, ok := task["hypothesis"].(string); ok {
			if !aliases[key] || !checkingBinding(program["workflows"].(map[string]any)[task["workflow"].(string)].(map[string]any)) {
				return false
			}
		}
		var assertion any = task["hypothesis"]
		if alias, ok := assertion.(string); ok {
			if seed, local := seeds[alias]; local {
				assertion = []any{"local", seed}
			}
		}
		inputs, ok := task["inputs"]
		if !ok {
			inputs = map[string]any{}
		}
		content, err := strictjson.Canonical([]any{task["workflow"], task["objective"], inputs, assertion})
		if err != nil || contents[string(content)] {
			return false
		}
		contents[string(content)] = true
	}
	return true
}

func validContext(v map[string]any) bool {
	seen := map[string]bool{}
	tasks := map[string]bool{}
	finding, ordinary := v["finding"].(map[string]any)
	if ordinary && (len(v["items"].([]any)) != 1 || len(finding["assertion"].(string)) > contracts.MaxFindingCheckAssertionBytes) {
		return false
	}
	for _, raw := range v["items"].([]any) {
		item := raw.(map[string]any)
		key := item["item_key"].(string)
		if ordinary && (item["finding_id"] != finding["findingId"] || item["objective"] != finding["assertion"]) || !ordinary && item["finding_id"] != nil {
			return false
		}
		task, _ := item["task_id"].(string)
		if task == "" {
			task, _ = item["finding_id"].(string)
		}
		if seen[key] || tasks[task] {
			return false
		}
		seen[key] = true
		tasks[task] = true
	}
	return true
}

func assemble(v, context map[string]any) bool {
	expected := context["items"].([]any)
	results := v["items"].([]any)
	if len(expected) != len(results) {
		return false
	}
	authored := v["schema"] == "contractor.audit.conclusions.v1"
	members := map[string]map[string]any{}
	for _, raw := range expected {
		item := raw.(map[string]any)
		members[item["item_key"].(string)] = item
	}
	for _, raw := range results {
		item := raw.(map[string]any)
		key := item["item_key"].(string)
		member, ok := members[key]
		if !ok {
			return false
		}
		delete(members, key)
		hypothesis, checking := member["hypothesis"]
		verdict, hasVerdict := item["verdict"]
		_, findingCheck := member["finding_id"]
		checking = checking || findingCheck
		if checking != hasVerdict {
			return false
		}
		if checking && verdict != "inconclusive" && (len(item["tested_conditions"].([]any)) == 0 || len(item["evidence"].([]any)) == 0) {
			return false
		}
		if verdict == "inconclusive" && len(item["limitations"].([]any)) == 0 {
			return false
		}
		for _, evidence := range item["evidence"].([]any) {
			found := false
			for _, allowed := range member["evidence"].([]any) {
				if reflect.DeepEqual(evidence, allowed) {
					found = true
					break
				}
			}
			if !found {
				return false
			}
		}
		origin := map[string]any{"audit_id": context["audit_id"], "run_id": context["run_id"], "task_id": member["task_id"]}
		if findingCheck {
			origin = map[string]any{"run_id": context["run_id"], "finding": context["finding"]}
		}
		if hypothesis != nil {
			snapshot := hypothesis.(map[string]any)
			origin["hypothesis"] = map[string]any{"id": snapshot["id"], "revision": snapshot["revision"]}
		}
		receipts, hasReceipts := member["finding_receipts"]
		if authored {
			item["author"] = "model"
			if hasReceipts {
				item["finding_receipts"] = receipts
			}
			item["origin"] = origin
		} else if item["author"] != "model" || !reflect.DeepEqual(item["origin"], origin) || !reflect.DeepEqual(item["finding_receipts"], receipts) {
			return false
		}
	}
	v["schema"] = "contractor.audit.result.v1"
	return len(members) == 0
}

// ValidateFindingContext verifies the full strict context and the immutable
// ordinary Run pin together, before any Worker or target execution is admitted.
func ValidateFindingContext(data []byte, finding contracts.FindingCheck, runID, projectID, workflowRef, workflowDigest string) error {
	canonical, err := Decode(data, nil)
	if err != nil {
		return err
	}
	var value map[string]any
	if strictjson.Decode(canonical, &value) != nil || value["schema"] != "contractor.audit.context.v1" || value["run_id"] != runID || value["project_id"] != projectID || value["workflow_ref"] != workflowRef || value["workflow_digest"] != workflowDigest {
		return errInvalid
	}
	if value["items"].([]any)[0].(map[string]any)["item_key"] != ExecutionItemKey(0) {
		return errInvalid
	}
	selected, err := strictjson.Canonical(value["finding"])
	if err != nil {
		return errInvalid
	}
	expected, err := strictjson.Canonical(finding)
	if err != nil || string(selected) != string(expected) {
		return errInvalid
	}
	return nil
}
