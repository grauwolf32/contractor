package streamline

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/planner/stateview"
)

const (
	getWorkspaceCoverageToolName = "get_workspace_coverage"
	listReadFilesToolName        = "list_read_files"
	listUnreadFilesToolName      = "list_unread_files"
	getWorkerToolUsageToolName   = "get_worker_tool_usage"
)

var stateToolNames = [...]string{
	getWorkspaceCoverageToolName,
	listReadFilesToolName,
	listUnreadFilesToolName,
	getWorkerToolUsageToolName,
}

type stateToolArgs struct {
	WorkerName string
	Cursor     string
	Limit      int
}

func (p *streamlinePlanner) callStateTool(
	ctx context.Context, state *executionState, operation string, raw map[string]any,
) map[string]any {
	started := time.Now()
	args, code := decodeStateToolArgs(operation, p.profile.routesWorkers, raw)
	binding, bindingOK := p.resolveWorkerBinding(p.stateBindings(operation), args.WorkerName)
	if p.profile.routesWorkers && !bindingOK {
		code = stateview.CodeUnavailable
	}
	safeArguments := stateMetricArguments(operation, binding, args)
	if code != "" {
		failure := stateToolFailure(&stateview.Error{Code: code, Retryable: false})
		state.recordTool(
			operation, safeArguments, false, time.Since(started), 0, &failure,
		)
		return stateFailureResult(failure)
	}

	var value any
	var err error
	switch operation {
	case getWorkspaceCoverageToolName:
		value, err = p.stateViews.GetWorkspaceCoverage(ctx, binding.logicalName)
	case listReadFilesToolName:
		value, err = p.stateViews.ListReadFiles(
			ctx, binding.logicalName, args.Cursor, args.Limit,
		)
	case listUnreadFilesToolName:
		value, err = p.stateViews.ListUnreadFiles(
			ctx, binding.logicalName, args.Cursor, args.Limit,
		)
	case getWorkerToolUsageToolName:
		value, err = p.stateViews.GetWorkerToolUsage(ctx, binding.logicalName)
	default:
		err = &stateview.Error{Code: stateview.CodeRequestInvalid, Retryable: false}
	}
	if err != nil {
		failure := stateToolFailure(err)
		state.recordTool(
			operation, safeArguments, false, time.Since(started), 0, &failure,
		)
		return stateFailureResult(failure)
	}
	output, encodedSize := stateSuccessResult(operation, value)
	addStateResultMetrics(safeArguments, value)
	state.recordTool(
		operation, safeArguments, true, time.Since(started), encodedSize, nil,
	)
	return output
}

func (p *streamlinePlanner) stateBindings(operation string) []workerBinding {
	result := make([]workerBinding, 0, len(p.workers))
	for _, binding := range p.workers {
		if operation == getWorkerToolUsageToolName || binding.workspaceState {
			result = append(result, binding)
		}
	}
	return result
}

func decodeStateToolArgs(operation string, router bool, values map[string]any) (stateToolArgs, string) {
	var ok bool
	result := stateToolArgs{Limit: 100}
	allowed := map[string]struct{}{}
	if router {
		allowed["worker_name"] = struct{}{}
		worker, present := values["worker_name"]
		if !present {
			return result, stateview.CodeUnavailable
		}
		result.WorkerName, ok = worker.(string)
		if !ok || result.WorkerName == "" {
			return result, stateview.CodeUnavailable
		}
	} else if _, present := values["worker_name"]; present {
		return result, stateview.CodeRequestInvalid
	}
	switch operation {
	case listReadFilesToolName, listUnreadFilesToolName:
		allowed["cursor"] = struct{}{}
		allowed["limit"] = struct{}{}
		if rawCursor, present := values["cursor"]; present {
			result.Cursor, ok = rawCursor.(string)
			if !ok || len(result.Cursor) > 128 {
				return result, stateview.CodeRequestInvalid
			}
		}
		if rawLimit, present := values["limit"]; present {
			result.Limit, ok = stateToolInteger(rawLimit)
			if !ok || result.Limit < 1 || result.Limit > 100 {
				return result, stateview.CodeRequestInvalid
			}
		}
	case getWorkspaceCoverageToolName, getWorkerToolUsageToolName:
	default:
		return result, stateview.CodeRequestInvalid
	}
	for name := range values {
		if _, accepted := allowed[name]; !accepted {
			return result, stateview.CodeRequestInvalid
		}
	}
	return result, ""
}

// The private operation decoder decodes numbers in an untyped map as float64.
func stateToolInteger(value any) (int, bool) {
	n, ok := value.(float64)
	if !ok || n != math.Trunc(n) || n < float64(math.MinInt) || n > float64(math.MaxInt) {
		return 0, false
	}
	return int(n), true
}

func stateToolSchema(
	operation string,
	bindings []workerBinding,
	router bool,
) (*jsonschema.Schema, error) {
	properties := map[string]*jsonschema.Schema{}
	required := []string{}
	propertyOrder := []string{}
	if router {
		workers := make([]any, len(bindings))
		for index, binding := range bindings {
			workers[index] = binding.logicalName
		}
		properties["worker_name"] = &jsonschema.Schema{Type: "string", Enum: workers}
		required = append(required, "worker_name")
		propertyOrder = append(propertyOrder, "worker_name")
	}
	switch operation {
	case listReadFilesToolName, listUnreadFilesToolName:
		cursorMaximum := 128
		minimum := float64(1)
		maximum := float64(100)
		properties["cursor"] = &jsonschema.Schema{
			Type: "string", MaxLength: &cursorMaximum, Default: json.RawMessage(`""`),
		}
		properties["limit"] = &jsonschema.Schema{
			Type: "integer", Minimum: &minimum, Maximum: &maximum, Default: json.RawMessage(`100`),
		}
		propertyOrder = append(propertyOrder, "cursor", "limit")
	case getWorkspaceCoverageToolName, getWorkerToolUsageToolName:
	default:
		return nil, fmt.Errorf("unknown Worker State operation %q", operation)
	}
	return &jsonschema.Schema{
		Type: "object", Properties: properties, Required: required,
		AdditionalProperties: &jsonschema.Schema{Not: &jsonschema.Schema{}},
		PropertyOrder:        propertyOrder,
	}, nil
}

func stateMetricArguments(
	operation string,
	binding workerBinding,
	args stateToolArgs,
) map[string]any {
	workerName := binding.logicalName
	if workerName == "" {
		workerName = "invalid"
	}
	result := map[string]any{"workerName": workerName}
	if operation == listReadFilesToolName || operation == listUnreadFilesToolName {
		result["cursorPresent"] = args.Cursor != ""
		result["limit"] = args.Limit
	}
	return result
}

func addStateResultMetrics(arguments map[string]any, value any) {
	switch typed := value.(type) {
	case stateview.WorkspaceCoverage:
		arguments["scopedFiles"] = typed.ScopedFiles
		arguments["readFiles"] = typed.ReadFiles
		arguments["scopeComplete"] = typed.ScopeComplete
		arguments["detailComplete"] = typed.DetailComplete
	case stateview.FilePage:
		arguments["resultCount"] = len(typed.Files)
		arguments["hasNextPage"] = typed.NextCursor != ""
		arguments["complete"] = typed.Complete
	case stateview.WorkerToolUsage:
		arguments["modelCalls"] = typed.ModelCalls
		arguments["toolCalls"] = typed.ToolCalls
		arguments["toolKinds"] = len(typed.Tools)
	}
}

func stateSuccessResult(operation string, value any) (map[string]any, int) {
	field := "result"
	switch operation {
	case getWorkspaceCoverageToolName:
		field = "coverage"
	case listReadFilesToolName, listUnreadFilesToolName:
		field = "page"
	case getWorkerToolUsageToolName:
		field = "usage"
	}
	encoded, _ := json.Marshal(value)
	var projected any
	_ = json.Unmarshal(encoded, &projected)
	result := map[string]any{"ok": true, field: projected}
	resultBytes, _ := json.Marshal(result)
	return result, len(resultBytes)
}

func stateFailureResult(failure planner.Failure) map[string]any {
	return map[string]any{
		"ok": false,
		"error": map[string]any{
			"code": failure.Code, "message": failure.Message, "retryable": failure.Retryable,
		},
	}
}

func stateToolFailure(err error) planner.Failure {
	code := stateview.CodeUnavailable
	retryable := true
	var typed *stateview.Error
	if errors.As(err, &typed) {
		switch typed.Code {
		case stateview.CodeUnavailable:
			code, retryable = typed.Code, typed.Retryable
		case stateview.CodeChanged:
			code, retryable = typed.Code, true
		case stateview.CodeWorkspaceUnavailable,
			stateview.CodeWorkspaceIncomplete,
			stateview.CodeCursorInvalid,
			stateview.CodeRequestInvalid:
			code, retryable = typed.Code, false
		}
	}
	return planner.Failure{
		Code: code, Message: "Worker State projection failed (" + code + ")", Retryable: retryable,
	}
}

func stateToolDescription(operation string) string {
	switch operation {
	case getWorkspaceCoverageToolName:
		return "Inspect bounded content-free workspace coverage for the newest completed Worker subtask. Counts are exact only when the returned completeness flags permit it."
	case listReadFilesToolName:
		return "List model-observed read paths for the newest completed Worker subtask in first-observation order, using only the returned opaque cursor for pagination."
	case listUnreadFilesToolName:
		return "List checkpoint paths not read by the newest completed Worker subtask in lexical order. This fails closed when workspace coverage is incomplete."
	case getWorkerToolUsageToolName:
		return "Inspect content-free model, token and per-tool counts for the newest completed Worker subtask; arguments, results and errors are never returned."
	default:
		return "Inspect a bounded Worker State projection."
	}
}
