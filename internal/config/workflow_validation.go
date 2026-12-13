package config

import (
	"errors"
	"strings"
)

// WorkflowDraftIssue contains only an authored location and safe, fixed guidance.
// Never project YAML decoder text or installed resource contents.
type WorkflowDraftIssue struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Path    string `json:"path,omitempty"`
}

type workflowFieldError struct {
	error
	path, hint string
}

func (e *workflowFieldError) Unwrap() error { return e.error }

// Keep the innermost known location. Older callers still see the full resolver
// error with the same wrapping and precedence as before.
func workflowField(err error, path, hint string) error {
	var inner *workflowFieldError
	if errors.As(err, &inner) {
		return &workflowFieldError{err, path + inner.path, inner.hint}
	}
	return &workflowFieldError{err, path, hint}
}

func selectionError(err error, origin, field string) error {
	return workflowField(err, "spec"+strings.TrimPrefix(origin, "workflow")+"."+field,
		"Select a compatible installed version for this field.")
}

// ValidateWorkflowDraft captures the snapshot once, without the publication lock.
func (m *Manager) ValidateWorkflowDraft(source string) (*WorkflowDraftIssue, error) {
	return m.Snapshot().ValidateWorkflowDraft(source)
}

func (s *Snapshot) ValidateWorkflowDraft(source string) (*WorkflowDraftIssue, error) {
	_, err := s.prepareWorkflowDocument(source)
	if err == nil {
		return nil, nil
	}
	var field *workflowFieldError
	if !errors.As(err, &field) {
		return nil, err
	}
	return &WorkflowDraftIssue{Code: "invalid_workflow", Path: field.path, Message: field.hint}, nil
}

func executionConfigError(err error) error {
	var field *workflowFieldError
	if errors.As(err, &field) {
		return err
	}
	return workflowField(err, "spec.executionConfig", "Check the model policies, Gateways and overrides for the selected Planners and Workers.")
}
