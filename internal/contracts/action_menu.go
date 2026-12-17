package contracts

import (
	"fmt"
	"regexp"
	"slices"
	"strings"
	"unicode/utf8"
)

const MaxActions = 8
const MaxActionBytes = 8192
const MaxMenuBytes = 32 << 10

// ActionMenu is the complete, non-authoritative projection for one deciding
// Worker. Target selectors, input pins and fixed arguments stay on Server.
type ActionMenu struct {
	Actions   map[string]ActionSpec `json:"actions" strictjson:"required"`
	AllowStop bool                  `json:"allowStop" strictjson:"required"`
}

type ActionSpec struct {
	MaxArgumentBytes int                        `json:"maxArgumentBytes" strictjson:"required"`
	Description      string                     `json:"description" strictjson:"required"`
	Fields           map[string]ActionParameter `json:"fields" strictjson:"required"`
}

type ActionParameter struct {
	Required    bool     `json:"required" strictjson:"required"`
	Description string   `json:"description" strictjson:"required"`
	MinLength   int      `json:"minLength,omitempty"`
	MaxLength   int      `json:"maxLength,omitempty"`
	Enum        []string `json:"enum,omitempty"`
}

func (p ActionParameter) Accepts(v string) bool {
	n := utf8.RuneCountInString(v)
	return utf8.ValidString(v) && !strings.ContainsRune(v, 0) && n >= p.MinLength && (p.MaxLength == 0 || n <= p.MaxLength) && (p.Enum == nil || slices.Contains(p.Enum, v))
}

func (p ActionParameter) Validate(open bool) error {
	if p.MinLength < 0 || p.MinLength > MaxActionBytes || p.MaxLength < 0 || p.MaxLength > MaxActionBytes || (p.MaxLength != 0 && p.MinLength > p.MaxLength) ||
		utf8.RuneCountInString(p.Description) > 512 || (p.Enum != nil && (len(p.Enum) == 0 || len(p.Enum) > 32)) ||
		(open && (strings.TrimSpace(p.Description) == "" || (p.MaxLength == 0 && p.Enum == nil))) {
		return fmt.Errorf("invalid string parameter constraints")
	}
	for i, v := range p.Enum {
		if !p.Accepts(v) || slices.Contains(p.Enum[:i], v) || utf8.RuneCountInString(v) > 256 {
			return fmt.Errorf("invalid or duplicate parameter enum value")
		}
	}
	return nil
}

func (m *ActionMenu) Clone() *ActionMenu {
	if m == nil {
		return nil
	}
	out := &ActionMenu{AllowStop: m.AllowStop, Actions: make(map[string]ActionSpec, len(m.Actions))}
	for alias, a := range m.Actions {
		fields := make(map[string]ActionParameter, len(a.Fields))
		for name, p := range a.Fields {
			p.Enum = slices.Clone(p.Enum)
			fields[name] = p
		}
		a.Fields = fields
		out.Actions[alias] = a
	}
	return out
}

var actionAlias = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_-]{0,58}$`)
var actionField = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$`)

func (m *ActionMenu) Validate(t ResolvedAgentTemplate) error {
	selected := false
	for _, s := range t.Toolsets {
		if s.Ref == (ToolsetRef{ToolsetID: "action-selection", Version: "1"}) {
			if selected || !slices.Equal(s.Tools, []string{"select_action"}) || t.Runtime != (WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}) || len(t.Skills) != 0 || t.Summarizer != nil {
				return fmt.Errorf("invalid action selector template")
			}
			selected = true
		}
	}
	if selected != (m != nil) {
		return fmt.Errorf("action selector and menu must be paired")
	}
	if m == nil {
		return nil
	}
	for _, s := range t.Toolsets {
		if s.Ref.ToolsetID == "action-selection" && s.Ref.Version == "1" {
			continue
		}
		if s.Ref.Version != "1" || len(s.Tools) == 0 {
			return fmt.Errorf("invalid action reader")
		}
		for _, name := range s.Tools {
			switch s.Ref.ToolsetID {
			case "run-artifacts":
				if name == "list_artifacts" || name == "read_artifact" {
					continue
				}
			case "memory-tools":
				if name == "list_memories" || name == "list_memory_tags" || name == "read_memory" || name == "search_memory" {
					continue
				}
			}
			return fmt.Errorf("invalid action reader")
		}
	}
	if len(m.Actions) < 1 || len(m.Actions) > MaxActions {
		return fmt.Errorf("invalid action count")
	}
	for alias, a := range m.Actions {
		if a.MaxArgumentBytes < 0 || a.MaxArgumentBytes > MaxActionBytes || !actionAlias.MatchString(alias) || alias == "stop" || len(a.Fields) > MaxActions || a.Fields == nil || strings.TrimSpace(a.Description) == "" || utf8.RuneCountInString(a.Description) > 2000 {
			return fmt.Errorf("invalid action declaration %q", alias)
		}
		for name, p := range a.Fields {
			if !actionField.MatchString(name) || p.Validate(true) != nil {
				return fmt.Errorf("invalid decision field %q", name)
			}
		}
	}
	if data, err := EncodeCompactJSON(m); err != nil || len(data) > MaxMenuBytes {
		return fmt.Errorf("action menu exceeds 32 KiB")
	}
	return nil
}
