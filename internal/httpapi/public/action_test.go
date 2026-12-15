package public

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestPublicActionGateShowsIdentityAndKeepsBindingsPrivate(t *testing.T) {
	g := &resolved.ActionGate{Menu: &contracts.ActionMenu{}, VisibleParameters: []string{"private"}, Choices: map[string]resolved.ActionTarget{
		"summarize": {Agent: "editor@1", Parameters: map[string]resolved.ActionBinding{"task": {Source: "literal", Value: "private"}}},
	}}
	b, err := json.Marshal(publicActionGate(g))
	if err != nil {
		t.Fatal(err)
	}
	s := string(b)
	if strings.Contains(s, "private") || strings.Contains(s, "workflow") || strings.Contains(s, "menu") || !strings.Contains(s, `"agent":"editor@1"`) || len(g.Choices["summarize"].Parameters) != 1 {
		t.Fatal("wrong public action projection")
	}
}
