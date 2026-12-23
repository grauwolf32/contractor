package e2e

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// Keep the three YAML shapes distinct. Strict decoding must reject a group in a
// category matrix and a named reference where a Go/Python symbol is expected.
type coverageMatrix[Row any] struct {
	SchemaVersion string            `yaml:"schema_version"`
	Policy        map[string]string `yaml:"policy"`
	Cases         []Row             `yaml:"cases"`
	Gates         []matrixGate      `yaml:"gates"`
}

type coverageFields struct {
	ID         string   `yaml:"id"`
	Acceptance []string `yaml:"acceptance"`
	Faults     []string `yaml:"faults"`
	Expected   string   `yaml:"expected"`
}

type symbolCase struct {
	Fields   coverageFields `yaml:",inline"`
	Category string         `yaml:"category"`
	Test     struct {
		Source string `yaml:"source"`
		Symbol string `yaml:"symbol"`
	} `yaml:"test"`
}

type namedTest struct {
	Source string `yaml:"source"`
	Kind   string `yaml:"kind"`
	Name   string `yaml:"name"`
}

type namedCase struct {
	Fields   coverageFields `yaml:",inline"`
	Category string         `yaml:"category"`
	Test     namedTest      `yaml:"test"`
}

type groupedCase struct {
	Fields coverageFields `yaml:",inline"`
	Group  string         `yaml:"group"`
	Test   namedTest      `yaml:"test"`
}

type coverageCase struct {
	coverageFields
	category string
	owner    namedTest
	symbol   bool
}

func (c symbolCase) row() coverageCase {
	return coverageCase{c.Fields, c.Category, namedTest{Source: c.Test.Source, Name: c.Test.Symbol}, true}
}

func (c namedCase) row() coverageCase   { return coverageCase{c.Fields, c.Category, c.Test, false} }
func (c groupedCase) row() coverageCase { return coverageCase{c.Fields, c.Group, c.Test, false} }

func (c coverageCase) validateOwner() error {
	root := filepath.Join("..", "..")
	if c.symbol {
		return validateMatrixSymbolOwner(root, c.owner.Source, c.owner.Name)
	}
	return validateMatrixNamedOwner(root, c.owner.Source, c.owner.Kind, c.owner.Name)
}

type coverageRules struct {
	policy, acceptance, categories, faults, gates []string
	// Code analysis and taint annotations check nonempty text literally.
	literalExpected bool
}

type checkedMatrix struct {
	t      *testing.T
	file   string
	rules  coverageRules
	policy map[string]string
	cases  []coverageCase
	gates  []matrixGate
}

func checkCoverageMatrix[Row interface{ row() coverageCase }](t *testing.T, file string, rules coverageRules) checkedMatrix {
	t.Helper()
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	source := mustDecodeStrictMatrix[coverageMatrix[Row]](t, data, file)
	if source.SchemaVersion != "1.0" {
		t.Fatalf("%s: unexpected schema version %q", file, source.SchemaVersion)
	}
	cases := make([]coverageCase, len(source.Cases))
	for i, item := range source.Cases {
		cases[i] = item.row()
	}
	m := checkedMatrix{t: t, file: file, rules: rules, policy: source.Policy, cases: cases, gates: source.Gates}
	if err := m.validate(); err != nil {
		t.Fatal(err)
	}
	return m
}

// Use the same validator for the file and every negative probe. Check
// structure first so structural probes never reopen owner files.
func (m checkedMatrix) validate() error {
	if err := m.rules.validatePolicy(m.policy); err != nil {
		return err
	}
	if err := m.rules.validateCases(m.cases); err != nil {
		return err
	}
	if err := validateMatrixGates(m.file, m.gates, m.rules.gates, true); err != nil {
		return err
	}
	for _, item := range m.cases {
		if err := item.validateOwner(); err != nil {
			return fmt.Errorf("case %q: %w", item.ID, err)
		}
	}
	return nil
}

// Each probe receives a value copy and clones only the fields it edits.
func (m checkedMatrix) renamedOwner(name string) {
	m.t.Run(name, func(t *testing.T) {
		m.cases = slices.Clone(m.cases)
		m.cases[0].owner.Name += "Renamed"
		requireCoverageError(t, m.validate(), "does not define")
	})
}

func (m checkedMatrix) missingAcceptance(id string) {
	m.t.Run("missing acceptance", func(t *testing.T) {
		m.cases = slices.Clone(m.cases)
		// Isolate missing coverage from the per-case nonempty check.
		other := slices.IndexFunc(m.rules.acceptance, func(s string) bool { return s != id })
		if other < 0 {
			t.Fatal("missing acceptance probe requires a second criterion")
		}
		for i, c := range m.cases {
			m.cases[i].Acceptance = slices.DeleteFunc(slices.Clone(c.Acceptance), func(s string) bool { return s == id })
			if len(m.cases[i].Acceptance) == 0 {
				m.cases[i].Acceptance = []string{m.rules.acceptance[other]}
			}
		}
		requireCoverageError(t, m.validate(), fmt.Sprintf("acceptance %q is absent", id))
	})
}

func (m checkedMatrix) missingFault(id string) {
	m.t.Run("missing fault", func(t *testing.T) {
		m.cases = slices.Clone(m.cases)
		for i, c := range m.cases {
			m.cases[i].Faults = slices.DeleteFunc(slices.Clone(c.Faults), func(s string) bool { return s == id })
		}
		requireCoverageError(t, m.validate(), fmt.Sprintf("fault %q is absent", id))
	})
}

func (m checkedMatrix) duplicateOwner() {
	m.t.Run("duplicate owner", func(t *testing.T) {
		m.cases = slices.Clone(m.cases)
		m.cases[1].owner = m.cases[0].owner
		requireCoverageError(t, m.validate(), "duplicate test owner")
	})
}

func (m checkedMatrix) missingCategory(name, category string) {
	m.t.Run(name, func(t *testing.T) {
		m.cases = slices.DeleteFunc(slices.Clone(m.cases), func(c coverageCase) bool { return c.category == category })
		requireCoverageError(t, m.validate(), fmt.Sprintf("category %q is absent", category))
	})
}

func (m checkedMatrix) missingGate(name, id string) {
	m.t.Run(name, func(t *testing.T) {
		m.gates = slices.DeleteFunc(slices.Clone(m.gates), func(g matrixGate) bool { return g.ID == id })
		requireCoverageError(t, m.validate(), fmt.Sprintf("gate %q is absent", id))
	})
}

func (m checkedMatrix) missingPolicy(key string) {
	m.t.Run("missing policy", func(t *testing.T) {
		m.policy = maps.Clone(m.policy)
		m.policy[key] = ""
		requireCoverageError(t, m.validate(), "policy "+key)
	})
}

func requireCoverageError(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("matrix error = %v, want %q", err, want)
	}
}

func (r coverageRules) validatePolicy(policy map[string]string) error {
	for _, key := range r.policy {
		if strings.TrimSpace(policy[key]) == "" {
			return fmt.Errorf("missing policy %s", key)
		}
	}
	if len(policy) != len(r.policy) {
		return fmt.Errorf("unexpected policy keys, allowed %v", r.policy)
	}
	return nil
}

func (r coverageRules) validateCases(cases []coverageCase) error {
	seenCases := map[string]bool{}
	seenAcceptance := map[string]bool{}
	seenCategories := map[string]bool{}
	seenFaults := map[string]bool{}
	seenOwners := map[namedTest]string{}
	for _, item := range cases {
		expected := item.Expected
		if !r.literalExpected {
			expected = strings.TrimSpace(expected)
		}
		if item.ID == "" || seenCases[item.ID] || expected == "" || len(item.Acceptance) == 0 {
			return fmt.Errorf("invalid or duplicate case %q", item.ID)
		}
		seenCases[item.ID] = true
		if !slices.Contains(r.categories, item.category) {
			return fmt.Errorf("case %q has unknown category %q", item.ID, item.category)
		}
		seenCategories[item.category] = true
		for _, id := range item.Acceptance {
			if !slices.Contains(r.acceptance, id) {
				return fmt.Errorf("case %q has unknown acceptance %q", item.ID, id)
			}
			seenAcceptance[id] = true
		}
		for _, id := range item.Faults {
			if !slices.Contains(r.faults, id) || seenFaults[id] {
				return fmt.Errorf("case %q has unknown or duplicate fault %q", item.ID, id)
			}
			seenFaults[id] = true
		}
		if previous, exists := seenOwners[item.owner]; exists {
			return fmt.Errorf("duplicate test owner %+v in cases %q and %q", item.owner, previous, item.ID)
		}
		seenOwners[item.owner] = item.ID
	}
	for _, id := range r.acceptance {
		if !seenAcceptance[id] {
			return fmt.Errorf("required acceptance %q is absent", id)
		}
	}
	for _, category := range r.categories {
		if !seenCategories[category] {
			return fmt.Errorf("required category %q is absent", category)
		}
	}
	for _, id := range r.faults {
		if !seenFaults[id] {
			return fmt.Errorf("required fault %q is absent", id)
		}
	}
	return nil
}
