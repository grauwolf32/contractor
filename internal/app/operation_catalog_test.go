package app

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
	"github.com/grauwolf32/contractor/internal/performance"
	public "github.com/grauwolf32/contractor/internal/publicclient/generated"
	"go.yaml.in/yaml/v4"
)

func TestServerOperationCatalogParity(t *testing.T) {
	var schema struct {
		Components struct {
			Schemas map[string]struct {
				Enum        []string
				Description string
				Catalog     []any `yaml:"x-server-operations"`
			}
		}
	}
	if err := yaml.Unmarshal(contractstest.ReadFile(t, "api", "openapi", "contractor-public-v1.yaml"), &schema); err != nil {
		t.Fatal(err)
	}
	ref := schema.Components.Schemas["ServerOperationConfigRef"]
	data := contractstest.ReadFile(t, "ui", "src", "api", "generated", "server-operations.json")
	var studio []any
	if err := json.Unmarshal(data, &studio); err != nil || !reflect.DeepEqual(studio, ref.Catalog) {
		t.Fatalf("Studio catalog differs from public descriptors: %v", err)
	}
	var installed []string
	for _, m := range operationModules(nil, nil, nil, nil, nil) {
		installed = append(installed, m.Ref())
		if !public.ServerOperationConfigRef(m.Ref()).Valid() {
			t.Errorf("Go client rejects %s", m.Ref())
		}
	}
	var largest performance.OperationSnapshot
	for _, name := range installed {
		largest.Rows = append(largest.Rows, performance.OperationTotals{Ref: name, Succeeded: exactinteger.Max, Failed: exactinteger.Max, Errors: exactinteger.Max, Deadlines: exactinteger.Max, Cancelled: exactinteger.Max, ElapsedSeconds: exactinteger.Max})
	}
	if encoded, err := json.Marshal(largest); err != nil || len(encoded) > performance.MaxRecordBytes {
		t.Fatalf("operation snapshot budget exceeded: %d bytes, %v", len(encoded), err)
	}
	slices.Sort(installed)
	matches := func(refs []string) bool {
		sorted := slices.Clone(refs)
		slices.Sort(sorted)
		return len(sorted) > 0 && slices.Equal(sorted, installed) && len(slices.Compact(sorted)) == len(installed)
	}
	var refs []string
	for _, raw := range studio {
		row := raw.(map[string]any)
		name := row["ref"].(string)
		refs = append(refs, name)
		if !strings.Contains(ref.Description, "`"+name+"` "+row["purpose"].(string)) {
			t.Errorf("missing public guidance for %s", name)
		}
	}
	if !matches(refs) || !matches(ref.Enum) {
		t.Fatalf("installed %v, catalog %v, schema %v", installed, refs, ref.Enum)
	}
	for _, bad := range [][]string{refs[1:], append(slices.Clone(refs[1:]), refs[1]), append(slices.Clone(refs[1:]), "unknown@1")} {
		if matches(bad) {
			t.Fatal("accepted missing, duplicate or unregistered descriptor")
		}
	}
}
