package e2e

import "testing"

func TestRunMetadataLabelsHardeningMatrixIsComplete(t *testing.T) {
	matrix := checkCoverageMatrix[namedCase](t, "run_metadata_labels_matrix.yml", coverageRules{
		policy:     []string{"execution_inertness", "isolation", "retained_surfaces"},
		acceptance: []string{"A1", "A2", "A3", "A4"},
		categories: []string{
			"idempotency", "lifecycle", "matrix", "persistence", "placement", "private_wire",
			"process", "query", "runtime_isolation", "telemetry", "ui", "validation",
		},
		faults: []string{
			"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
			"F13", "F14", "F15", "F16", "F17", "F18", "F19", "F20",
		},
		gates: []string{"hardening", "matrix", "process", "release", "ui"},
	})
	matrix.missingAcceptance("A1")
	matrix.missingCategory("missing category", "query")
	matrix.missingFault("F20")
	matrix.duplicateOwner()
	matrix.renamedOwner("renamed owner")
	matrix.missingGate("missing gate", "process")
}
