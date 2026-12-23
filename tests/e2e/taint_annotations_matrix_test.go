package e2e

import "testing"

func TestTaintAnnotationHardeningMatrixIsComplete(t *testing.T) {
	matrix := checkCoverageMatrix[symbolCase](t, "taint_annotations_matrix.yml", coverageRules{
		literalExpected: true,
		policy:          []string{"mutation", "lifecycle", "retention"},
		acceptance:      []string{"A1", "A2", "A3", "A4"},
		categories: []string{
			"capacity", "concurrency", "lifecycle", "redaction", "resolution", "validation",
		},
		faults: []string{
			"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
			"F13", "F14", "F15", "F16", "F17", "F18", "F19", "F20", "F21",
		},
		gates: []string{"e2e", "hardening", "matrix", "runtime"},
	})
	matrix.missingAcceptance("A1")
	matrix.missingFault("F14")
	matrix.renamedOwner("renamed test owner")
}
