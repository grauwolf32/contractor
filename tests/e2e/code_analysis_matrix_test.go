package e2e

import "testing"

func TestCodeAnalysisHardeningMatrixIsComplete(t *testing.T) {
	matrix := checkCoverageMatrix[symbolCase](t, "code_analysis_matrix.yml", coverageRules{
		literalExpected: true,
		policy:          []string{"snapshot", "child", "retention"},
		acceptance:      []string{"A1", "A2", "A3", "A4", "A5"},
		categories: []string{
			"cancellation", "capacity", "concurrency", "lifecycle", "protocol", "redaction",
		},
		faults: []string{
			"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
			"F13", "F14", "F15", "F16", "F17", "F18", "F19",
		},
		gates: []string{"e2e", "hardening", "matrix", "runtime"},
	})
	matrix.missingAcceptance("A1")
	matrix.missingFault("F19")
	matrix.renamedOwner("renamed test owner")
}
