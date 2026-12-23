package e2e

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"go.yaml.in/yaml/v4"
)

func TestPerformanceMetricsMatrixIsComplete(t *testing.T) {
	matrix := checkCoverageMatrix[groupedCase](t, "performance_matrix.yml", coverageRules{
		policy:     []string{"switches", "sampling", "authority", "evidence"},
		acceptance: []string{"A1", "A2", "A3", "A4"},
		categories: []string{
			"startup_switches", "cadence_history", "http_accounting", "postgres_diagnostics",
			"allocation_resources", "authenticated_operations", "profiling",
			"overhead_evidence",
		},
		faults: []string{
			"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
			"F13", "F14", "F15", "F16", "F17", "F18", "F19", "F20", "F21", "F22", "F23", "F24",
			"F25", "F26", "F27", "F28", "F29", "F30", "F31", "F32", "F33", "F34", "F35",
		},
		gates: []string{"benchmark", "browser", "go", "matrix", "postgres", "release", "runtime"},
	})
	matrix.missingPolicy("authority")
	matrix.missingAcceptance("A3")
	matrix.missingCategory("missing group", "profiling")
	matrix.missingFault("F34")
	matrix.renamedOwner("renamed owner")
	matrix.missingGate("missing benchmark gate", "benchmark")
}

type performanceReleaseEvidence struct {
	SchemaVersion string `yaml:"schema_version"`
	Environment   struct {
		RecordedAt string `yaml:"recorded_at"`
		Go         string `yaml:"go"`
		OS         string `yaml:"os"`
		Arch       string `yaml:"arch"`
		CPU        string `yaml:"cpu"`
		LogicalCPU int    `yaml:"logical_cpu"`
		Memory     string `yaml:"memory"`
	} `yaml:"environment"`
	Harness struct {
		Command     string `yaml:"command"`
		Revision    string `yaml:"revision"`
		Repetitions int    `yaml:"repetitions"`
	} `yaml:"harness"`
	Scenarios []struct {
		Name     string `yaml:"name"`
		Workload string `yaml:"workload"`
		Samples  []struct {
			Operations          int     `yaml:"operations"`
			WallSeconds         float64 `yaml:"wall_seconds"`
			CPUSeconds          float64 `yaml:"cpu_seconds"`
			RSSBytes            uint64  `yaml:"rss_bytes"`
			AllocationsPerOp    float64 `yaml:"allocations_per_op"`
			ThroughputPerSecond float64 `yaml:"throughput_per_second"`
			P95Nanoseconds      float64 `yaml:"p95_nanoseconds"`
			RetainedFrames      int     `yaml:"retained_frames"`
			RetainedBytes       int     `yaml:"retained_bytes"`
			PendingMinutes      int     `yaml:"pending_minutes"`
			DatabaseReads       uint64  `yaml:"database_reads"`
			DatabaseSizeReads   uint64  `yaml:"database_size_reads"`
			HistoryWrites       uint64  `yaml:"history_writes"`
			ProfileBytes        uint64  `yaml:"profile_response_bytes"`
		} `yaml:"samples"`
		Summary struct {
			ThroughputMean  float64 `yaml:"throughput_mean"`
			ThroughputCV    float64 `yaml:"throughput_cv"`
			P95Mean         float64 `yaml:"p95_mean_nanoseconds"`
			P95CV           float64 `yaml:"p95_cv"`
			CPUMean         float64 `yaml:"cpu_mean_seconds"`
			RSSMean         float64 `yaml:"rss_mean_bytes"`
			AllocationsMean float64 `yaml:"allocations_mean_per_op"`
		} `yaml:"summary"`
	} `yaml:"scenarios"`
	Interpretation []string `yaml:"interpretation"`
}

func TestPerformanceReleaseEvidenceIsComplete(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "2026-09-06-performance-v32-release.yml"))
	if err != nil {
		t.Fatal(err)
	}
	var evidence performanceReleaseEvidence
	decoder := yaml.NewDecoder(strings.NewReader(string(data)))
	decoder.KnownFields(true)
	if err := decoder.Decode(&evidence); err != nil {
		t.Fatal(err)
	}
	if evidence.SchemaVersion != "1.0" || evidence.Environment.RecordedAt == "" ||
		evidence.Environment.Go == "" || evidence.Environment.OS == "" || evidence.Environment.Arch == "" ||
		evidence.Environment.CPU == "" || evidence.Environment.LogicalCPU < 1 || evidence.Environment.Memory == "" ||
		!strings.HasPrefix(evidence.Harness.Command, "make benchmark-performance") ||
		evidence.Harness.Revision == "" || evidence.Harness.Repetitions < 5 || len(evidence.Interpretation) < 2 {
		t.Fatalf("incomplete release evidence metadata: %+v", evidence)
	}
	required := map[string]bool{
		"http_disabled": false, "http_enabled": false,
		"collection_disabled": false, "collection_enabled": false,
		"pprof_off": false, "pprof_idle": false, "pprof_active": false,
	}
	for _, scenario := range evidence.Scenarios {
		if _, exists := required[scenario.Name]; !exists || required[scenario.Name] ||
			strings.TrimSpace(scenario.Workload) == "" || len(scenario.Samples) != evidence.Harness.Repetitions ||
			scenario.Summary.ThroughputMean <= 0 || scenario.Summary.ThroughputCV < 0 ||
			scenario.Summary.P95Mean < 0 || scenario.Summary.P95CV < 0 ||
			scenario.Summary.CPUMean < 0 || scenario.Summary.RSSMean <= 0 || scenario.Summary.AllocationsMean < 0 {
			t.Fatalf("invalid release evidence scenario: %+v", scenario)
		}
		required[scenario.Name] = true
		for _, sample := range scenario.Samples {
			if sample.Operations < 1 || sample.WallSeconds <= 0 || sample.CPUSeconds < 0 || sample.RSSBytes == 0 ||
				sample.AllocationsPerOp < 0 || sample.ThroughputPerSecond <= 0 || sample.P95Nanoseconds < 0 {
				t.Fatalf("invalid release evidence sample for %s: %+v", scenario.Name, sample)
			}
		}
	}
	for name, found := range required {
		if !found {
			t.Fatalf("required release evidence scenario %q is absent", name)
		}
	}
	for _, scenario := range evidence.Scenarios {
		switch scenario.Name {
		case "collection_disabled":
			for _, sample := range scenario.Samples {
				if sample.RetainedFrames != 0 || sample.RetainedBytes != 0 || sample.PendingMinutes != 0 ||
					sample.DatabaseReads != 0 || sample.DatabaseSizeReads != 0 || sample.HistoryWrites != 0 {
					t.Fatalf("disabled collection performed retained or diagnostic work: %+v", sample)
				}
			}
		case "collection_enabled":
			for _, sample := range scenario.Samples {
				if sample.RetainedFrames != 240 || sample.RetainedBytes <= 0 || sample.RetainedBytes > 8*1024*1024 ||
					sample.PendingMinutes > 10 || sample.DatabaseReads != 60 ||
					sample.DatabaseSizeReads != 12 || sample.HistoryWrites != 60 {
					t.Fatalf("enabled collection exceeded fixed state or logical IO: %+v", sample)
				}
			}
		case "pprof_active":
			for _, sample := range scenario.Samples {
				if sample.ProfileBytes == 0 {
					t.Fatalf("active profiling sample has no readable response: %+v", sample)
				}
			}
		}
	}
}
