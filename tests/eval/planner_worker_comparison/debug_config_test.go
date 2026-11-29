package plannerworkercomparison_test

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/runtimeconfig"
)

func TestStressDebugProfileResolvesThroughRuntimeConfigOwner(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	raw, err := os.ReadFile(filepath.Join(filepath.Dir(source), "debug-runtime-config.json"))
	if err != nil {
		t.Fatal(err)
	}
	prepared, err := runtimeconfig.PreparePublication(raw)
	if err != nil {
		t.Fatal(err)
	}
	version, err := prepared.Resolve(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	worker, planner := version.Spec.Worker.Telemetry.Value, version.Spec.Planner.Telemetry.Value
	if worker.Endpoint != "http://127.0.0.1:16006/v1/traces" || planner.Endpoint != worker.Endpoint {
		t.Fatal("Both exporters must use the existing host's direct return route")
	}
	if worker.FlushTimeoutSeconds != 10 || planner.FlushTimeoutSeconds != 10 || planner.Export != nil || worker.Export == nil {
		t.Fatal("Use the existing flush range and Worker-only export settings")
	}
	if worker.Export.BatchSizeBytes != 1<<20 || worker.Export.MaxPendingBytes != 64<<20 {
		t.Fatal("Worker export must use bounded small batches without dropping its existing queue capacity")
	}
}
