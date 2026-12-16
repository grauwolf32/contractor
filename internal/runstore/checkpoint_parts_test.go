package runstore_test

import (
	"bytes"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func partsCipher(t *testing.T) runstore.InputCipher {
	t.Helper()
	cipher, err := credentials.NewTokenCipher(bytes.Repeat([]byte{7}, 32))
	if err != nil {
		t.Fatal(err)
	}
	return cipher
}

func TestCheckpointParts(t *testing.T) {
	runstore.CheckpointPartsScenario(t, partsCipher(t), nil)
}

func TestSharedWorkerCheckpointParts(t *testing.T) {
	data := contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "worker-checkpoint-parts.json")
	if len(data) == 0 {
		t.Fatal("missing part cases")
	}
	runstore.CheckpointPartsScenario(t, partsCipher(t), data)
}
