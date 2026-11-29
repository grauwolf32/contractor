package resolved

import (
	"fmt"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// MaxStageTimeoutSeconds is the Workflow-selected per-attempt bound (LIM-WFL-13).
const MaxStageTimeoutSeconds = 3600

// StageTimeoutSeconds is an optional Workflow execution allowance. Zero means
// omission and uses the Server's default; an explicit zero or null is invalid.
type StageTimeoutSeconds int

func (seconds StageTimeoutSeconds) Validate() error {
	if seconds < 0 || seconds > MaxStageTimeoutSeconds {
		return fmt.Errorf("stageTimeoutSeconds must be an integer from 1 to %d when present", MaxStageTimeoutSeconds)
	}
	return nil
}

// Duration resolves an omitted selection against the caller's process default.
func (seconds StageTimeoutSeconds) Duration(fallback time.Duration) time.Duration {
	if seconds == 0 {
		return fallback
	}
	return time.Duration(seconds) * time.Second
}

func (seconds *StageTimeoutSeconds) UnmarshalJSON(data []byte) error {
	var value *int
	if err := strictjson.DecodeNonNull(data, &value); err != nil {
		return fmt.Errorf("stageTimeoutSeconds: %w", err)
	}
	if value == nil || *value <= 0 || *value > MaxStageTimeoutSeconds {
		return fmt.Errorf("stageTimeoutSeconds must be an integer from 1 to %d", MaxStageTimeoutSeconds)
	}
	*seconds = StageTimeoutSeconds(*value)
	return nil
}
