package resolved

import (
	"fmt"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// SandboxEnvironment is a value so Stage clones and retries cannot share mutable pins.
type SandboxEnvironment struct {
	Ref   string `json:"ref"`
	AMD64 string `json:"amd64,omitempty"`
	ARM64 string `json:"arm64,omitempty"`
}

func (e *SandboxEnvironment) UnmarshalJSON(data []byte) error {
	type record SandboxEnvironment
	var v record
	if err := strictjson.DecodeNonNull(data, &v); err != nil {
		return err
	}
	if err := SandboxEnvironment(v).Validate(); err != nil {
		return err
	}
	*e = SandboxEnvironment(v)
	return nil
}

func (e SandboxEnvironment) Validate() error {
	if _, err := ParseSelector(e.Ref); err != nil || len(e.Ref) > 256 || (e.AMD64 == "" && e.ARM64 == "") ||
		(e.AMD64 != "" && !contentdigest.Valid(e.AMD64)) || (e.ARM64 != "" && !contentdigest.Valid(e.ARM64)) || e.AMD64 == e.ARM64 {
		return fmt.Errorf("invalid sandbox environment selector or platform manifest digest")
	}
	return nil
}

func (e SandboxEnvironment) Matches(pin string) bool {
	return (e.AMD64 != "" && pin == "amd64@"+e.AMD64) || (e.ARM64 != "" && pin == "arm64@"+e.ARM64)
}

func (stage ResolvedStage) validateEnvironment() error {
	env := stage.SandboxEnvironment
	if env == (SandboxEnvironment{}) {
		return nil
	}
	if stage.Operation == nil {
		for _, worker := range stage.Agents {
			if worker.Template.SandboxProfile.IsPodman() {
				return env.Validate()
			}
		}
	}
	return fmt.Errorf("sandboxEnvironment requires a Podman Worker")
}
