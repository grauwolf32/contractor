package control

import (
	"strings"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// SandboxImage describes only a local platform manifest. Registry locations stay on the Runtime.
type SandboxImage struct {
	Pin   string `json:"pin" strictjson:"required"`
	State string `json:"state" strictjson:"required"`
}

func validSandboxPins(pins []string) bool {
	if len(pins) == 0 || len(pins) > 8 {
		return false
	}
	for i, pin := range pins {
		arch, digest, ok := strings.Cut(pin, "@")
		if !ok || (arch != "amd64" && arch != "arm64") || !contentdigest.Valid(digest) || i > 0 && (pin <= pins[i-1] || !strings.HasPrefix(pins[0], arch+"@")) {
			return false
		}
	}
	return true
}
