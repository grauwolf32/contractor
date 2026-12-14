// Package gatewayrecovery coordinates model availability across execution lanes.
package gatewayrecovery

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"time"
)

// Policy paces recovery probes. It does not bound a model request: each
// participant keeps its own configured request timeout.
type Policy struct {
	InitialDelay time.Duration
	MaxDelay     time.Duration
	// AutomaticWindow bounds the initial exponential backoff phase.
	AutomaticWindow time.Duration
}

// A failed probe in the periodic phase schedules one new opportunity per route.
const periodicDelay = time.Minute

// Defaults allow a short local model reload, while keeping probes infrequent.
// ServerConfig.llmRecovery configures the initial backoff phase.
func DefaultPolicy() Policy {
	return Policy{
		InitialDelay:    time.Second,
		MaxDelay:        30 * time.Second,
		AutomaticWindow: 5 * time.Minute,
	}
}
func (p Policy) Validate() error {
	if p.InitialDelay < time.Second || p.MaxDelay < p.InitialDelay || p.AutomaticWindow < p.MaxDelay {
		return errors.New("LLM recovery requires 1s <= initialDelay <= maxDelay <= automaticWindow")
	}
	return nil
}

type Route struct {
	OwnerID         string
	GatewayDigest   string
	Model           string
	CredentialID    string
	TransportDigest string
}

func (r Route) Key() string {
	encoded, _ := json.Marshal(r)
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}

type Decision struct {
	Allowed           bool    `json:"allowed"`
	Code              string  `json:"code,omitempty"`
	RetryAfterSeconds float64 `json:"retryAfterSeconds"`
}

var ErrUnavailable = errors.New("gateway recovery authority is unavailable")
var ErrInvalid = errors.New("invalid gateway recovery request")

func ValidFailure(code string) bool {
	switch code {
	case "model_unavailable", "gateway_unavailable", "gateway_timeout", "gateway_rate_limited":
		return true
	default:
		return false
	}
}
