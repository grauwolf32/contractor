// Package capacitysmoke defines the report contract for the inert, local
// capacity smoke test. It is not a production metrics or workload API.
package capacitysmoke

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"
)

const (
	MaxRuns        = 200
	MaxReportBytes = 1 << 20
)

// Report carries only fixture identifiers, limits, counters, state and times.
// Never populate it with inputs, credentials, database URLs, or process logs.
type Report struct {
	Scenario          string  `json:"scenario"`
	Revision          string  `json:"revision"`
	FixtureDigest     string  `json:"fixtureDigest"`
	Machine           string  `json:"machine"`
	Backend           string  `json:"backend"`
	Seed              int64   `json:"seed"`
	DatabaseAvailable bool    `json:"databaseAvailable"`
	Limits            Limits  `json:"limits"`
	Runs              []Run   `json:"runs"`
	Peaks             Peaks   `json:"peaks"`
	Cleanup           Cleanup `json:"cleanup"`
}

type Limits struct {
	PoolSize      int      `json:"poolSize"`
	Lanes         int      `json:"lanes"`
	Slots         int      `json:"slots"`
	SlotsPerStage int      `json:"slotsPerStage"`
	ExpectedRuns  int      `json:"expectedRuns"`
	Labels        []string `json:"labels"`
	ProfileIDs    []string `json:"profileIds"`
	// Without explicit per-profile limits, each named profile shares the
	// same ceiling as the pool lane count.
	ProfileLimits map[string]int `json:"profileLimits,omitempty"`
}

type Run struct {
	Key     string `json:"key"`
	ID      string `json:"id"`
	Outcome string `json:"outcome"`
	// Nil represents an unobserved signal, not the preceding timestamp.
	Submitted *time.Time `json:"submitted"`
	Accepted  *time.Time `json:"accepted"`
	Eligible  *time.Time `json:"eligible"`
	Claimed   *time.Time `json:"claimed"`
	Reserved  *time.Time `json:"reserved"`
	Active    *time.Time `json:"active"`
	Terminal  *time.Time `json:"terminal"`
	Released  *time.Time `json:"released"`
}

type Peaks struct {
	Lanes         int            `json:"lanes"`
	Slots         int            `json:"slots"`
	ProfilePlaces map[string]int `json:"profilePlaces"`
}

type Cleanup struct {
	// Observed is true only after all three final counts have been read.
	Observed     bool `json:"observed"`
	Queued       int  `json:"queued"`
	Reservations int  `json:"reservations"`
	Allocations  int  `json:"allocations"`
}

// Validate checks reconciliation and bounded capacity without treating time
// measurements as a speed requirement or imputing absent progress signals.
func Validate(report Report) error {
	if !report.DatabaseAvailable {
		return errors.New("fixture database unavailable")
	}
	if len(report.Runs) == 0 {
		return errors.New("empty run sample")
	}
	if !isID(report.Scenario) || !isID(report.Machine) || !isID(report.Backend) ||
		!isHex(report.Revision, 40) || !isHex(strings.TrimPrefix(report.FixtureDigest, "sha256:"), 64) {
		return errors.New("missing or malformed report provenance")
	}
	limits := report.Limits
	if limits.ExpectedRuns < 1 || limits.ExpectedRuns > MaxRuns || len(report.Runs) != limits.ExpectedRuns {
		return fmt.Errorf("run sample does not reconcile: got %d, expected %d", len(report.Runs), limits.ExpectedRuns)
	}
	if limits.PoolSize <= 0 || limits.Lanes <= 0 || limits.Slots < 0 ||
		limits.SlotsPerStage < 0 || limits.SlotsPerStage > limits.Slots {
		return errors.New("invalid capacity limits")
	}
	if report.Peaks.Lanes < 0 || report.Peaks.Lanes > limits.Lanes ||
		report.Peaks.Slots < limits.SlotsPerStage || report.Peaks.Slots > limits.Slots ||
		(limits.SlotsPerStage == 0 && report.Peaks.Slots != 0) {
		return errors.New("observed lane or slot peak is inconsistent with limits")
	}
	// Check the maximum slots justified by the observed lanes without
	// multiplying potentially untrusted integer values.
	if limits.SlotsPerStage > 0 {
		slots := report.Peaks.Slots
		minLanes := 1 + (slots-1)/limits.SlotsPerStage
		if report.Peaks.Lanes < minLanes {
			return errors.New("observed slots cannot fit the observed lanes")
		}
	}
	if err := validateProfiles(limits, report.Peaks.ProfilePlaces); err != nil {
		return err
	}
	for i, label := range limits.Labels {
		if !isID(label) {
			return fmt.Errorf("invalid fixture label at index %d", i)
		}
	}
	keys, ids := make(map[string]bool), make(map[string]bool)
	for i, run := range report.Runs {
		if !isID(run.Key) || !isID(run.ID) {
			return fmt.Errorf("run %d is missing a fixture key or Run ID", i)
		}
		if keys[run.Key] || ids[run.ID] {
			return fmt.Errorf("run %d duplicates a fixture key or Run ID", i)
		}
		keys[run.Key], ids[run.ID] = true, true
		if run.Submitted == nil || run.Submitted.IsZero() || run.Accepted == nil || run.Accepted.IsZero() {
			return fmt.Errorf("run %d is missing submitted or accepted evidence", i)
		}
		if run.Terminal == nil || run.Terminal.IsZero() {
			return fmt.Errorf("run %d is missing terminal evidence", i)
		}
		switch run.Outcome {
		case "succeeded", "failed", "cancelled":
		default:
			return fmt.Errorf("run %d has an invalid terminal outcome", i)
		}
	}
	if !report.Cleanup.Observed {
		return errors.New("final cleanup counts were not observed")
	}
	if c := report.Cleanup; c.Queued != 0 || c.Reservations != 0 || c.Allocations != 0 {
		return errors.New("queue, reservations or allocations did not drain to zero")
	}
	return nil
}

func validateProfiles(limits Limits, peaks map[string]int) error {
	if len(peaks) != len(limits.ProfileIDs) ||
		(limits.ProfileLimits != nil && len(limits.ProfileLimits) != len(limits.ProfileIDs)) {
		return errors.New("profile peaks or limits do not match the selected fixture profiles")
	}
	seen := make(map[string]bool)
	for i, id := range limits.ProfileIDs {
		if !isID(id) || seen[id] {
			return fmt.Errorf("invalid or duplicate profile at index %d", i)
		}
		seen[id] = true
		limit := limits.Lanes
		if limits.ProfileLimits != nil {
			var ok bool
			if limit, ok = limits.ProfileLimits[id]; !ok || limit < 0 {
				return fmt.Errorf("missing or invalid configured limit for profile at index %d", i)
			}
		}
		peak, ok := peaks[id]
		if !ok || peak < 0 || peak > limit {
			return fmt.Errorf("missing or excessive observed places for profile at index %d", i)
		}
	}
	return nil
}

func isHex(s string, size int) bool {
	if len(s) != size {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

// isID permits identifiers and platform labels, not arbitrary display text,
// URLs or raw error responses. Fixture producers must supply redacted values.
func isID(s string) bool {
	if len(s) == 0 || len(s) > 256 || strings.Contains(s, "://") {
		return false
	}
	for _, c := range s {
		switch {
		case 'a' <= c && c <= 'z', 'A' <= c && c <= 'Z', '0' <= c && c <= '9',
			strings.ContainsRune("._:-/@+=,", c):
		default:
			return false
		}
	}
	return true
}

// Write emits one complete validated report. Invalid reports are not written.
func Write(w io.Writer, report Report) error {
	if err := Validate(report); err != nil {
		return err
	}
	data, err := json.Marshal(report)
	if err != nil {
		return fmt.Errorf("encode capacity smoke report: %w", err)
	}
	data = append(data, '\n')
	if len(data) > MaxReportBytes {
		return errors.New("capacity smoke report exceeds size limit")
	}
	n, err := w.Write(data)
	if err == nil && n != len(data) {
		return io.ErrShortWrite
	}
	return err
}

// Read accepts only one bounded JSON document and rejects unknown fields,
// keeping accidental process logs or configuration out of the report contract.
func Read(r io.Reader) (Report, error) {
	data, err := io.ReadAll(io.LimitReader(r, MaxReportBytes+1))
	if err != nil {
		return Report{}, err
	}
	if len(data) > MaxReportBytes {
		return Report{}, errors.New("capacity smoke report exceeds size limit")
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	var report Report
	if err := decoder.Decode(&report); err != nil {
		return Report{}, errors.New("invalid capacity smoke report JSON")
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return Report{}, errors.New("unexpected data after capacity smoke report")
	}
	return report, Validate(report)
}
