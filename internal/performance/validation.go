package performance

import (
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
)

var errInvalidRecord = errors.New("invalid bounded performance record")

func (s Sample) Validate() error {
	_, err := s.encode()
	return err
}

func (s Sample) encode() ([]byte, error) {
	if err := s.validateFields(); err != nil {
		return nil, err
	}
	return encodeRecord(s)
}

func (s Sample) validateFields() error {
	if s.Version != 1 || strings.TrimSpace(s.Generation) == "" || len(s.Generation) > 128 || s.ObservedAt.IsZero() {
		return errInvalidRecord
	}
	type group struct {
		value    *Freshness
		interval uint32
	}
	groups := make([]group, 0, 6)
	if s.GPU != nil {
		if s.GPU.Validate() != nil {
			return errInvalidRecord
		}
		groups = append(groups, group{&s.GPU.Freshness, 15})
	}
	if s.Process != nil {
		groups = append(groups, group{&s.Process.Freshness, 15})
		if h := s.Process.GCPauses; h != nil {
			if len(h.BoundsSeconds) > MaxGCPauseBounds || len(h.Counts) != len(h.BoundsSeconds)+1 {
				return errInvalidRecord
			}
			for i, bound := range h.BoundsSeconds {
				if math.IsNaN(bound) || math.IsInf(bound, 0) || bound < 0 || (i > 0 && bound <= h.BoundsSeconds[i-1]) {
					return errInvalidRecord
				}
			}
		}
	}
	if s.Pool != nil {
		groups = append(groups, group{&s.Pool.Freshness, 15})
	}
	if s.Database != nil {
		groups = append(groups, group{&s.Database.Freshness, 60})
	}
	if s.DatabaseSize != nil {
		groups = append(groups, group{&s.DatabaseSize.Freshness, 300})
	}
	if s.HTTP != nil {
		groups = append(groups, group{&s.HTTP.Freshness, 15})
		if s.HTTP.Surfaces[0].Surface != Public || s.HTTP.Surfaces[1].Surface != Private {
			return errInvalidRecord
		}
		for _, surface := range s.HTTP.Surfaces {
			h := surface.Duration
			if h.Buckets[13] != h.Count {
				return errInvalidRecord
			}
			for i, count := range h.Buckets {
				if i > 0 && count < h.Buckets[i-1] {
					return errInvalidRecord
				}
			}
		}
	}
	for _, group := range groups {
		if group.value.Validate() != nil || group.value.IntervalSeconds != group.interval || group.value.LastAttemptAt.After(s.ObservedAt) {
			return errInvalidRecord
		}
	}
	return nil
}

func (f Freshness) Validate() error {
	switch f.Status {
	case OK, Partial, Unavailable:
	default:
		return errInvalidRecord
	}
	if f.Reason != nil {
		switch *f.Reason {
		case UnsupportedPlatform, ReadFailed, SamplingGap, CounterReset, MissingBaseline, PermissionDenied, StatisticsDisabled, DatabaseUnavailable, BudgetExceeded, RecordLimit, GPUNotAvailable, UnsupportedMetric:
		default:
			return errInvalidRecord
		}
	}
	if f.Status == OK && (f.Reason != nil || f.ObservedAt == nil) {
		return errInvalidRecord
	}
	if f.LastAttemptAt.IsZero() || (f.ObservedAt != nil && (f.ObservedAt.IsZero() || f.ObservedAt.After(f.LastAttemptAt))) {
		return errInvalidRecord
	}
	c := f.Coverage
	if c.StartedAt.IsZero() || c.EndedAt.IsZero() || c.EndedAt.Before(c.StartedAt) || c.EndedAt.After(f.LastAttemptAt) || c.ObservedSamples > c.ExpectedSamples || c.DurationSeconds < 0 || math.IsNaN(c.DurationSeconds) || math.IsInf(c.DurationSeconds, 0) {
		return errInvalidRecord
	}
	if f.Status == OK && c.ObservedSamples < c.ExpectedSamples {
		return errInvalidRecord
	}
	switch f.IntervalSeconds {
	case 15, 60, 300:
	default:
		return errInvalidRecord
	}
	return nil
}

// The writer enforces the encoded size once. History reads already have the
// bounded bytes and can validate the typed numbers directly.
func encodeRecord(record any) ([]byte, error) {
	if !validNumbers(reflect.ValueOf(record)) {
		return nil, errInvalidRecord
	}
	raw, err := json.Marshal(record)
	if err != nil || len(raw) > MaxRecordBytes {
		return nil, errInvalidRecord
	}
	return raw, nil
}

// All performance records are closed structs of measurements, counters,
// timestamps and labels. Walk the typed values without coercing counters to
// float64 or rebuilding the JSON as maps. New field kinds fail closed.
func validNumbers(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.Pointer:
		return v.IsNil() || validNumbers(v.Elem())
	case reflect.Struct:
		if v.Type() == reflect.TypeFor[time.Time]() {
			return true
		}
		for i := 0; i < v.NumField(); i++ {
			if !validNumbers(v.Field(i)) {
				return false
			}
		}
	case reflect.Array, reflect.Slice:
		for i := 0; i < v.Len(); i++ {
			if !validNumbers(v.Index(i)) {
				return false
			}
		}
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return v.Uint() <= exactinteger.Max
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return v.Int() >= 0 && v.Int() <= exactinteger.Max
	case reflect.Float64:
		n := v.Float()
		// encoding/json emits integral floats below 1e21 as integer tokens.
		return n >= 0 && !math.IsInf(n, 0) && (n <= exactinteger.Max || n >= 1e21)
	case reflect.String, reflect.Bool:
		return true
	default:
		return false
	}
	return true
}
