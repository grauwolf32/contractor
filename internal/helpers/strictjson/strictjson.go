// Package strictjson adds the checks encoding/json does not make on its own:
// duplicate object keys, member names that match a field only when case is
// ignored, unknown members, missing required members, trailing values, lone
// UTF-16 surrogate escapes, the NUL escape PostgreSQL cannot store, and RFC
// 8785 canonical encoding. Callers map the errors to their own codes.
//
// A struct field tagged `strictjson:"required"` names a member every object
// decoded into the struct must set to a non-null value, and
// `strictjson:"required,nullable"` one it must set but may set to null, as a
// JSON Schema required list does. Without the tag encoding/json would leave
// an omitted or null member at its zero value. DecodeNonNull additionally
// rejects optional null members unless tagged `strictjson:"nullable"`.
// For time.Time fields, `format:"date-time"` also checks the wire syntax
// before time.Time decodes the calendar date and offset.
package strictjson

import (
	"encoding/json"
	"errors"
	"io"
	"reflect"

	"github.com/ucarion/jcs"
)

var (
	ErrDuplicateKey = errors.New("JSON object has a duplicate key")
	ErrTrailingData = errors.New("JSON value has trailing data")
	ErrInvalid      = errors.New("JSON value is invalid")
	// ErrUnknownField reports an object member whose name matches no field
	// of the target struct exactly, including a name encoding/json would
	// match case-insensitively.
	ErrUnknownField = errors.New("JSON object has an unknown member")
	// ErrMissingField reports an object that omits a member its target
	// struct tags strictjson:"required", or sets one that is not nullable
	// to null, and a null where such a struct is expected.
	ErrMissingField = errors.New("JSON object lacks a required member")
)

// Decode decodes exactly one JSON value into target. Beyond encoding/json with
// unknown fields disallowed, it rejects anywhere in the value:
//   - a repeated object member name, after unescaping (ErrDuplicateKey);
//   - a member whose name matches no field of its target struct exactly,
//     such as a case alias encoding/json would accept (ErrUnknownField);
//   - an omitted required member, a null one that is not nullable, and a
//     null in place of a struct with required members (ErrMissingField);
//   - anything after the value, valid or not (ErrTrailingData).
//
// A duplicate key is reported before member errors. A type that decodes
// itself with UnmarshalJSON or UnmarshalText is checked for duplicate keys
// only; its method checks its own members, normally with Decode. Syntax and
// type errors are returned as encoding/json reports them.
func Decode(data []byte, target any) error {
	return decode(data, target, false)
}

// DecodeNonNull applies Decode's checks and rejects explicit null for typed
// values and object members unless the field is tagged strictjson:"nullable"
// or strictjson:"required,nullable". Untyped map values retain ordinary JSON
// nulls. This is the private-wire omission rule; Decode retains the caller's
// public nullable-field semantics.
func DecodeNonNull(data []byte, target any) error {
	return decode(data, target, true)
}

func decode(data []byte, target any, nonNull bool) error {
	var info *typeInfo
	if value := reflect.ValueOf(target); value.Kind() == reflect.Pointer && !value.IsNil() {
		info = infoFor(value.Type().Elem())
	} else {
		info = anyInfo
	}
	err := checkNonNull(data, info, nonNull)
	if err != nil && !errors.Is(err, errSyntax) {
		return err
	}
	// The scan has already rejected unknown members and trailing data, so
	// json.Unmarshal decodes in place instead of a Decoder copying the input.
	if decodeErr := json.Unmarshal(data, target); decodeErr != nil {
		return decodeErr
	}
	if err != nil {
		// encoding/json accepted what the scanner could not read: fail
		// closed rather than trust either.
		return ErrInvalid
	}
	return nil
}

// RequireEOF reports whether decoder has consumed its input: nil at EOF,
// ErrTrailingData for another JSON value and the decoder error otherwise.
func RequireEOF(decoder *json.Decoder) error {
	var trailing json.RawMessage
	err := decoder.Decode(&trailing)
	switch {
	case errors.Is(err, io.EOF):
		return nil
	case err != nil:
		return err
	default:
		return ErrTrailingData
	}
}

// RejectDuplicateKeys reads one JSON value and reports ErrDuplicateKey for a
// repeated object member name and ErrTrailingData for anything after the
// value. Invalid JSON reports ErrInvalid.
func RejectDuplicateKeys(data []byte) error {
	if err := check(data, anyInfo); err != nil {
		if errors.Is(err, errSyntax) {
			return ErrInvalid
		}
		return err
	}
	return nil
}

// ValidUnicodeEscapes reports whether every complete \uXXXX escape in data
// forms a Unicode scalar value. encoding/json silently replaces lone UTF-16
// surrogate escapes with U+FFFD, which would merge distinct byte identities.
// Malformed escapes are left for the JSON decoder to reject.
func ValidUnicodeEscapes(data []byte) bool {
	for index := 0; index < len(data); index++ {
		if data[index] != '\\' {
			continue
		}
		index++
		if index >= len(data) || data[index] != 'u' {
			continue
		}
		code, ok := hexQuad(data, index+1)
		if !ok {
			continue
		}
		index += 4
		switch {
		case code >= 0xdc00 && code <= 0xdfff:
			return false
		case code >= 0xd800 && code <= 0xdbff:
			if index+2 >= len(data) || data[index+1] != '\\' || data[index+2] != 'u' {
				return false
			}
			low, ok := hexQuad(data, index+3)
			if !ok || low < 0xdc00 || low > 0xdfff {
				return false
			}
			index += 6
		}
	}
	return true
}

// HasNULEscape reports whether a JSON text holds the escape \u0000 in a
// string or member name. PostgreSQL cannot hold U+0000 in text or jsonb: a
// cast of such a text to jsonb, and every json operator on it, fails with
// SQLSTATE 22P05. A raw NUL byte is not valid JSON, so the escape is its only
// spelling; an escaped backslash before "u0000" is text, not an escape.
func HasNULEscape(data []byte) bool {
	for index := 0; index < len(data); index++ {
		if data[index] != '\\' {
			continue
		}
		index++
		if index >= len(data) || data[index] != 'u' {
			continue
		}
		if code, ok := hexQuad(data, index+1); ok && code == 0 {
			return true
		}
	}
	return false
}

func hexQuad(data []byte, start int) (uint16, bool) {
	if start+4 > len(data) {
		return 0, false
	}
	var result uint16
	for _, digit := range data[start : start+4] {
		result <<= 4
		switch {
		case digit >= '0' && digit <= '9':
			result |= uint16(digit - '0')
		case digit >= 'a' && digit <= 'f':
			result |= uint16(digit-'a') + 10
		case digit >= 'A' && digit <= 'F':
			result |= uint16(digit-'A') + 10
		default:
			return 0, false
		}
	}
	return result, true
}

// Canonical returns the RFC 8785 (JCS) encoding of value's encoding/json form.
func Canonical(value any) ([]byte, error) {
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	var generic any
	if err := json.Unmarshal(encoded, &generic); err != nil {
		return nil, err
	}
	formatted, err := jcs.Format(generic)
	if err != nil {
		return nil, err
	}
	return []byte(formatted), nil
}
