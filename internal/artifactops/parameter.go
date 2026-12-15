package artifactops

import (
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// MaxParameterJSONBytes bounds the raw parameter before parsing or copying.
const MaxParameterJSONBytes = 64 << 10

// ParameterJSON validates an envelope. The consumer owns its domain schema.
// Preserve the exact bytes since downstream pins include number spelling,
// whitespace and Unicode escapes.
func ParameterJSON(raw string) ([]byte, error) {
	if len(raw) > MaxParameterJSONBytes || !utf8.ValidString(raw) {
		return nil, contracts.Invalidf("invalid JSON parameter size or encoding")
	}
	body := strings.TrimLeft(raw, " \t\n\r")
	if len(body) == 0 || (body[0] != '[' && body[0] != '{') {
		return nil, contracts.Invalidf("expected a JSON object or array")
	}
	data := []byte(raw)
	if !strictjson.ValidUnicodeEscapes(data) || strictjson.RejectDuplicateKeys(data) != nil {
		return nil, contracts.Invalidf("invalid JSON parameter")
	}
	return data, nil
}
