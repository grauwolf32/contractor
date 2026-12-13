// Command strategyreplay is a local JSON Lines adapter to the Audit decision.
// A malformed record has one closed error response. A framing or I/O error
// terminates the stream rather than treating a suffix as another request.
package main

import (
	"bufio"
	"errors"
	"io"
	"os"
	"strconv"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/auditstrategy"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const maxLine = auditcontract.MaximumDocumentBytes

type response struct {
	RequestDigest string                 `json:"requestDigest"`
	Decision      auditstrategy.Decision `json:"decision"`
}

func main() {
	if err := serve(os.Stdin, os.Stdout); err != nil {
		os.Exit(1)
	}
}

func serve(in io.Reader, out io.Writer) error {
	lines := bufio.NewScanner(in)
	lines.Buffer(make([]byte, 4096), maxLine+2)
	for lines.Scan() {
		if len(lines.Bytes()) > maxLine {
			return errors.New("request line too long")
		}
		reply := answer(lines.Bytes())
		if _, err := out.Write(append(reply, '\n')); err != nil {
			return err
		}
	}
	return lines.Err()
}

func answer(line []byte) []byte {
	invalid := []byte(`{"error":"invalid-input"}`)
	if !utf8.Valid(line) || !strictjson.ValidUnicodeEscapes(line) || strictjson.HasNULEscape(line) {
		return invalid
	}
	// Bound expansion before allocating typed slices. Even four full lists
	// of 32 records need fewer than 2,048 values in this closed schema.
	_, err := strictjson.DecodeBounded(line, strictjson.Bounds{
		MaxNodes: 2048, MaxDepth: 10, MaxStringBytes: 64 << 10,
	}, func(s string) (int64, bool) {
		n, err := strconv.ParseInt(s, 10, 64)
		return n, err == nil && n >= 0 && n <= exactinteger.Max
	})
	var request auditstrategy.Request
	if err != nil || strictjson.DecodeNonNull(line, &request) != nil {
		return invalid
	}
	d, err := auditstrategy.Decide(request)
	if err != nil {
		return invalid
	}
	digest, err := contentdigest.CanonicalJSON(request)
	if err != nil {
		return invalid
	}
	reply, err := strictjson.Canonical(response{RequestDigest: digest, Decision: d})
	if err != nil || len(reply) > maxLine {
		return invalid
	}
	return reply
}
