package main

import (
	"bytes"
	"strings"
	"testing"
)

const valid = `{"policyID":"continuation","schemaVersion":1,"policyVersion":1,"parameters":{},"snapshot":{"gate":{"hasNew":true,"remainingTasks":1,"remainingRuns":2}}}`

func TestStrictLines(t *testing.T) {
	var input, want strings.Builder
	for _, bad := range []string{
		"", valid + "{}", "null", "{", strings.Replace(valid, "true", "null", 1),
		strings.Replace(valid, "true", "true,\"hasNew\":false", 1),
		strings.Replace(valid, "schemaVersion", "SchemaVersion", 1),
		strings.Replace(valid, "schemaVersion\":1", "schemaVersion\":2", 1),
		strings.Replace(valid, "policyVersion\":1", "policyVersion\":2", 1),
		strings.Replace(valid, "continuation", "unknown", 1),
		strings.Replace(valid, "{}", `{"extra":1}`, 1),
		strings.Replace(valid, "{}", "null", 1),
		strings.Replace(valid, `"parameters":{},`, "", 1),
		strings.Replace(valid, `"gate":`, `"hidden":true,"gate":`, 1),
		strings.Replace(valid, `"gate":`, `"select":null,"gate":`, 1),
	} {
		input.WriteString(bad + "\n")
		want.WriteString(`{"error":"invalid-input"}` + "\n")
	}
	input.WriteString(valid + "\n")
	want.WriteString(`{"decision":{"kind":"prepare"},"requestDigest":"sha256:a41b67e506e95954d00fd06dd7183f9da877ca481740ed278eedcb61159d30a8"}` + "\n")
	var output bytes.Buffer
	if err := serve(strings.NewReader(input.String()), &output); err != nil || output.String() != want.String() {
		t.Fatal(output.String(), err)
	}
}

func TestFrameLimit(t *testing.T) {
	line := strings.Repeat(" ", maxLine-len(valid)) + valid
	var out bytes.Buffer
	if err := serve(strings.NewReader(line+"\n"), &out); err != nil || !strings.Contains(out.String(), `"prepare"`) {
		t.Fatal(err, out.String())
	}
	out.Reset()
	if err := serve(strings.NewReader(" "+line+"\n"+valid+"\n"), &out); err == nil || out.Len() != 0 {
		t.Fatal("continued after framing error")
	}
}
