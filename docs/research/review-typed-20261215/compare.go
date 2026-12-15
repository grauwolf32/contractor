//go:build ignore

// Stream the frozen inputs through the same operation as research-review@6.
// Run from replay.py, offline. Each line is a revision, a tab and exact state bytes.
package main

import (
	"bufio"
	"bytes"
	"fmt"
	"os"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func main() {
	lines := bufio.NewScanner(os.Stdin)
	lines.Buffer(nil, artifactops.MaxResearchStateBytes+512)
	for n := 1; lines.Scan(); n++ {
		id, raw, ok := bytes.Cut(lines.Bytes(), []byte{'\t'})
		if !ok {
			panic("expected revision before state")
		}
		rev := string(id)
		ref := contracts.ArtifactRef{Namespace: "inputs", Name: "state", Revision: &rev}
		result, err := artifactops.ReviewEvidence(artifactops.Input{
			Exact: contracts.ExactContent(ref, "application/json", raw), Data: raw,
		})
		if err != nil {
			panic(fmt.Errorf("input %d: %w", n, err))
		}
		if _, err := fmt.Println(string(result)); err != nil {
			panic(err)
		}
	}
	if err := lines.Err(); err != nil {
		panic(err)
	}
}
