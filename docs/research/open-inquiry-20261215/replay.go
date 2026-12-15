// Feed one frozen menu per line. This offline reader accepts no decision,
// observation, answer key or model output other than the proposed menu.
package main

import (
	"bufio"
	"bytes"
	"fmt"
	"os"

	"github.com/grauwolf32/contractor/internal/artifactops"
)

func main() {
	input := bufio.NewScanner(os.Stdin)
	input.Buffer(nil, artifactops.MaxResearchBytes+1)
	count := 0
	for input.Scan() {
		data := bytes.TrimSpace(input.Bytes())
		choice, err := artifactops.SelectQuestion(data)
		if err != nil {
			fmt.Fprintln(os.Stderr, "invalid menu", count+1)
			os.Exit(1)
		}
		fmt.Println(string(choice))
		count++
	}
	if input.Err() != nil || count == 0 {
		fmt.Fprintln(os.Stderr, "missing or oversized input")
		os.Exit(1)
	}
}
