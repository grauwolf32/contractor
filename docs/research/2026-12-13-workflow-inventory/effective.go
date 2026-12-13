//go:build ignore

// Count resolved base selections and inline variants separately.
package main

import (
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
)

func main() {
	const absent = ".absent-v567-managed"
	if _, err := os.Lstat(absent); !os.IsNotExist(err) {
		log.Fatal("expected an absent managed root")
	}
	snapshot, _, err := configload.LoadUnionReadOnly("configs", absent)
	if err != nil {
		log.Fatal(err)
	}
	counts := map[string]int{}
	count := func(scope string, cfg resolved.ResolvedStageExecutionConfig) {
		add := func(field, origin string) {
			kind := "explicit"
			if origin == "" {
				kind = "inactive"
			} else if strings.HasPrefix(origin, "default.") {
				kind = "default"
			}
			counts[scope+"."+field+"."+kind]++
		}
		if cfg.Planner != nil {
			add("planner.compactor", cfg.Planner.Origins.CompactorModelPolicy)
		}
		for _, a := range cfg.Agents {
			add("agent.summarizer", a.Origins.SummarizerModelPolicy)
			add("agent.compactor", a.Origins.CompactorModelPolicy)
		}
	}
	for _, w := range snapshot.Workflows() {
		counts["versions"]++
		for _, s := range w.Stages {
			counts["session."+string(s.Session)]++
			count("base", s.ExecutionConfig)
			for _, on := range []*resolved.TransitionAction{&s.On.Failed, &s.On.Interrupted, s.On.Summarized} {
				if on != nil && on.Escalate != nil {
					count("escalation", on.Escalate.ExecutionConfig.Effective)
				}
			}
		}
	}
	fmt.Println(counts)
}
