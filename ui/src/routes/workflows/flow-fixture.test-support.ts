import { stageContract, workflowResource } from "../../test/builders-execution";

export function flowFixture(version = "1") {
  function role(name: string) {
    return {
      ...stageContract().agents.analyst!,
      namespace: name,
      ...(version === "1" ? { memoryNamespace: "journal" } : {}),
    };
  }
  const slot = { required: true, mediaTypes: ["text/plain"] };
  const from = { namespace: "plan", name: "notes" };
  return workflowResource("timetable", version, {
    inputs: { source: slot },
    outputs: { published: { ...slot, projectMaterial: true } },
    stages: {
      execute: stageContract({
        agents: { analyst: role("plan") },
        contextArtifacts: {
          original: { namespace: "inputs", name: "source", required: true },
        },
        resultArtifacts: { draft: { ...slot, from } },
        on: {
          ...stageContract().on,
          succeeded: { kind: "next", nextStage: "measure" },
        },
      }),
      measure: stageContract({
        agents: { analyst: role("measure") },
        session: "shared",
        contextArtifacts: { previous: { ...from, required: false } },
        resultArtifacts: {
          review: { ...slot, from: { namespace: "measure", name: "checked" } },
        },
        workflowOutputs: { published: "review" },
      }),
    },
  });
}
