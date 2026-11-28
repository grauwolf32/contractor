import { conforming, DIGEST } from "./builders";
import { stageContract, workflowResource } from "./builders-execution";

export const findingCheckPolicy = conforming("ConfigurationResource", {
  ref: { kind: "model-policies", name: "worker", version: "1", digest: DIGEST },
  body: {
    model: "configured-model",
    maxModelCalls: 12,
    maxToolCalls: 24,
    maxTotalTokens: 16000,
  },
  source: "managed",
});

export function findingCheckWorkflow(
  retest = false,
  method: "http" | "source" = "http",
) {
  const source = method === "source";
  return workflowResource(
    `finding-${method}-${retest ? "retest" : "validation"}`,
    "1",
    {
      parameters: source ? {} : { target: { required: true } },
      inputs: {
        finding: { required: true, mediaTypes: ["application/json"] },
        context: { required: true, mediaTypes: ["application/json"] },
        ...(source
          ? { source: { required: true, mediaTypes: ["application/zip"] } }
          : {}),
        ...(retest
          ? { baseline: { required: true, mediaTypes: ["application/json"] } }
          : {}),
      },
      outputs: {
        result: {
          required: true,
          mediaTypes: ["application/json"],
          primary: true,
        },
      },
      stages: {
        execute: stageContract({
          planner: { plannerId: "passthrough", version: "1" },
          agents: {
            validator: {
              template: {
                templateId: source
                  ? "source_findings_reviewer"
                  : "finding_http_validator",
                version: source ? (retest ? "3" : "2") : retest ? "2" : "1",
                digest: DIGEST,
              },
              namespace: "finding-check",
              skills: [],
              contextManagement: { strategy: "template@1" },
            },
          },
          executionConfig: {
            agents: {
              validator: {
                modelPolicy: {
                  policyId: "worker",
                  version: "1",
                  digest: DIGEST,
                },
              },
            },
          },
        }),
      },
    },
  );
}
