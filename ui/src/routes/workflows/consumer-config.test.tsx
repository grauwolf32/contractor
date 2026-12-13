import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { components } from "../../api/generated/public";
import { ConsumerConfigList } from "./consumer-config";

function configuration(role: "compactor" | "summarizer") {
  const policy = {
    policyId: role,
    version: "1",
    digest: `sha256:${"a".repeat(64)}`,
  };
  const consumer: components["schemas"]["ConsumerExecutionConfig"] = {
    modelPolicy: { ...policy, policyId: "worker" },
    model: "primary-route",
  };
  if (role === "compactor") {
    consumer.compactorModelPolicy = policy;
    consumer.compactorModel = "budget-policy-route";
  } else {
    consumer.summarizerModelPolicy = policy;
    consumer.summarizerModel = "budget-policy-route";
  }
  return { agents: { reviewer: consumer } };
}

describe("auxiliary model provenance", () => {
  it.each(["compactor", "summarizer"] as const)(
    "shows %s inheritance only in catalog views",
    (role) => {
      const config = configuration(role);
      const { rerender } = render(
        <ConsumerConfigList
          config={config}
          workerLabel={(name) => name}
          className="models"
        />,
      );
      expect(screen.queryByText("budget-policy-route")).not.toBeInTheDocument();
      expect(
        screen.getByText(
          role === "compactor"
            ? /uses the same model/
            : /follows Worker model by default/,
        ),
      ).toBeInTheDocument();
      // Historical explicit pins may retain canonical IDs. Their observed
      // requested alias must never be replaced by current inheritance rules.
      rerender(
        <ConsumerConfigList
          config={config}
          workerLabel={(name) => name}
          className="models"
          exact
        />,
      );
      expect(screen.getByText("budget-policy-route")).toBeInTheDocument();
    },
  );
});
