import type { Spend } from "../../api/run-spend";
import { PromptCacheLine } from "../../widgets/llm-cost/prompt-cache";
import { nf } from "./spend-format";

type Usage = Spend["items"][number]["usage"];

export function SpendTokens({ usage }: { usage: Usage }) {
  if (!usage || usage.coverage === "unavailable") {
    return <span className="token-usage">Tokens unavailable</span>;
  }
  const count = (value?: string) =>
    value === undefined ? "—" : nf(BigInt(value));
  return (
    <span className="token-usage">
      <span>
        In <b>{count(usage.inputTokens)}</b>
      </span>
      <span>
        Out <b>{count(usage.outputTokens)}</b>
      </span>
      <span>
        Total <b>{count(usage.totalTokens)}</b>
      </span>
      <PromptCacheLine showCalls value={usage.promptCache} />
      {usage.coverage === "partial" && (
        <span className="token-gap">Partial usage</span>
      )}
    </span>
  );
}
