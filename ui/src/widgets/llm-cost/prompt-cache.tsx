import { useState } from "react";
import type { LLMCost } from "../../api/llm-cost";
import { FilterChips } from "../../ui";
import { Icon } from "../../app/icon";
import { pct, width } from "../../ui/analytics-helpers";
import "./prompt-cache.css";

type Cache = LLMCost["promptCache"];
type Unit = "tokens" | "calls";
const note = "Missing cache counts are treated as misses.";
const count = (n: bigint) => n.toLocaleString("en-US");

function measure(value: Cache, unit: Unit) {
  if (!value) return;
  const calls = BigInt(value.calls),
    hits = BigInt(value.hits);
  const input = BigInt(value.inputTokens),
    cached = BigInt(value.cachedInputTokens);
  const total = unit === "calls" ? calls : input;
  const used = unit === "calls" ? hits : cached;
  if (
    !total ||
    hits > calls ||
    cached > input ||
    hits > cached ||
    (!hits && cached)
  )
    return;
  return {
    rate: pct(used, total),
    width: width(used, total) + "%",
    left:
      count(used) +
      (unit === "tokens" ? " cached" : hits === 1n ? " hit" : " hits"),
    right:
      count(total - used) +
      (unit === "tokens"
        ? " uncached"
        : total - used === 1n
          ? " miss"
          : " misses"),
    partial: value.coverage === "partial",
  };
}

export function PromptCacheLine({
  value,
  showCalls = false,
}: {
  value: Cache;
  showCalls?: boolean;
}) {
  const metric = measure(value, "tokens");
  if (!metric || !value) return null;
  return (
    <span
      className="pc-inline"
      title={metric.left + " · " + metric.right + ". " + note}
    >
      <span className="pc-track" aria-hidden="true">
        <span style={{ width: metric.width }} />
      </span>
      <span>
        <b>{metric.rate}</b> cached
        {showCalls && (
          <>
            {" "}
            · {count(BigInt(value.hits))}/{count(BigInt(value.calls))} hits
          </>
        )}
        {metric.partial && " · partial"}
      </span>
    </span>
  );
}

function CacheRow({
  label,
  value,
  unit,
}: {
  label?: string;
  value: Cache;
  unit: Unit;
}) {
  const metric = measure(value, unit);
  return (
    <div className="pc-row">
      {label && <span className="pc-label">{label}</span>}
      {metric ? (
        <>
          <div className="pc-stat">
            <strong>{metric.rate}</strong>
            <span>
              {unit === "tokens" ? "of input cached" : "call hit rate"}
              {metric.partial && " · partial"}
            </span>
          </div>
          <div className="pc-breakdown">
            <span className="pc-track" aria-hidden="true">
              <span style={{ width: metric.width }} />
            </span>
            <div className="pc-legend">
              <span>{metric.left}</span>
              <span>{metric.right}</span>
            </div>
          </div>
        </>
      ) : (
        <span>
          {unit === "tokens" ? "No recorded input" : "No recorded calls"}
        </span>
      )}
    </div>
  );
}

export function PromptCachePanel({
  value,
  comparison,
  onModels,
}: {
  value: Cache;
  comparison?: { candidate: Cache };
  onModels?: () => void;
}) {
  const [unit, setUnit] = useState<Unit>("tokens");
  if (!value && !comparison?.candidate) return null;
  return (
    <section className="pc-panel" aria-label="Prompt cache">
      <div className="pc-head">
        <h3>
          <Icon name="layers" size={16} /> Prompt cache
        </h3>
        <FilterChips
          label="Cache metric"
          value={unit}
          onChange={setUnit}
          options={[
            { value: "tokens", label: "Input tokens" },
            { value: "calls", label: "Calls" },
          ]}
        />
      </div>
      {comparison ? (
        <>
          <CacheRow label="A · Baseline" unit={unit} value={value} />
          <CacheRow
            label="B · Candidate"
            unit={unit}
            value={comparison.candidate}
          />
        </>
      ) : (
        <CacheRow unit={unit} value={value} />
      )}
      <div className="pc-footer">
        <small>{note}</small>
        {onModels && (
          <button type="button" className="go" onClick={onModels}>
            By model <Icon name="arrow-right" size={14} />
          </button>
        )}
      </div>
    </section>
  );
}
