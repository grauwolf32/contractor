import { useLayoutEffect, useRef } from "react";
import { duration } from "../../ui/analytics-helpers";
import { display, evalUSD, rate } from "./efficiency-data";
import { measure, type Ranked } from "./ranking";
import { Icon } from "../../app/icon";

export function VariantMark({ index }: { index: number }) {
  const icons = [
    "layers",
    "trend",
    "workflow",
    "bars",
    "evals",
    "checks",
  ] as const;
  return (
    <span className="eh-mark" data-tone={index % 6}>
      <Icon name={icons[index % 6]!} size={16} />
    </span>
  );
}

// Reserve the point hit areas before placing labels. Tied scores often put
// several markers on one line. The table keeps every observation reachable.
function placeLabels(graph: HTMLElement) {
  const bounds = graph.getBoundingClientRect();
  const points = Array.from(
    graph.querySelectorAll<HTMLButtonElement>(".eh-point"),
  );
  const used = points.map((p) => p.getBoundingClientRect());
  const gap = 6;
  for (const point of points) {
    const label = point.querySelector("span");
    if (!label) continue;
    label.hidden = false;
    for (const direction of ["right", "left", "above", "below"]) {
      point.dataset.direction = direction;
      const r = label.getBoundingClientRect();
      const fits =
        r.left >= bounds.left &&
        r.right <= bounds.right &&
        r.bottom <= bounds.bottom + 7 &&
        r.top >= bounds.top - 9;
      if (
        fits &&
        !used.some(
          (u) =>
            u.left < r.right + gap &&
            u.right > r.left - gap &&
            u.top < r.bottom + 2 &&
            u.bottom > r.top - 2,
        )
      ) {
        used.push(r);
        break;
      }
      if (direction === "below") label.hidden = true;
    }
  }
}

export function RankingPlot({
  rows,
  selected,
  select,
  axis,
  onAxis,
}: {
  rows: Ranked[];
  selected: Ranked;
  select: (r: Ranked) => void;
  axis: "cost" | "time";
  onAxis: (a: "cost" | "time") => void;
}) {
  const points = rows.flatMap((row) => {
    const x = measure(row, axis);
    return x === null
      ? []
      : [{ row, x: Number(x), y: Number(measure(row, "pass")) / 10000 }];
  });
  const labels = new Map<string, number>();
  for (const { row } of points) {
    const name = row.pair[row.arm];
    labels.set(name, (labels.get(name) ?? 0) + 1);
  }
  const max = Math.max(0, ...points.map((p) => p.x));
  const step = Math.max(
    5,
    Math.ceil((102 - Math.min(100, ...points.map((p) => p.y))) / 25) * 5,
  );
  const low = Math.max(0, 100 - 5 * step);
  const scale = max > 0 ? max * 1.12 : 1;
  const ticks = max > 0 ? [0, 1, 2, 3, 4] : [0];
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    placeLabels(el);
    const observer = new ResizeObserver(() => placeLabels(el));
    observer.observe(el);
    return () => observer.disconnect();
  }, [rows, selected, axis]);
  const positions = points
    .map(({ row, x, y }) => ({
      row,
      x: (x / scale) * 100,
      y: ((100 - y) / (100 - low)) * 100,
    }))
    .sort((a, b) => Number(b.row === selected) - Number(a.row === selected));
  return (
    <section className="eh-panel eh-plot" aria-label="Pass rate scatter plot">
      <div className="eh-row">
        <h2>Pass rate vs {axis}</h2>
        <div className="eh-toggle">
          {(["cost", "time"] as const).map((a) => (
            <button
              type="button"
              key={a}
              onClick={() => onAxis(a)}
              aria-pressed={axis === a}
            >
              {a === "cost" ? "Cost / pass" : "Time"}
            </button>
          ))}
        </div>
      </div>
      {points.length ? (
        <div ref={ref} className="eh-graph">
          {Array.from({ length: 6 }, (_, i) => (
            <span className="eh-ytick" key={i} style={{ top: i * 20 + "%" }}>
              <span>{100 - ((100 - low) * i) / 5}%</span>
            </span>
          ))}
          {ticks.map((i) => (
            <span className="eh-xtick" key={i} style={{ left: i * 25 + "%" }}>
              <span>
                {axis === "cost"
                  ? evalUSD(BigInt(Math.round((i * scale) / 4)))
                  : duration(Math.round((i * scale) / 4000))}
              </span>
            </span>
          ))}
          {positions.map(({ row, x, y }) => {
            const t = row.pair.total,
              name = row.pair[row.arm];
            const description = [
              name,
              row.pair.name,
              t[row.arm].variantId,
              display(t, "pass", row.arm),
              display(t, axis, row.arm),
            ].join(" · ");
            return (
              <button
                type="button"
                className="eh-point"
                aria-pressed={row === selected}
                aria-label={description}
                title={description}
                data-tone={row.color % 6}
                key={row.key}
                style={{ left: x + "%", top: y + "%" }}
                onClick={() => select(row)}
              >
                {(points.length <= 30 || row === selected) && (
                  <span>
                    {name.length > 15 || labels.get(name)! > 1
                      ? `#${Math.floor(row.color / 2) + 1} · ${row.arm.toUpperCase()}`
                      : name}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      ) : (
        <p className="eh-empty">
          No comparable {axis === "cost" ? "prices per pass" : "durations"}. Try
          the other axis.
        </p>
      )}
      <small className="eh-row">
        <span>
          ↖ Higher pass rate, {axis === "cost" ? "lower cost" : "less time"}
        </span>
        <span>
          {points.length < rows.length
            ? rate(points.length) + " of " + rows.length + " plotted · "
            : ""}
          {axis === "cost" ? "USD per pass" : "Median time"}
        </span>
      </small>
    </section>
  );
}
