import { useRef, useState, useLayoutEffect } from "react";
import { Button, IconButton } from "../../ui";
import { Icon } from "../../app/icon";
import type { BlockType } from "./document";
import type { StudioGraph, StudioNode } from "./graph";
import type { Problem } from "./validation";
import { NODE_HEIGHT, NODE_WIDTH } from "./layout";

export function StudioCanvas({
  graph,
  expanded,
  onExpand,
  selected,
  onSelect,
  problems,
  onAdd,
  connect,
  onConnect,
}: {
  graph: StudioGraph;
  expanded: boolean;
  onExpand: () => void;
  selected: string;
  onSelect: (node: StudioNode, showProperties?: boolean) => void;
  problems: Problem[];
  onAdd: (type: BlockType) => void;
  connect: string | undefined;
  onConnect: (node: StudioNode) => void;
}) {
  const [positions, setPositions] = useState<
    Record<string, { x: number; y: number }>
  >({});
  const [showHelp, setShowHelp] = useState(false);
  const [zoom, setZoom] = useState(1);
  const viewport = useRef<HTMLDivElement>(null);
  const drag = useRef<{
    id: string;
    x: number;
    y: number;
    startX: number;
    startY: number;
  } | null>(null);
  const pan = useRef<{
    x: number;
    y: number;
    left: number;
    top: number;
  } | null>(null);
  const nodes = graph.nodes.map((node) => ({
    ...node,
    ...(positions[node.id] ?? {}),
  }));
  const width = Math.max(1, ...nodes.map((n) => n.x + NODE_WIDTH + 24));
  const height = Math.max(1, ...nodes.map((n) => n.y + NODE_HEIGHT + 24));
  const first = nodes.find((node) => node.id === selected) ?? nodes[0];
  const centered = useRef(false);
  const target = useRef<{ x: number; y: number } | undefined>(undefined);
  // Keep the same graph point in view on both sides of the layout change.
  // Expanding can remove all scrollbars, so remember the original center.
  const layoutCenter = useRef<typeof target.current>(undefined);
  useLayoutEffect(() => {
    if (!expanded && layoutCenter.current) {
      target.current = layoutCenter.current;
      layoutCenter.current = undefined;
    }
  }, [expanded]);
  useLayoutEffect(() => {
    const view = viewport.current;
    if (!view || !first) return;
    const center = () => {
      if (!view.clientWidth || !view.clientHeight) return;
      if (centered.current && !target.current) return;
      const at = target.current ?? {
        x: first.x + NODE_WIDTH / 2,
        y: first.y + NODE_HEIGHT / 2,
      };
      view.scrollLeft = at.x * zoom - view.clientWidth / 2;
      view.scrollTop = at.y * zoom - view.clientHeight / 2;
      target.current = undefined;
      centered.current = true;
    };
    center();
    if (centered.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(center);
    observer.observe(view);
    return () => observer.disconnect();
  }, [first, zoom, expanded]);
  function graphCenter(view: HTMLElement) {
    return {
      x:
        (view.scrollLeft + Math.min(view.clientWidth, width * zoom) / 2) / zoom,
      y:
        (view.scrollTop + Math.min(view.clientHeight, height * zoom) / 2) /
        zoom,
    };
  }
  function zoomAroundCenter(next: number) {
    const view = viewport.current;
    if (!view || next === zoom) return;
    const center = graphCenter(view);
    // Keep an already visible selection readable when zooming in. When
    // panned away from it, zoom where the user is looking instead.
    if (first && next > zoom) {
      const x = first.x + NODE_WIDTH / 2;
      const y = first.y + NODE_HEIGHT / 2;
      const inside =
        (Math.abs(x - center.x) + NODE_WIDTH / 2) * zoom <=
          view.clientWidth / 2 + 1 &&
        (Math.abs(y - center.y) + NODE_HEIGHT / 2) * zoom <=
          view.clientHeight / 2 + 1;
      if (inside) {
        center.x = x;
        center.y = y;
      }
    }
    target.current = center;
    setZoom(next);
  }
  const move = (id: string, x: number, y: number) =>
    setPositions((current) => ({
      ...current,
      [id]: { x: Math.max(10, x), y: Math.max(20, y) },
    }));
  return (
    <section className="studio-canvas" aria-label="Definition graph">
      <div className="studio-canvas-tools">
        <Button
          onClick={() => zoomAroundCenter(Math.max(0.001, zoom - 0.2))}
          aria-label="Zoom out"
        >
          −
        </Button>
        <output aria-label="Canvas zoom">
          {zoom < 0.01 ? (zoom * 100).toFixed(1) : Math.round(zoom * 100)}%
        </output>
        <Button
          onClick={() => zoomAroundCenter(Math.min(1.6, zoom + 0.2))}
          aria-label="Zoom in"
        >
          +
        </Button>
        <Button
          onClick={() => {
            setPositions({});
            setZoom(1);
            centered.current = false;
          }}
        >
          Auto arrange
        </Button>
        <Button
          onClick={() => {
            const view = viewport.current;
            if (!view) return;
            if (!nodes.length) return;
            const next = Math.max(
              0.001,
              Math.min(1, view.clientWidth / width, view.clientHeight / height),
            );
            const center = { x: width / 2, y: height / 2 };
            if (next === zoom) {
              view.scrollLeft = center.x * zoom - view.clientWidth / 2;
              view.scrollTop = center.y * zoom - view.clientHeight / 2;
            } else {
              target.current = center;
              setZoom(next);
            }
          }}
        >
          Fit graph
        </Button>
        <IconButton
          className="studio-help-toggle"
          label="Graph controls"
          aria-expanded={showHelp}
          variant="ghost"
          icon={<Icon name="info" size={16} />}
          onClick={() => setShowHelp(!showHelp)}
        />
        <IconButton
          label={expanded ? "Restore panels (Esc)" : "Expand graph"}
          icon={<Icon name={expanded ? "close" : "expand"} size={16} />}
          onClick={() => {
            const view = viewport.current;
            if (view && !expanded) {
              layoutCenter.current = graphCenter(view);
              target.current = layoutCenter.current;
            }
            onExpand();
          }}
        />
      </div>
      {(connect || showHelp) && (
        <p className="studio-canvas-help">
          {connect
            ? "Choose the destination stage. Escape cancels the connection."
            : "Select a block to edit. Drag its handle to arrange or move it with the arrow keys."}
        </p>
      )}
      <div
        ref={viewport}
        className="studio-viewport"
        tabIndex={0}
        aria-label="Scrollable graph canvas"
        onDragOver={(event) => {
          if (
            event.dataTransfer.types.includes(
              "application/contractor-studio-block",
            )
          )
            event.preventDefault();
        }}
        onDrop={(event) => {
          event.preventDefault();
          const type = event.dataTransfer.getData(
            "application/contractor-studio-block",
          );
          if (
            [
              "stage",
              "input",
              "output",
              "parameter",
              "role",
              "toolset",
              "skill",
            ].includes(type)
          )
            onAdd(type as BlockType);
        }}
        onPointerDown={(event) => {
          if ((event.target as HTMLElement).closest("button")) return;
          pan.current = {
            x: event.clientX,
            y: event.clientY,
            left: event.currentTarget.scrollLeft,
            top: event.currentTarget.scrollTop,
          };
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          if (!pan.current) return;
          event.currentTarget.scrollLeft =
            pan.current.left - (event.clientX - pan.current.x);
          event.currentTarget.scrollTop =
            pan.current.top - (event.clientY - pan.current.y);
        }}
        onPointerUp={() => {
          pan.current = null;
        }}
        onPointerCancel={() => {
          pan.current = null;
        }}
      >
        <div
          style={{
            width: width * zoom,
            height: height * zoom,
            overflow: "clip",
          }}
        >
          <div
            className="studio-world"
            style={{ width, height, transform: `scale(${zoom})` }}
          >
            <svg
              width={width}
              height={height}
              className="studio-wires"
              aria-hidden="true"
            >
              {graph.edges.map((edge, index) => {
                const from = nodes.find((node) => node.id === edge.from)!,
                  to = nodes.find((node) => node.id === edge.to)!;
                const terminal = to.type === "failure";
                const sx = from.x + (terminal ? NODE_WIDTH / 2 : NODE_WIDTH),
                  sy = from.y + (terminal ? NODE_HEIGHT : NODE_HEIGHT / 2),
                  tx = to.x + (terminal ? NODE_WIDTH / 2 : 0),
                  ty = to.y + (terminal ? 0 : NODE_HEIGHT / 2);
                const bend = Math.max(45, Math.abs(tx - sx) * 0.4);
                const vertical = Math.max(20, (ty - sy) * 0.4);
                return (
                  <g key={index} data-edge={edge.type}>
                    <path
                      d={
                        terminal
                          ? `M ${sx} ${sy} C ${sx} ${sy + vertical}, ${tx} ${ty - vertical}, ${tx} ${ty}`
                          : `M ${sx} ${sy} C ${Math.min(width - 20, sx + bend)} ${sy}, ${Math.max(10, tx - bend)} ${ty}, ${tx} ${ty}`
                      }
                    />
                    <circle cx={tx} cy={ty} r={3} />
                    <text x={(sx + tx) / 2} y={(sy + ty) / 2 - 8}>
                      {edge.label}
                    </text>
                  </g>
                );
              })}
            </svg>
            {nodes.map((node) => {
              const issues = problems.filter((problem) =>
                node.path.every((part, index) => problem.path[index] === part),
              );
              return (
                <div
                  key={node.id}
                  className="studio-node"
                  title={`${node.title}\n${node.subtitle}`}
                  data-selected={node.id === selected}
                  data-error={issues.some(
                    (issue) => issue.severity === "error",
                  )}
                  style={{ left: node.x, top: node.y }}
                >
                  <button
                    className="studio-node-handle"
                    aria-label={`Move ${node.title}`}
                    title="Drag or use arrow keys"
                    onPointerDown={(event) => {
                      event.stopPropagation();
                      onSelect(node, false);
                      drag.current = {
                        id: node.id,
                        x: node.x,
                        y: node.y,
                        startX: event.clientX,
                        startY: event.clientY,
                      };
                      event.currentTarget.setPointerCapture(event.pointerId);
                    }}
                    onPointerMove={(event) => {
                      if (!drag.current || drag.current.id !== node.id) return;
                      move(
                        node.id,
                        drag.current.x +
                          (event.clientX - drag.current.startX) / zoom,
                        drag.current.y +
                          (event.clientY - drag.current.startY) / zoom,
                      );
                    }}
                    onPointerUp={() => {
                      drag.current = null;
                    }}
                    onPointerCancel={() => {
                      drag.current = null;
                    }}
                    onKeyDown={(event) => {
                      const vector = {
                        ArrowLeft: [-1, 0],
                        ArrowRight: [1, 0],
                        ArrowUp: [0, -1],
                        ArrowDown: [0, 1],
                      }[event.key];
                      if (!vector) return;
                      event.preventDefault();
                      move(
                        node.id,
                        node.x + vector[0]! * 20,
                        node.y + vector[1]! * 20,
                      );
                    }}
                  >
                    ⠿ <span>{node.type}</span>
                  </button>
                  <button
                    className="studio-node-select"
                    aria-pressed={node.id === selected}
                    onClick={() =>
                      connect && node.type === "stage"
                        ? onConnect(node)
                        : onSelect(node)
                    }
                  >
                    <strong>{node.title}</strong>
                    <span>{node.subtitle}</span>
                    {issues.length ? (
                      <small>
                        {issues.length}{" "}
                        {issues.some((issue) => issue.severity === "error")
                          ? "error(s)"
                          : "warning(s)"}
                      </small>
                    ) : null}
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      </div>
      <details className="studio-edge-list">
        <summary>Connections ({graph.edges.length})</summary>
        <ul>
          {graph.edges.map((edge, index) => (
            <li key={index}>
              {nodes.find((node) => node.id === edge.from)?.title} →{" "}
              {nodes.find((node) => node.id === edge.to)?.title}: {edge.label}
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
