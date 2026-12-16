import { useId } from "react";

export function AssistantMark({ large = false }: { large?: boolean }) {
  const id = useId();
  return (
    <svg
      className={large ? "heroMark" : "mark"}
      viewBox="0 0 88 88"
      aria-hidden="true"
      fill="none"
    >
      <defs>
        <linearGradient id={id} x1="0" x2="1" y1=".9" y2=".1">
          <stop stopColor="var(--info)" />
          <stop offset=".5" stopColor="var(--chart-turquoise)" />
          <stop offset="1" stopColor="var(--violet)" />
        </linearGradient>
      </defs>
      {Array.from({ length: 22 }, (_, i) => (
        <ellipse
          key={i}
          cx="44"
          cy="44"
          rx={14 + i * 0.42}
          ry="36"
          transform={`rotate(${-43 + 6 * i} 44 44)`}
          stroke={`url(#${id})`}
          strokeWidth={large ? 1.12 : 1.75}
          opacity={0.48 + i * 0.02}
        />
      ))}
    </svg>
  );
}
