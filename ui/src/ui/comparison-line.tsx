/** Align a reference series with the centres of equally spaced bars. */
export function ComparisonLine({
  className,
  percentages,
}: {
  className: string;
  percentages: (number | null)[];
}) {
  return (
    <svg
      className={className}
      viewBox="0 0 1000 200"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      {percentages
        .map((value, i) =>
          value === null
            ? ""
            : ((i + 0.5) * 1000) / percentages.length + "," + (200 - 2 * value),
        )
        .join(" ")
        .split(/  +/)
        .filter(Boolean)
        .map((points) => (
          <polyline
            key={points}
            points={points}
            fill="none"
            stroke="currentColor"
            strokeDasharray="4 4"
            strokeWidth="1.6"
            vectorEffect="non-scaling-stroke"
          />
        ))}
    </svg>
  );
}
