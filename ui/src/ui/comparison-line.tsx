/** Align a reference series with the centres of equally spaced bars. */
export function ComparisonLine({
  className,
  percentages,
}: {
  className: string;
  percentages: number[];
}) {
  return (
    <svg
      className={className}
      viewBox="0 0 1000 200"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <polyline
        points={percentages
          .map(
            (value, i) =>
              ((i + 0.5) * 1000) / percentages.length + "," + (200 - 2 * value),
          )
          .join(" ")}
        fill="none"
        stroke="currentColor"
        strokeDasharray="4 4"
        strokeWidth="1.6"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}
