import { useState, useEffect } from "react";
import { formatTimestamp } from "./format";
import "./answer-deadline.css";

// Local time guides priority. Only the server can close a question.
export function AnswerDeadline({
  expiresAt,
  full = false,
}: {
  expiresAt: string;
  full?: boolean;
}) {
  const [now, setNow] = useState(Date.now);
  const remaining = Date.parse(expiresAt) - now;
  useEffect(() => {
    if (!Number.isFinite(remaining) || remaining <= 0) return;
    const timer = window.setTimeout(
      () => setNow(Date.now()),
      Math.min(remaining, 30_000),
    );
    return () => window.clearTimeout(timer);
  }, [remaining]);
  if (!Number.isFinite(remaining)) return null;
  const minutes = Math.ceil(remaining / 60_000);
  const label =
    minutes <= 0
      ? "Deadline reached"
      : minutes < 60
        ? `${minutes} min left`
        : `${Math.floor(minutes / 60)}h ${minutes % 60}m left`;
  const absolute = formatTimestamp(expiresAt);
  return (
    <time className="answer-deadline" dateTime={expiresAt} title={absolute}>
      {full && <>Reply by {absolute} · </>}
      <span data-urgent={minutes <= 5 || undefined}>{label}</span>
    </time>
  );
}
