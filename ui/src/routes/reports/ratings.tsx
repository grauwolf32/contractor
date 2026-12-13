import { Icon, type IconName } from "../../app/icon";
import { count, type Totals } from "./summary";
export function Mark({ icon, tone }: { icon: IconName; tone: string }) {
  return (
    <span className={"rp-mark " + tone}>
      <Icon name={icon} size={16} />
    </span>
  );
}
function RatingBar({ t, mini = false }: { t: Totals; mini?: boolean }) {
  return (
    <div
      className={"rp-bar" + (mini ? " mini" : "")}
      role="img"
      aria-label={t.severity
        .map((s) => s.label + " " + count(s.count, t))
        .join(", ")}
    >
      {t.severity
        .filter((s) => s.count)
        .map((s) => (
          <i
            key={s.label}
            data-level={s.label}
            title={s.label + " · " + count(s.count, t)}
            style={{ flex: s.count }}
          />
        ))}
    </div>
  );
}
export function Ratings({ t }: { t: Totals }) {
  return (
    <div className="rp-ratings">
      <div className="rp-flex">
        <h3>Confirmed severity</h3>
        <span className="rp-source">Analyst ratings</span>
      </div>
      <RatingBar t={t} />
      <div className="rp-legend">
        {t.severity.map((s) => (
          <span key={s.label}>
            <i data-level={s.label} />
            {s.label}
            <b>{count(s.count, t)}</b>
          </span>
        ))}
      </div>
    </div>
  );
}
export function Numbers({ t }: { t: Totals }) {
  return (
    <>
      <span className="rp-value" data-label="Review">
        <b className={t.pending ? "amber" : ""}>
          {count(t.pending, t, "pending")}
        </b>
      </span>
      <span className="rp-value" data-label="Confirmed">
        <b>{count(t.confirmed, t)}</b>
        {t.confirmed > 0 && <RatingBar t={t} mini />}
      </span>
      <span className="rp-value" data-label="Gaps">
        <b className={t.gaps ? "violet" : ""}>{count(t.gaps, t, "gaps")}</b>
      </span>
    </>
  );
}
