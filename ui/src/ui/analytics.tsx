import { type ReactNode, useState } from "react";
import { Icon, type IconName } from "../app/icon";
import { duration } from "./analytics-helpers";
export function Difference({
  current,
  previous,
}: {
  current: number | null;
  previous: number | null;
}) {
  if (current === null || previous === null) return <>—</>;
  const d = current - previous;
  return (
    <strong className={d > 0 ? "bad" : d < 0 ? "good" : "muted"}>
      {d > 0 ? "+" : d < 0 ? "−" : ""}
      {duration(Math.abs(d))}
    </strong>
  );
}
export function Metric({
  name,
  color,
  icon,
  value,
  children,
  onClick,
}: {
  name: string;
  color: string;
  icon: IconName;
  value: string;
  children: ReactNode;
  onClick: () => void;
}) {
  return (
    <button className="kpi" onClick={onClick}>
      <span className="k-label">
        <i className={"ic " + color}>
          <Icon name={icon} size={16} />
        </i>
        {name}
        <Icon name="chevron-right" size={13} />
      </span>
      <b>{value}</b>
      <small>{children}</small>
    </button>
  );
}
export function Coverage({
  title,
  extra,
  warn,
  children,
}: {
  title: string;
  extra: string;
  warn: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <div className={"pricing" + (warn ? " incomplete" : "")}>
        <button
          className="coverage"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          <Icon name={warn ? "alert" : "info"} size={15} />
          <span>{title}</span>
          <Icon name="chevron-down" size={14} />
        </button>
        <span>{extra}</span>
      </div>
      {open && (
        <section className="explain">
          <div>{children}</div>
        </section>
      )}
    </>
  );
}
export function Cell({
  label,
  children,
  style = "",
}: {
  label: string;
  children: ReactNode;
  style?: string;
}) {
  return (
    <span className={"cell " + style}>
      <span className="mobile-label">{label}</span>
      {children}
    </span>
  );
}
export function Stat({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}
