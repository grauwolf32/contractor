import { useId, useState } from "react";
import { Dialog, DialogHeader } from "../../app/dialog";
import { Icon, type IconName } from "../../app/icon";
import { Button } from "../../ui";
import { Brief } from "../check-outcome/view";
import "./portfolio.css";

export function PortfolioHeader({
  title: heading,
  subtitle,
  brief: build,
}: {
  title: string;
  subtitle: string;
  brief: (() => string) | undefined;
}) {
  const [brief, setBrief] = useState("");
  const title = useId(),
    copyId = useId();

  return (
    <>
      <header className="pf-top">
        <div>
          <h1>{heading}</h1>
          <p>{subtitle}</p>
        </div>
        {build && (
          <Button
            size="sm"
            icon={<Icon name="reports" size={15} />}
            onClick={() => setBrief(build())}
          >
            Team brief
          </Button>
        )}
      </header>
      {brief && (
        <Dialog
          className="ui-dialog ui-panel pf-dialog"
          labelledBy={title}
          onRequestClose={() => setBrief("")}
          dismissOnBackdrop
        >
          <DialogHeader
            id={title}
            title="Team brief"
            close={{ label: "Close brief", onClose: () => setBrief("") }}
          />
          <Brief text={brief} id={copyId} />
        </Dialog>
      )}
    </>
  );
}

export function Metric({
  icon,
  heading,
  caption,
  number,
  pressed,
  onClick,
  tone,
}: {
  icon: IconName;
  heading: string;
  caption: string;
  number: string;
  pressed: boolean;
  onClick: () => void;
  tone: string;
}) {
  return (
    <button
      type="button"
      className="pf-stat"
      aria-pressed={pressed}
      aria-label={
        heading + " " + (number === "—" ? "unknown" : number) + " · " + caption
      }
      onClick={onClick}
    >
      <span className="pf-stat-label">
        <span className={"pf-mark " + tone}>
          <Icon name={icon} size={17} />
        </span>
        {heading}
      </span>
      <b>{number}</b>
      <span>{caption}</span>
    </button>
  );
}
