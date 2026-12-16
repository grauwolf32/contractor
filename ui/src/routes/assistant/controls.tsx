import { Icon, type IconName } from "../../app/icon";
export type Panel =
  "tools" | "scope" | "attach" | "material" | "history" | "launch" | "project";
export type Show = (panel: Panel) => void;

export function Tool({
  icon,
  title,
  click,
  disabled = false,
  style = "ib",
}: {
  icon: IconName;
  title: string;
  click: () => void;
  disabled?: boolean;
  style?: string;
}) {
  return (
    <button
      type="button"
      className={style}
      title={title}
      aria-label={title}
      onClick={click}
      disabled={disabled}
    >
      <Icon name={icon} size={17} />
    </button>
  );
}
