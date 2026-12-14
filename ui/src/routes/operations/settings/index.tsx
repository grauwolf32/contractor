import "./settings.css";
import type { ReactNode } from "react";
import { useSession } from "../../../auth/session";
import { Icon } from "../../../app/icon";
import { AppearanceSettings } from "../../settings/appearance";
import { GitKeySettings } from "../../settings/git-key";
import { ExecutionSettings } from "./execution";

function SettingsDirectory({ scheduler }: { scheduler: boolean }) {
  return (
    <nav className="ops-settings-directory" aria-label="Settings on this page">
      {scheduler ? (
        <>
          <a href="#model-selection">
            <Icon name="library" size={14} /> Models
          </a>
          <a href="#workflow-scheduling">
            <Icon name="runs" size={14} /> Scheduling
          </a>
        </>
      ) : null}
      <a href="#repository-access">
        <Icon name="binding" size={14} /> Repository access
      </a>
      <a href="#appearance">
        <Icon name="settings" size={14} /> Appearance
      </a>
    </nav>
  );
}

function PersonalSettingsPage({ children }: { children: ReactNode }) {
  return (
    <section
      className="ops-page ops-settings-page"
      aria-labelledby="settings-heading"
    >
      <header className="ops-page-head">
        <div className="ops-page-heading">
          <h1 id="settings-heading" className="ops-page-title">
            Settings
          </h1>
          <p className="ops-page-lede">
            Manage the personal credential used by your private repository
            imports and choose the theme.
          </p>
        </div>
      </header>
      <div className="ops-page-body">{children}</div>
    </section>
  );
}

export function OperationsSettingsRoute() {
  const { session } = useSession();
  const canManageScheduler =
    session?.principal.capabilities.includes("operations") === true;
  // Under Operations the sections sit below the Settings heading (h2);
  // the personal page has only its h1 above them.
  const titleAs = canManageScheduler ? "h3" : "h2";
  const sections = (
    <div className="ops-settings">
      <SettingsDirectory scheduler={canManageScheduler} />
      <div className="ops-settings-columns">
        {canManageScheduler ? <ExecutionSettings /> : null}
        <div className="ops-settings-personal">
          <div className="ops-settings-group">
            <span>
              <Icon name="settings" size={16} /> Your workspace
            </span>
            <small>Personal</small>
          </div>
          <GitKeySettings titleAs={titleAs} />
          <AppearanceSettings titleAs={titleAs} />
        </div>
      </div>
    </div>
  );
  if (!canManageScheduler)
    return <PersonalSettingsPage>{sections}</PersonalSettingsPage>;
  return (
    <div className="ops-stack">
      <header className="ops-section-head">
        <div className="ops-section-heading">
          <h2 className="ops-section-title">Settings</h2>
        </div>
      </header>
      {sections}
    </div>
  );
}
