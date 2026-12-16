import { useId, useState } from "react";
import {
  MODEL_ROLES,
  modelPolicyRole,
  followsWorker,
  type ModelSelectionValue,
} from "../../../api/model-selection";
import { labels, inheritedChoice, type Models } from "./selection";
import { formatNumber } from "../../../app/format";
import { Icon } from "../../../app/icon";
import { Dialog, DialogHeader } from "../../../app/dialog";
import { Button, Field } from "../../../ui";
export function Assignment({ models }: { models: Models }) {
  const [open, setOpen] = useState(false);
  const { value } = models;
  if (!value) return <p>No model catalog is configured for this server.</p>;
  const count = models.overrides.length;
  return (
    <div className="mp-assignment">
      <span className="mp-emblem">
        <Icon name="layers" size={22} />
      </span>
      <div className="mp-default">
        <span>Server default{models.dirty ? " · Draft" : ""}</span>
        <strong>{value.defaultModel}</strong>
      </div>
      <p>
        {count
          ? count +
            " custom " +
            (count === 1 ? "role" : "roles") +
            " · " +
            models.roleLabels().join(", ")
          : "All roles follow the default"}
      </p>
      <Button
        icon={<Icon name="workflow" size={16} />}
        disabled={models.locked}
        onClick={() => setOpen(true)}
      >
        Models by role <Icon name="chevron-right" size={14} />
      </Button>
      {open && (
        <RoleEditor
          models={models}
          initial={value}
          close={() => setOpen(false)}
        />
      )}
    </div>
  );
}

function RoleEditor({
  models,
  initial,
  close,
}: {
  models: Models;
  initial: ModelSelectionValue;
  close: () => void;
}) {
  const heading = useId();
  const [etag] = useState(models.base?.etag);
  const [roles, setRoles] = useState(initial.roles);
  const stale = models.stale || models.query.data?.etag !== etag;
  const preview = { ...initial, roles };
  const valid = models.compatible(preview);
  return (
    <Dialog
      className="ui-dialog ui-panel mp-dialog"
      labelledBy={heading}
      onRequestClose={close}
    >
      <DialogHeader
        id={heading}
        title="Models by role"
        close={{ label: "Close role editor", onClose: close }}
      />
      <p>Choose a model for each role or keep the inherited choice.</p>
      {MODEL_ROLES.map((role) => {
        const choice = roles[role];
        const fallback = followsWorker(role)
          ? (roles.worker ?? initial.defaultModel)
          : initial.defaultModel;
        const effective = models.options.find(
          (m) => m.id === (choice ?? fallback),
        );
        const options = models.options.filter(
          (m) => m.policies[modelPolicyRole(role)] !== undefined,
        );
        const inherit =
          followsWorker(role) || options.some((m) => m.id === fallback);
        return (
          <Field
            key={role}
            label={labels[role] + " model"}
            hint={
              effective && (
                <>
                  {choice
                    ? "Custom"
                    : followsWorker(role)
                      ? "Follows Worker"
                      : "Inherited"}{" "}
                  · {formatNumber(effective.contextWindowTokens)} context tokens
                  {role === "assistant" && (
                    <>
                      <br />
                      Applies to new messages. A model set in the project takes
                      priority.
                    </>
                  )}
                </>
              )
            }
          >
            {(control) => (
              <div className="mp-picker">
                <select
                  {...control}
                  title={choice ?? fallback}
                  disabled={stale}
                  value={choice ?? ""}
                  onChange={(event) => {
                    const next = { ...roles };
                    if (event.target.value) next[role] = event.target.value;
                    else delete next[role];
                    setRoles(next);
                  }}
                >
                  <option value="" disabled={!inherit}>
                    {inheritedChoice(role)} · {fallback}
                  </option>
                  {choice && !options.some((o) => o.id === choice) && (
                    <option value={choice} disabled>
                      {choice} (unavailable)
                    </option>
                  )}
                  {options.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id}
                    </option>
                  ))}
                </select>
                <Icon name="chevron-down" size={16} />
              </div>
            )}
          </Field>
        );
      })}
      {stale ? (
        <p role="alert">
          Saved choices changed. Close this editor and check the new selection.
        </p>
      ) : (
        !valid && <p role="alert">Choose a compatible model for each role.</p>
      )}
      <div className="ui-dialog-actions">
        <Button
          variant="ghost"
          disabled={stale || !models.compatible({ ...initial, roles: {} })}
          onClick={() => setRoles({})}
        >
          Reset roles
        </Button>
        <Button onClick={close}>Cancel</Button>
        <Button
          variant="primary"
          disabled={!valid || stale}
          onClick={() => {
            models.change(preview);
            close();
          }}
        >
          Apply
        </Button>
      </div>
    </Dialog>
  );
}
