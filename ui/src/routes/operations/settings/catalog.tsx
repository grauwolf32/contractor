import { useId, useRef, useState } from "react";
import { Link } from "react-router";
import { schedulerLimitBounds } from "../../../api/operations";
import { Icon } from "../../../app/icon";
import { formatNumber } from "../../../app/format";
import { Button, IconButton, FilterChips, useShortcuts } from "../../../ui";
import type { Models, ModelOption } from "./selection";
import type { Scheduling, LimitRow } from "./scheduling";

const compact = new Intl.NumberFormat("en-US", {
  notation: "compact",
  maximumFractionDigits: 1,
});

function Occupancy({ row }: { row: LimitRow }) {
  const { used, saved, full, blocked, fact } = row;
  if (used === undefined)
    return (
      <span className="mp-missing">
        —{" "}
        <span className="ui-visually-hidden">
          No observation. Saved limit {saved}
        </span>
      </span>
    );
  const draining = used > saved;
  return (
    <div className="mp-use" data-full={full}>
      <div className="mp-meter">
        <span className="ui-visually-hidden">
          {fact} · {used} of {saved}
          {draining ? " · Draining" : null}
        </span>
        <span className="mp-bar" aria-hidden="true">
          {saved <= 12 ? (
            Array.from({ length: saved }, (_, k) => (
              <i key={k} data-used={k < used} />
            ))
          ) : (
            <i>
              <span
                style={{ width: Math.min(100, (100 * used) / saved) + "%" }}
              />
            </i>
          )}
        </span>
        <span aria-hidden="true">
          <b>{used}</b> / {saved}
        </span>
      </div>
      {draining && (
        <span className="mp-warn" aria-hidden="true">
          <Icon name="clock" size={13} />
          Draining
        </span>
      )}
      {blocked && (
        <Link
          className="mp-warn"
          to={"/runs/" + encodeURIComponent(blocked)}
          title={"Last blocked run · " + blocked}
          aria-label={blocked}
        >
          <Icon name="hourglass" size={13} />
          Run waiting
        </Link>
      )}
    </div>
  );
}

function LimitInput({
  row,
  schedule,
}: {
  row: LimitRow;
  schedule: Scheduling;
}) {
  const hint = useId(),
    error = useId();
  const { name, value, label, minimum, maximum } = row;
  const write = (next: string) => schedule.update([name], next);
  const adjust = (by: number) =>
    write(
      String(
        Math.min(maximum, Math.max(minimum, (Number(value) || minimum) + by)),
      ),
    );
  return (
    <div className="mp-limit">
      <div className="mp-step">
        <Button
          size="sm"
          variant="ghost"
          aria-label={"Decrease " + label.toLowerCase()}
          disabled={schedule.locked || Number(value) <= minimum}
          onClick={() => adjust(-1)}
        >
          −
        </Button>
        <input
          type="number"
          aria-label={label}
          aria-describedby={row.error ? hint + " " + error : hint}
          aria-invalid={!!row.error}
          name={name}
          inputMode="numeric"
          min={minimum}
          max={maximum}
          step={1}
          required
          disabled={schedule.locked}
          value={value}
          onChange={(e) => write(e.target.value)}
        />
        <Button
          size="sm"
          variant="ghost"
          aria-label={"Increase " + label.toLowerCase()}
          disabled={schedule.locked || Number(value) >= maximum}
          onClick={() => adjust(1)}
        >
          <Icon name="plus" size={15} />
        </Button>
      </div>
      <span id={hint} className="ui-visually-hidden">
        {row.hint} A whole number from {minimum} through {maximum}. Saved limit{" "}
        {row.saved}.
      </span>
      {row.error ? (
        <span id={error} className="mp-error" role="alert">
          {row.error}
        </span>
      ) : (
        row.changed && (
          <span className="mp-delta">
            {row.saved} → {value}
            {row.drain ? " · Will drain" : null}
          </span>
        )
      )}
    </div>
  );
}

type Item = {
  id: string;
  model: ModelOption | undefined;
  limit: LimitRow | undefined;
};
type Editors = { models: Models; schedule: Scheduling };
type Pick = { ids: Set<string>; toggle: (ids: string[], add: boolean) => void };
function CatalogRow({
  item,
  models,
  schedule,
  pick,
}: { item: Item; pick: Pick | undefined } & Editors) {
  const [open, setOpen] = useState(false);
  const { model, limit, id } = item;
  const tool = limit?.pool === "tool";
  const name = limit?.fact ?? id;
  const current = models.value;
  const picked = current?.defaultModel === id;
  const allowed =
    current && models.compatible({ ...current, defaultModel: id });
  const label = (
    <span className="mp-name">
      <strong>{name}</strong>
      {picked ? (
        <span className="mp-tag">
          {id === models.original?.defaultModel ? "Default" : "New default"}
        </span>
      ) : model && !allowed ? (
        <span className="mp-tag" data-muted>
          Roles only
        </span>
      ) : null}
      {model &&
        models.roleLabels(id).map((role) => (
          <span className="mp-tag" data-muted key={role}>
            {role}
          </span>
        ))}
    </span>
  );
  const description = useId();
  const capacity = model
    ? formatNumber(model.contextWindowTokens) +
      " context tokens · " +
      formatNumber(model.maxOutputTokens) +
      " max output tokens"
    : undefined;
  return (
    <div
      className="mp-entry"
      data-tool={tool}
      data-active={pick ? pick.ids.has(id) : picked}
      data-edited={limit?.changed}
    >
      <div className="mp-grid mp-row">
        {pick ? (
          <label className="mp-pick">
            <input
              type="checkbox"
              checked={pick.ids.has(id)}
              aria-label={"Select " + id}
              onChange={(e) => pick.toggle([id], e.target.checked)}
            />
            {label}
          </label>
        ) : model && current ? (
          <label
            className="mp-pick"
            title={
              allowed
                ? "Use as server default"
                : "Assign compatible role overrides first"
            }
          >
            <input
              type="radio"
              name="defaultModel"
              aria-label={"Default model " + id}
              aria-describedby={description}
              value={id}
              disabled={!allowed || models.locked}
              checked={picked}
              onChange={() => models.change({ ...current, defaultModel: id })}
            />
            {label}
          </label>
        ) : (
          <div className="mp-pick">
            <Icon name={tool ? "tool" : "layers"} size={17} />
            {label}
          </div>
        )}
        <div className="mp-capacity" title={capacity}>
          {model ? (
            <>
              <span>Context / output </span>
              {compact.format(model.contextWindowTokens)} /{" "}
              {compact.format(model.maxOutputTokens)}
            </>
          ) : tool ? (
            "Tool runs"
          ) : (
            "—"
          )}
        </div>
        <span id={description} className="ui-visually-hidden">
          {capacity}
        </span>
        <div className="mp-usage">
          {limit ? <Occupancy row={limit} /> : "—"}
        </div>
        {limit ? (
          <LimitInput row={limit} schedule={schedule} />
        ) : (
          <span className="mp-limit">Unavailable</span>
        )}
        <IconButton
          label={"Details for " + name}
          variant="ghost"
          size="sm"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          icon={<Icon name={open ? "chevron-up" : "chevron-down"} size={16} />}
        />
      </div>
      {open && (
        <div className="mp-detail">
          {limit?.blocked && (
            <div>
              <span>Last blocked run</span>
              <Link to={"/runs/" + encodeURIComponent(limit.blocked)}>
                {limit.blocked}
              </Link>
            </div>
          )}
          {model ? (
            <>
              <div>
                <span>Upstream model</span>
                {model.upstreamModel}
              </div>
              <div>
                <span>Context / output</span>
                {capacity}
              </div>
              <div>
                <span>Supported roles</span>
                {models.supported(model).join(", ")}
              </div>
            </>
          ) : (
            limit?.hint
          )}
          {limit && (
            <div>
              <span>Saved limit</span>
              {limit.saved}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function BulkControls({
  pick,
  visible,
  apply,
}: {
  pick: Pick;
  visible: string[];
  apply: (value: string) => void;
}) {
  const [value, setValue] = useState("");
  const { minimum, maximum } = schedulerLimitBounds("modelLimits");
  const count = visible.filter((id) => pick.ids.has(id)).length;
  const hidden = pick.ids.size - count;
  const valid =
    /^[0-9]+$/.test(value) &&
    Number(value) >= minimum &&
    Number(value) <= maximum;
  return (
    <div className="mp-bulk">
      <label>
        <input
          type="checkbox"
          ref={(el) => {
            if (el) el.indeterminate = count > 0 && count < visible.length;
          }}
          checked={count > 0 && count === visible.length}
          disabled={!visible.length}
          onChange={(e) => pick.toggle(visible, e.target.checked)}
        />
        Select visible
      </label>
      <span>
        {pick.ids.size} selected{hidden > 0 ? " · " + hidden + " hidden" : ""}
      </span>
      <div>
        <label>
          Limit{" "}
          <input
            type="number"
            min={minimum}
            max={maximum}
            inputMode="numeric"
            placeholder={minimum + "–" + maximum}
            aria-label="Selected model limit"
            aria-invalid={value !== "" && !valid}
            value={value}
            onChange={(e) => setValue(e.target.value)}
          />
        </label>
        <Button
          size="sm"
          variant="primary"
          disabled={!valid || !pick.ids.size}
          onClick={() => apply(value)}
        >
          Apply to {pick.ids.size}
        </Button>
      </div>
      {value && !valid && (
        <span className="mp-error" role="alert">
          Enter a whole number from {minimum} through {maximum}.
        </span>
      )}
    </div>
  );
}

export function ModelCatalog({
  models,
  schedule,
}: {
  models: Models;
  schedule: Scheduling;
}) {
  const [search, setSearch] = useState("");
  const searchInput = useRef<HTMLInputElement>(null);
  const [filter, setFilter] = useState("all");
  const [picked, setPicked] = useState<Set<string>>();
  const named = schedule.limits.filter((r) => r.pool === "model");
  const tool = schedule.limits.find((r) => r.pool === "tool");
  const common = named[0]?.name === "*";
  // The list remains usable on a failed sibling read. Join only exact catalogs.
  const mismatch =
    !!schedule.base &&
    !!models.options.length &&
    (schedule.base.resource.catalogDigest !==
      models.base?.resource.catalogDigest ||
      named.length !== models.options.length ||
      named.some((r) => !models.options.some((m) => m.id === r.name)));
  const items: Item[] =
    models.options.length && !mismatch
      ? models.options.map((model) => ({
          model,
          id: model.id,
          limit: named.find((l) => l.name === model.id),
        }))
      : named.map((limit) => ({ limit, id: limit.name, model: undefined }));
  const canBulk = !common && named.length > 1 && !schedule.locked;
  const pick: Pick | undefined =
    picked && canBulk
      ? {
          ids: picked,
          toggle: (ids, add) => {
            const next = new Set(picked);
            for (const id of ids) {
              if (add) next.add(id);
              else next.delete(id);
            }
            setPicked(next);
          },
        }
      : undefined;
  const query = search.trim().toLowerCase();
  const edited = schedule.limits.filter((l) => l.changed).length;
  // An option that disappears must not turn itself back on with the next edit.
  if (
    (filter === "full" && !schedule.sample) ||
    (filter === "edited" && !edited)
  )
    setFilter("all");
  if (picked && !canBulk) setPicked(undefined);
  const visible = items.filter(
    ({ id, limit, model }) =>
      (filter === "all" ||
        (filter === "full" ? limit?.full : limit?.changed)) &&
      (!query ||
        id.toLowerCase().includes(query) ||
        model?.upstreamModel.toLowerCase().includes(query)),
  );
  const showTool =
    tool &&
    !pick &&
    !query &&
    (filter === "all" || (filter === "edited" && tool.changed));
  useShortcuts(
    { "/": () => searchInput.current?.focus() },
    { enabled: !common },
  );
  function clear() {
    setFilter("all");
    setSearch("");
  }
  return (
    <>
      {mismatch && (
        <p role="alert" className="notice notice-warning">
          The model catalog and scheduling limits differ. Reload saved values to
          compare them.
        </p>
      )}
      <div
        className="mp-list"
        role="region"
        aria-label={schedule.sample ? "Observed usage" : "Model limits"}
      >
        <div className="mp-columns">
          {!common && (
            <div className="mp-toolbar" data-usage={!!schedule.sample}>
              <label className="mp-search">
                <Icon name="search" size={16} />
                <input
                  ref={searchInput}
                  type="search"
                  aria-label="Find a model"
                  placeholder="Find a model"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
                <kbd>/</kbd>
              </label>
              <FilterChips
                label="Filter models"
                value={filter}
                onChange={setFilter}
                options={[
                  { value: "all", label: "All", count: items.length },
                  ...(schedule.sample
                    ? [
                        {
                          value: "full",
                          label: "At capacity",
                          count: named.filter((l) => l.full).length,
                        },
                      ]
                    : []),
                  ...(edited
                    ? [{ value: "edited", label: "Edited", count: edited }]
                    : []),
                ]}
              />
              {canBulk && (
                <Button
                  size="sm"
                  icon={<Icon name={pick ? "close" : "checklist"} size={16} />}
                  onClick={() => setPicked(pick ? undefined : new Set())}
                >
                  {pick ? "Exit selection" : "Set multiple"}
                </Button>
              )}
            </div>
          )}
          {pick && (
            <BulkControls
              pick={pick}
              visible={visible.map((m) => m.id)}
              apply={(v) => {
                schedule.update([...pick.ids], v);
                setPicked(undefined);
                clear();
              }}
            />
          )}
          <div className="mp-grid mp-labels">
            <span>
              {common ? "Work" : "Model"}
              {pick
                ? " · select models"
                : !mismatch && models.options.length
                  ? " · select default"
                  : ""}
            </span>
            <span>Context / Output</span>
            <span>In use / Saved limit</span>
            <span>Parallel limit</span>
            <span />
          </div>
        </div>
        {visible.map((item) => (
          <CatalogRow
            key={item.id}
            item={item}
            models={models}
            schedule={schedule}
            pick={pick}
          />
        ))}
        {!visible.length && !showTool && (
          <div className="mp-empty">
            No models match these filters.{" "}
            <Button variant="link" onClick={clear}>
              Clear filters
            </Button>
          </div>
        )}
        {showTool && (
          <CatalogRow
            key={tool.name}
            item={{ id: tool.name, limit: tool, model: undefined }}
            models={models}
            schedule={schedule}
            pick={undefined}
          />
        )}
      </div>
    </>
  );
}
