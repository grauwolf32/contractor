import { useId } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import {
  bindingLabel,
  namedFiles,
  operationFor,
  operations,
  type Operation,
  type Slot,
} from "../../api/operation-catalog";
import { plural } from "../../app/format";
import { Icon } from "../../app/icon";
import { Button, EmptyState, FilterChips } from "../../ui";
import {
  LibraryBrowser,
  LibraryDetailHeading,
  LibraryInventory,
  LibraryTag,
} from "./browser";
import { useLibraryBrowser } from "./browser-state";
import { LibrarySearch, LibrarySectionHeader } from "./library-parts";
import { SERVER_OPERATIONS, operationPath } from "./navigation";
import "./server-operations.css";

const groups = [...new Set(operations.map((op) => op.group))];
const filters = [
  { value: "all", label: "All" },
  { value: "project", label: "Project required" },
  { value: "write", label: "Direct writes" },
] as const;

function matches(op: Operation, term: string) {
  if (!term) return true;
  return [
    op.ref,
    op.title,
    op.group,
    op.purpose,
    ...[...op.inputs.flat(), ...op.arguments, ...op.outputs].map((s) => s.name),
  ].some((field) => field.toLowerCase().includes(term));
}

function Slots({ slots }: { slots: Slot[] }) {
  if (!slots.length)
    return <p className="library-empty-contract">None declared.</p>;
  return slots.map((slot) => (
    <div key={slot.name} className="library-contract-row">
      <Icon name={slot.name === "*" ? "layers" : "docs"} />
      <div>
        <strong>{slot.name === "*" ? namedFiles(slots) : slot.name}</strong>
        {slot.types && <small>{slot.types.join(" · ")}</small>}
      </div>
      {slot.name !== "*" && (
        <LibraryTag tone={slot.required ? "blue" : undefined}>
          {slot.required ? "Required" : "Optional"}
        </LibraryTag>
      )}
    </div>
  ));
}

function OperationDetail({
  op,
  search,
  state,
}: {
  op: Operation;
  search: string;
  state: unknown;
}) {
  const [name, version] = op.ref.split("@");
  const versions = operations.filter((o) => o.ref.startsWith(name + "@"));
  const alternatives = op.inputs.length > 1;
  return (
    <article
      className="library-design-detail library-operation"
      aria-label={op.ref}
    >
      <LibraryDetailHeading
        kind={op.group}
        selector={op.ref}
        identityLabel="Server operation"
        title={op.title}
        description={op.purpose}
        icon="operations"
        tone={op.write ? "amber" : "green"}
        version={
          versions.length === 1 ? (
            <span>Version {version}</span>
          ) : (
            <nav className="operation-versions" aria-label="Operation versions">
              {versions.map((v) => (
                <Link
                  aria-current={v === op ? "page" : undefined}
                  key={v.ref}
                  state={state}
                  to={operationPath(v.ref) + search}
                >
                  v{v.ref.split("@")[1]}
                </Link>
              ))}
            </nav>
          )
        }
        meta={
          <LibraryTag tone={op.project ? "blue" : undefined}>
            {op.project ? "Project required" : "No project required"}
          </LibraryTag>
        }
      />
      <div className="library-detail-main">
        <div className="library-contract-pair">
          <section className="library-contract-panel" aria-label="Inputs">
            <header>
              <h3>
                <Icon name="upload" />
                Inputs
              </h3>
              <span>
                {alternatives
                  ? "Choose one of " + plural(op.inputs.length, "alternative")
                  : plural(op.inputs[0]?.length ?? 0, "slot")}
              </span>
            </header>
            {op.inputs.map((slots, index) => (
              <div key={index}>
                {alternatives && (
                  <h4 className="operation-option">Option {index + 1}</h4>
                )}
                <Slots slots={slots} />
              </div>
            ))}
          </section>
          <section
            className="library-contract-panel"
            data-output="true"
            aria-label="Results"
          >
            <header>
              <h3>
                <Icon name="download" />
                Results
              </h3>
              <span>{plural(op.outputs.length, "slot")}</span>
            </header>
            <Slots slots={op.outputs} />
          </section>
        </div>
        {op.arguments.length > 0 && (
          <section className="library-contract-panel" aria-label="Arguments">
            <header>
              <h3>
                <Icon name="binding" />
                Arguments
              </h3>
              <span>{bindingLabel(op)}</span>
            </header>
            <div className="operation-arguments">
              <Slots slots={op.arguments} />
            </div>
          </section>
        )}
        <section
          className="operation-impact"
          aria-label="Project changes"
          data-write={!!op.write}
        >
          <Icon name={op.write ? "warning" : "projects"} />
          <div>
            <h3>{op.write ? "Direct write" : "No direct write"}</h3>
            <p>
              {op.write || "Publishing workflow outputs is a separate step."}
            </p>
            {op.conflict && (
              <p>
                <strong>On conflict</strong> ·{" "}
                {op.conflict === "report"
                  ? "A report is produced."
                  : "The operation fails."}
              </p>
            )}
          </div>
        </section>
        <p className="operation-origin">
          <Icon name="info" size={15} /> From the Node Studio catalog bundled
          with this UI. The server validates support when you publish a
          workflow.
        </p>
      </div>
    </article>
  );
}

export function ServerOperationsRoute() {
  const heading = useId();
  const { name, version } = useParams();
  const browser = useLibraryBrowser(SERVER_OPERATIONS);
  const [params, setParams] = useSearchParams();
  const query = params.get("q") ?? "";
  const term = query.trim().toLowerCase();
  const group = groups.find((g) => g === params.get("group")) ?? "";
  const mode =
    filters.find(({ value }) => value === params.get("scope"))?.value ?? "all";
  function change(key: string, value: string) {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true, state: browser.location.state });
  }
  const shown = operations.filter(
    (op) =>
      (!group || op.group === group) &&
      (mode === "all" || (mode === "project" ? op.project : !!op.write)) &&
      matches(op, term),
  );
  const selected =
    name === undefined
      ? shown[0]
      : version
        ? operationFor(name + "@" + version)
        : undefined;
  return (
    <LibraryBrowser
      base={SERVER_OPERATIONS}
      title="Operations"
      selected={name !== undefined}
      list={
        <div className="library-inventory">
          <LibrarySectionHeader
            id={heading}
            title="Operations"
            description="Workflow steps that run on the server."
            actions={
              <span className="library-count-pill" aria-live="polite">
                {shown.length} / {operations.length}
              </span>
            }
          />
          <LibrarySearch
            label="Search operations"
            placeholder="Search by name, purpose or slot…"
            value={query}
            onChange={(v) => {
              if (v.length <= 200) change("q", v);
            }}
          />
          <label className="library-material-filter">
            Group
            <select
              className="ui-control"
              data-size="sm"
              value={group}
              onChange={(e) => change("group", e.target.value)}
            >
              <option value="">All groups</option>
              {groups.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
          </label>
          <FilterChips
            options={filters}
            label="Project effects"
            value={mode}
            onChange={(v) => change("scope", v === "all" ? "" : v)}
          />
          {shown.length === 0 ? (
            <EmptyState title="No matching operations">
              <Button
                size="sm"
                onClick={() => {
                  const next = new URLSearchParams(params);
                  for (const key of ["q", "group", "scope"]) next.delete(key);
                  setParams(next, {
                    replace: true,
                    state: browser.location.state,
                  });
                }}
              >
                Clear filters
              </Button>
            </EmptyState>
          ) : (
            <LibraryInventory
              label="Server operation versions"
              state={browser.rowState}
              selected={selected?.ref}
              items={shown.map((op) => ({
                key: op.ref,
                to: operationPath(op.ref) + browser.search,
                title: op.title,
                description: op.purpose,
                kind: op.group,
                icon: "operations",
                tone: op.write ? "amber" : "green",
                meta: (
                  <>
                    <LibraryTag
                      tone={
                        op.write ? "amber" : op.project ? "blue" : undefined
                      }
                    >
                      {op.write
                        ? "Direct write"
                        : op.project
                          ? "Project required"
                          : "No project required"}
                    </LibraryTag>
                    <span>v{op.ref.split("@")[1]}</span>
                  </>
                ),
              }))}
            />
          )}
        </div>
      }
      detail={
        selected ? (
          <OperationDetail
            key={selected.ref}
            op={selected}
            search={browser.search}
            state={browser.rowState}
          />
        ) : name !== undefined ? (
          <EmptyState title="Operation unavailable">
            <p>
              <code>{version ? name + "@" + version : name}</code> is not an
              exact reference in this catalog.
            </p>
            <Link to={browser.listPath} state={browser.backState}>
              Browse operations
            </Link>
          </EmptyState>
        ) : (
          <EmptyState title="Choose a server operation">
            Its inputs, results and project changes will appear here.
          </EmptyState>
        )
      }
    />
  );
}
