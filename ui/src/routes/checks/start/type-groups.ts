import type { IconName } from "../../../app/icon";
import type { ReadinessGroup, RowView } from "./use-start-check";

export const COMPACT_GROUP_SIZE = 6;

export const GROUP_TITLES: Readonly<Record<ReadinessGroup, string>> = {
  ready: "Ready with your materials",
  missing: "Needs more materials",
  unavailable: "Can't run on this server",
  unknown: "All check types",
};

const topics = {
  ready: [GROUP_TITLES.ready, "goal"],
  project: ["Project structure", "projects"],
  api: ["API", "api"],
  standards: ["Standards", "checks"],
  checklist: ["Checklists", "checklist"],
  research: ["Research", "bulb"],
  source: ["Source code", "source"],
  documents: ["Documents", "docs"],
  other: ["Other checks", "layers"],
  unavailable: [GROUP_TITLES.unavailable, "warning"],
} as const satisfies Record<string, [string, IconName]>;

type Topic = keyof typeof topics;

function topicOf(row: RowView): Topic {
  if (row.presentation.topic) return row.presentation.topic;
  // Custom names are opaque. Group by the published input roles only.
  const inputs = row.family.preferred.inputs;
  if (inputs.checklist) return "checklist";
  if (inputs.openapi || inputs.spec) return "api";
  if (inputs.source || inputs.sources) return "source";
  if (inputs.context || inputs.documents) return "documents";
  return "other";
}

interface TypeGroup {
  key: string;
  topic: Topic;
  title: string;
  icon: IconName;
  members: RowView[];
}

export function searchTypes(rows: readonly RowView[], query: string) {
  const terms = query.toLowerCase().split(/\s+/);
  return rows.filter((row) => {
    const text = [
      row.family.name,
      row.presentation.label,
      row.presentation.description,
      topics[topicOf(row)][0],
      ...row.outputs,
      ...row.uses,
    ]
      .join(" ")
      .toLowerCase();
    return terms.every((term) => text.includes(term));
  });
}

/** Preserve readiness ordering and partition each family exactly once. */
export function groupTypes(rows: readonly RowView[]) {
  const byState = new Map<ReadinessGroup, Map<Topic, TypeGroup>>();
  // A large ready set needs the same navigation as the rest of the catalog.
  const compactReady =
    rows.filter((row) => row.group === "ready").length <= COMPACT_GROUP_SIZE;
  for (const row of rows) {
    const state = row.group;
    const topic =
      state === "unavailable" || (state === "ready" && compactReady)
        ? state
        : topicOf(row);
    let groups = byState.get(state);
    if (!groups) {
      groups = new Map();
      byState.set(state, groups);
    }
    let group = groups.get(topic);
    if (!group) {
      const [title, icon] = topics[topic];
      group = { key: state + "-" + topic, topic, title, icon, members: [] };
      groups.set(topic, group);
    }
    group.members.push(row);
  }
  return Array.from(byState, ([state, groups]) => ({
    state,
    groups: [...groups.values()],
    splitReady: state === "ready" && !compactReady,
  }));
}
