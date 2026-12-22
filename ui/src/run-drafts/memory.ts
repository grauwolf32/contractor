import type { ArtifactMetadata } from "../api/artifacts";
import type { RunMetadataLabelDraft } from "../api/run-metadata-labels";
import { canonicalMutationRequest } from "../mutations/idempotency";
import { RunDraftKeyring } from "./idempotency";
import { artifactOptionKey } from "./validation";

const MAX_RETAINED_RUN_DRAFTS = 16;

export interface RunDraftIdentity {
  workflowName: string;
  workflowVersion: string;
  projectId?: string;
}

export interface RepeatDraftNotice {
  code: string;
  severity: "warning" | "blocking";
  field?: string;
  message: string;
}

interface RepeatDraftContext {
  sourceRunId: string;
  notices: RepeatDraftNotice[];
  reviewed: boolean;
}

export interface SelectedMaterial {
  key: string;
  reviewed: boolean;
}
export interface RunDraftState {
  materialSets: Record<string, SelectedMaterial[]>;
  parameters: Record<string, string | undefined>;
  runtimeLabels: string[];
  metadataLabels: RunMetadataLabelDraft[];
  metadataLabelInput: string;
  artifactSelections: Record<string, string>;
  artifactSuggestions: Record<string, string>;
  artifactReviews: Record<string, string>;
  knownArtifacts: Record<string, ArtifactMetadata[]>;
  repeat?: RepeatDraftContext;
}

export interface RunDraftSummary extends RunDraftIdentity {
  key: string;
  updatedAt: string;
  ambiguousSubmission: boolean;
}

type Submission = "idle" | "pending" | "ambiguous" | "review";

export interface RunDraftEntry {
  readonly key: string;
  readonly generation: number;
  readonly identity: RunDraftIdentity;
  readonly keyring: RunDraftKeyring;
  state: RunDraftState;
  submission: Submission;
  activeConsumers: number;
  current: boolean;
  meaningful: boolean;
  updatedAt: string;
}

type RunDraftAcquisition =
  | { kind: "acquired"; entry: RunDraftEntry }
  | { kind: "capacity"; drafts: RunDraftSummary[] };

type RunDraftSeedResult =
  | { kind: "seeded"; entry: RunDraftEntry }
  | { kind: "conflict"; draft: RunDraftSummary }
  | { kind: "capacity"; drafts: RunDraftSummary[] };

function identityKey(identity: RunDraftIdentity): string {
  return JSON.stringify([
    identity.workflowName,
    identity.workflowVersion,
    identity.projectId ?? null,
  ]);
}

function meaningfulState(state: RunDraftState): RunDraftState {
  return { ...state, knownArtifacts: {} };
}

function sameState(left: RunDraftState, right: RunDraftState): boolean {
  return (
    canonicalMutationRequest(meaningfulState(left)) ===
    canonicalMutationRequest(meaningfulState(right))
  );
}

export function initialRunDraftState(
  artifactSelections: Readonly<Record<string, string>> = {},
  knownArtifacts: Readonly<Record<string, readonly ArtifactMetadata[]>> = {},
): RunDraftState {
  return {
    parameters: {},
    runtimeLabels: [],
    metadataLabels: [],
    metadataLabelInput: "",
    artifactSelections: { ...artifactSelections },
    materialSets: {},
    artifactSuggestions: { ...artifactSelections },
    artifactReviews: {},
    knownArtifacts: Object.fromEntries(
      Object.entries(knownArtifacts).map(([slot, metadata]) => [
        slot,
        structuredClone([...metadata]),
      ]),
    ),
  };
}

function cloneState(state: RunDraftState): RunDraftState {
  return structuredClone(state);
}

function summary(entry: RunDraftEntry): RunDraftSummary {
  return {
    key: entry.key,
    ...entry.identity,
    updatedAt: entry.updatedAt,
    ambiguousSubmission: entry.submission === "ambiguous",
  };
}

interface InternalRunDraftEntry extends RunDraftEntry {
  initialState: RunDraftState;
}

function mergeKnownArtifacts(
  retained: Readonly<Record<string, readonly ArtifactMetadata[]>>,
  incoming: Readonly<Record<string, readonly ArtifactMetadata[]>>,
): Record<string, ArtifactMetadata[]> {
  return Object.fromEntries(
    [...new Set([...Object.keys(retained), ...Object.keys(incoming)])].map(
      (slot) => [
        slot,
        Array.from(
          new Map(
            [...(retained[slot] ?? []), ...(incoming[slot] ?? [])].map(
              (metadata) => [artifactOptionKey(metadata.artifact), metadata],
            ),
          ).values(),
        ),
      ],
    ),
  );
}

function reconcileSuggestions(
  entry: InternalRunDraftEntry,
  incoming: RunDraftState,
): void {
  const state = cloneState(entry.state);
  if (state.repeat !== undefined) {
    // A repeat draft is based on exact source revisions selected by a prior
    // request. Project recommendations are only current-head suggestions and
    // must never replace those retained selections while the form mounts.
    state.knownArtifacts = mergeKnownArtifacts(
      state.knownArtifacts,
      incoming.knownArtifacts,
    );
    entry.state = state;
    return;
  }
  const slots = new Set([
    ...Object.keys(state.artifactSuggestions),
    ...Object.keys(incoming.artifactSuggestions),
  ]);
  for (const slot of slots) {
    const previousSuggestion = state.artifactSuggestions[slot];
    const nextSuggestion = incoming.artifactSuggestions[slot];
    if (previousSuggestion === nextSuggestion) continue;

    if (state.materialSets[slot] !== undefined) {
      for (const member of state.materialSets[slot])
        if (member.key === previousSuggestion) member.reviewed = false;
      continue;
    }
    const selected = state.artifactSelections[slot];
    const reviewed =
      selected !== undefined && state.artifactReviews[slot] === selected;
    if (selected === previousSuggestion) {
      if (!reviewed) {
        if (nextSuggestion === undefined) {
          delete state.artifactSelections[slot];
        } else {
          state.artifactSelections[slot] = nextSuggestion;
        }
      }
      delete state.artifactReviews[slot];
    }
  }
  state.artifactSuggestions = { ...incoming.artifactSuggestions };
  state.knownArtifacts = mergeKnownArtifacts(
    state.knownArtifacts,
    incoming.knownArtifacts,
  );
  entry.state = state;
  entry.initialState = cloneState(incoming);
  entry.meaningful =
    entry.submission !== "idle" ||
    entry.keyring.hasSubmission() ||
    !sameState(entry.state, entry.initialState);
}

export class RunDraftMemoryStore {
  readonly ownerId: string;
  readonly #entries = new Map<string, InternalRunDraftEntry>();
  #nextGeneration = 0;

  constructor(ownerId: string) {
    this.ownerId = ownerId;
  }

  acquire(
    identity: RunDraftIdentity,
    initialState: RunDraftState,
  ): RunDraftAcquisition {
    const key = identityKey(identity);
    const existing = this.#entries.get(key);
    if (existing !== undefined) {
      reconcileSuggestions(existing, initialState);
      return { kind: "acquired", entry: existing };
    }
    const retainedCount = Array.from(this.#entries.values()).filter(
      (entry) => entry.meaningful,
    ).length;
    if (retainedCount >= MAX_RETAINED_RUN_DRAFTS) {
      return { kind: "capacity", drafts: this.summaries() };
    }
    const now = new Date().toISOString();
    this.#nextGeneration += 1;
    const entry: InternalRunDraftEntry = {
      key,
      generation: this.#nextGeneration,
      identity: { ...identity },
      keyring: new RunDraftKeyring(),
      state: cloneState(initialState),
      initialState: cloneState(initialState),
      submission: "idle",
      activeConsumers: 0,
      current: true,
      meaningful: false,
      updatedAt: now,
    };
    this.#entries.set(key, entry);
    return { kind: "acquired", entry };
  }

  seed(identity: RunDraftIdentity, state: RunDraftState): RunDraftSeedResult {
    const key = identityKey(identity);
    const existing = this.#entries.get(key);
    if (existing !== undefined) {
      if (existing.meaningful || existing.activeConsumers > 0) {
        return { kind: "conflict", draft: summary(existing) };
      }
      this.discard(existing);
    }
    const acquisition = this.acquire(identity, state);
    if (acquisition.kind === "capacity") {
      return acquisition;
    }
    acquisition.entry.meaningful = true;
    acquisition.entry.updatedAt = new Date().toISOString();
    return { kind: "seeded", entry: acquisition.entry };
  }

  retain(entry: RunDraftEntry): void {
    if (!this.isCurrent(entry)) return;
    entry.activeConsumers += 1;
  }

  release(entry: RunDraftEntry): void {
    if (!this.isCurrent(entry)) return;
    entry.activeConsumers = Math.max(0, entry.activeConsumers - 1);
    queueMicrotask(() => {
      if (
        this.isCurrent(entry) &&
        entry.activeConsumers === 0 &&
        !entry.meaningful
      ) {
        this.#entries.delete(entry.key);
        entry.current = false;
      }
    });
  }

  replaceState(entry: RunDraftEntry, state: RunDraftState): boolean {
    const internal = this.#entries.get(entry.key);
    // A pending form is read-only even for selections started before submit.
    if (internal !== entry || !entry.current || entry.submission === "pending")
      return false;
    entry.state = cloneState(state);
    entry.meaningful =
      entry.submission !== "idle" ||
      entry.keyring.hasSubmission() ||
      !sameState(entry.state, internal.initialState);
    entry.updatedAt = new Date().toISOString();
    return true;
  }

  // A mutation can settle after a different instance of the form has mounted.
  readonly #listeners = new Set<() => void>();

  subscribe = (listener: () => void) => {
    this.#listeners.add(listener);
    return () => {
      this.#listeners.delete(listener);
    };
  };

  setSubmission(entry: RunDraftEntry, submission: Submission): boolean {
    const internal = this.#entries.get(entry.key);
    if (internal !== entry || !entry.current) return false;
    entry.submission = submission;
    entry.meaningful =
      submission !== "idle" ||
      entry.keyring.hasSubmission() ||
      !sameState(entry.state, internal.initialState);
    entry.updatedAt = new Date().toISOString();
    for (const listener of this.#listeners) listener();
    return true;
  }

  discard(entryOrKey: RunDraftEntry | string): void {
    const key = typeof entryOrKey === "string" ? entryOrKey : entryOrKey.key;
    const entry = this.#entries.get(key);
    if (entry === undefined) return;
    if (typeof entryOrKey !== "string" && entryOrKey !== entry) return;
    this.#entries.delete(key);
    entry.current = false;
  }

  isCurrent(entry: RunDraftEntry): boolean {
    return this.#entries.get(entry.key) === entry && entry.current;
  }

  summaries(): RunDraftSummary[] {
    return Array.from(this.#entries.values())
      .filter((entry) => entry.meaningful)
      .sort((left, right) => right.updatedAt.localeCompare(left.updatedAt))
      .map((entry) => summary(entry));
  }
}
