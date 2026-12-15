import {
  initialChoices,
  usePreviousMaterials,
  type RepeatSetup,
} from "./reuse";
import {
  useProjectMaterials,
  type ProjectMaterials,
} from "../../../modules/checks/materials";
import { materialKey } from "../../artifacts/material-library-filter";
import { useSharedConfig } from "../../../config/shared-config";
import { isWebScanProfile } from "./web-scan-contract";
/**
 * State of the Start page: which check type is chosen (the `type` query
 * parameter, else the suggestion for the objective the page opened with,
 * else the first ready check type), the form, and what still keeps the
 * check from starting.
 */
import { useCallback, useMemo, useState } from "react";
import { useSearchParams } from "react-router";
import { auditLabels } from "../../../api/audit-labels";
import type { LabelEntry } from "../../../ui";

import type { ArtifactMetadata } from "../../../api/artifacts";
import type {
  AuditProfile,
  CreateAuditRequest,
  ExactArtifactRef,
} from "../../../api/audits";
import type { Project } from "../../../api/projects";
import {
  candidatesFor,
  declaredOutputs,
  formatList,
  inputLabel,
  inSentence,
  orderedInputs,
  presentCheckType,
  readinessOf,
  scopeFieldsUsed,
  type CheckTypeFamily,
  type CheckTypePresentation,
  type CheckTypeRow,
  type ProfileInput,
  type Readiness,
  type ScopeField,
} from "./check-types";
import {
  useCheckTypeCatalog,
  useProfileDetail,
  useProject,
  versionKey,
  type CheckTypeCatalog,
} from "./data";
import { useModelPreview } from "../../projects/model-preview";
import { useLaunch, type Launch } from "./launch";
import {
  createRequest,
  MAX_RUNTIME_LABELS,
  parseRuntimeLabels,
  type ParsedRuntimeLabels,
} from "./request";
import { suggestCheckTypes, type SuggestionResult } from "./suggestions";
import {
  DEFAULT_TIME_LIMIT,
  timeLimitSeconds,
  type TimeLimitState,
} from "./time-limit";
import { useWebScanDraft, type WebScanDraft } from "./web-scan-state";

export type ReadinessGroup = "ready" | "missing" | "unavailable" | "unknown";

export interface RowView {
  readonly key: string;
  readonly row: CheckTypeRow;
  /** The variant the row opens: the chosen one when selected. */
  readonly family: CheckTypeFamily;
  readonly presentation: CheckTypePresentation;
  /** Human-readable output roles from published metadata. */
  readonly outputs: readonly string[];
  readonly group: ReadinessGroup;
  /** What it takes: required inputs and a live target. */
  readonly uses: readonly string[];
  readonly href: string;
  readonly selected: boolean;
  readonly suggested: boolean;
}

export interface InputSlot {
  readonly name: string;
  readonly input: ProfileInput;
  readonly label: string;
  readonly formats: string;
  /** Current materials whose format matches. */
  readonly candidates: readonly ArtifactMetadata[];
  /** The chosen material's key, "" for none. */
  readonly selection: string;
  readonly selected: ArtifactMetadata | undefined;
  /** Chosen by the page: the only format match of a complete inventory. */
  readonly automatic: boolean;
  /** The user chose this slot's value (including clearing it). */
  readonly explicit: boolean;
}

interface Selection {
  readonly row: RowView;
  readonly family: CheckTypeFamily;
  /** The version the form submits (from the list). */
  readonly profile: AuditProfile;
  readonly presentation: CheckTypePresentation;
}

function hrefWith(
  params: URLSearchParams,
  changes: Readonly<Record<string, string | undefined>>,
): string {
  const next = new URLSearchParams(params);
  for (const [name, value] of Object.entries(changes)) {
    if (value === undefined) next.delete(name);
    else next.set(name, value);
  }
  const query = next.toString();
  return query === "" ? "/checks/new" : `/checks/new?${query}`;
}

function groupOf(readiness: Readiness | undefined): ReadinessGroup {
  return readiness === undefined
    ? "unknown"
    : readiness.state === "ready"
      ? "ready"
      : readiness.state;
}

/** The variant a row opens by default: the widest one the Server can run. */
function defaultVariant(row: CheckTypeRow): CheckTypeFamily {
  return row.primary;
}

function usesOf(profile: AuditProfile, needsLiveTarget: boolean): string[] {
  if (isWebScanProfile(profile))
    return ["Target URL", "Installed or custom Nuclei rules"];
  return [
    ...orderedInputs(profile)
      .filter(([, input]) => input.required)
      .map(([name]) => inputLabel(name)),
    ...(needsLiveTarget ? ["Live target"] : []),
  ];
}

const NO_CHOICES: Readonly<Record<string, string>> = {};

export interface StartCheck {
  readonly repeat: RepeatSetup | undefined;
  readonly previous: ReturnType<typeof usePreviousMaterials>;
  readonly restoreInputs: (latest: boolean) => void;
  readonly webScan: WebScanDraft | undefined;
  readonly parameterFields: readonly {
    name: string;
    required: boolean;
    value: string;
  }[];
  readonly setParameter: (name: string, value: string) => void;
  readonly labels: readonly LabelEntry[];
  readonly setLabels: (value: LabelEntry[]) => void;
  readonly labelError: string | undefined;
  readonly projectId: string;
  readonly project: Project | undefined;
  readonly href: (
    changes: Readonly<Record<string, string | undefined>>,
  ) => string;
  readonly catalog: CheckTypeCatalog;
  readonly materials: ProjectMaterials;
  /**
   * Check types and readiness can be listed. A failed refresh of the check
   * types keeps the ones read before listed.
   */
  readonly listReady: boolean;
  readonly rows: readonly RowView[];
  /**
   * The `type` parameter names no check type read so far; `partial` while
   * more pages of check types can be loaded.
   */
  readonly unknownType: { name: string; partial: boolean } | undefined;
  readonly selection: Selection | undefined;
  /** Whether the `type` parameter chose the selection. */
  readonly typeChosen: boolean;
  readonly detail: ReturnType<typeof useProfileDetail>;
  /** The exact version detail, once loaded. */
  readonly exact: AuditProfile | undefined;
  readonly readiness: Readiness | undefined;
  readonly objective: string;
  readonly setObjective: (value: string) => void;
  readonly suggestions: SuggestionResult;
  readonly isReady: (checkType: string) => boolean;
  readonly slots: readonly InputSlot[];
  readonly chooseMaterial: (input: string, value: string) => void;
  readonly setChecklistEditorOpen: (open: boolean) => void;
  readonly registerAuthoredMaterial: (
    input: string,
    material: ArtifactMetadata,
  ) => void;
  readonly scopeFields: ReadonlySet<ScopeField>;
  readonly target: string;
  readonly setTarget: (value: string) => void;
  readonly authorizationScope: string;
  readonly setAuthorizationScope: (value: string) => void;
  readonly runtimeLabels: string;
  readonly setRuntimeLabels: (value: string) => void;
  readonly parsedLabels: ParsedRuntimeLabels;
  readonly timeLimit: TimeLimitState;
  readonly setTimeLimit: (value: TimeLimitState) => void;
  readonly deadlineSeconds: number | undefined;
  readonly chooseVersion: (version: string) => void;
  /** The create request, when the form is complete. */
  readonly request: CreateAuditRequest | undefined;
  /** What keeps the form from making a create request ("Choose the …"). */
  readonly draftBlocker: string | undefined;
  /** What keeps "Save as draft" from running. */
  readonly saveBlocker: string | undefined;
  /** What keeps the check from starting. */
  readonly startBlocker: string | undefined;
  readonly preview: ReturnType<typeof useModelPreview>;
  readonly launch: Launch;
  readonly start: () => void;
  readonly saveDraft: () => void;
}

export function useStartCheck(
  projectId: string,
  initialObjective: string,
  repeat?: RepeatSetup,
  material?: ArtifactMetadata,
): StartCheck {
  const { limits } = useSharedConfig();
  const [params] = useSearchParams();
  const typeParam = repeat?.profile.ref.name ?? params.get("type") ?? undefined;
  const projectQuery = useProject(projectId);
  const project = projectQuery.data;
  const catalog = useCheckTypeCatalog(repeat?.profile);
  const remoteMaterials = useProjectMaterials(projectId);
  const previous = usePreviousMaterials(repeat, remoteMaterials.items);
  const [authored, setAuthored] = useState<{
    projectId: string;
    items: ArtifactMetadata[];
  }>({ projectId: "", items: [] });
  const authoredItems = authored.projectId === projectId ? authored.items : [];
  const materials = {
    ...remoteMaterials,
    items:
      remoteMaterials.items === undefined && authoredItems.length === 0
        ? undefined
        : [
            ...authoredItems,
            ...(remoteMaterials.items ?? []).filter(
              (item) =>
                !authoredItems.some(
                  (known) => materialKey(known) === materialKey(item),
                ),
            ),
          ],
  };

  const [checklistEditor, setChecklistEditor] = useState({
    context: "",
    open: false,
  });
  const [objective, setObjective] = useState(initialObjective);
  const [versions, setVersions] = useState<Readonly<Record<string, string>>>(
    {},
  );
  const [choices, setChoices] = useState<{
    contract: string;
    values: Readonly<Record<string, string>>;
  }>({ contract: "", values: NO_CHOICES });
  const [target, setTarget] = useState<string | undefined>(
    repeat?.audit.scope.target,
  );
  const [parameterDrafts, setParameterDrafts] = useState<
    Record<string, Record<string, string>>
  >(
    repeat
      ? {
          [`${projectId}:${versionKey(repeat.profile)}`]:
            repeat.audit.parameters ?? {},
        }
      : {},
  );
  const [authorizationScope, setAuthorizationScope] = useState(
    repeat?.audit.scope.authorizationScope ?? "",
  );
  const [runtimeLabels, setRuntimeLabels] = useState(
    repeat?.audit.runtimeLabels.join(", ") ?? "",
  );
  const [labels, setLabels] = useState<LabelEntry[]>(() =>
    Object.entries(repeat?.audit.labels ?? {}).map(([key, value]) => ({
      key,
      value,
    })),
  );
  const parsedAuditLabels = auditLabels(labels, limits);
  const [timeLimit, setTimeLimit] = useState<TimeLimitState>({
    choice: DEFAULT_TIME_LIMIT,
    hours: "24",
  });

  const hasLiveTarget = project?.httpTarget !== undefined;
  const materialItems = useMemo(() => {
    if (!materials.items) return undefined;
    const retained = material ? [material] : previous.items;
    return retained.length
      ? Array.from(
          new Map(
            [...materials.items, ...retained].map((item) => [
              materialKey(item),
              item,
            ]),
          ).values(),
        )
      : materials.items;
  }, [materials.items, material, previous.items]);

  // Readiness of every family's preferred version.
  const familyReadiness = useMemo(() => {
    const result = new Map<string, Readiness | undefined>();
    for (const family of catalog.families) {
      const detail = catalog.details.get(versionKey(family.preferred));
      result.set(
        family.name,
        materialItems === undefined
          ? undefined
          : readinessOf(family.preferred, {
              materials: materialItems,
              hasLiveTarget,
              needsLiveTarget:
                detail !== undefined && scopeFieldsUsed(detail).has("target"),
            }),
      );
    }
    return result;
  }, [catalog.families, catalog.details, materialItems, hasLiveTarget]);

  const isReady = useMemo(
    () => (checkType: string) =>
      familyReadiness.get(checkType)?.state === "ready",
    [familyReadiness],
  );
  const suggestions = useMemo(
    () => suggestCheckTypes(objective, isReady),
    [objective, isReady],
  );
  const opening = useMemo(
    () => suggestCheckTypes(initialObjective, isReady),
    [initialObjective, isReady],
  );

  const familyByName = useMemo(
    () => new Map(catalog.families.map((family) => [family.name, family])),
    [catalog.families],
  );
  const requested =
    typeParam === undefined ? undefined : familyByName.get(typeParam);

  // Rows with their readiness, before the selection is known.
  const baseRows = useMemo(
    () =>
      catalog.rows.map((row) => {
        const family = defaultVariant(row);
        const readiness = familyReadiness.get(family.name);
        const detail = catalog.details.get(versionKey(family.preferred));
        return {
          row,
          family,
          outputs: declaredOutputs(detail ?? family.preferred),
          group: groupOf(readiness),
          uses: usesOf(
            family.preferred,
            detail !== undefined && scopeFieldsUsed(detail).has("target"),
          ),
        };
      }),
    [catalog.rows, catalog.details, familyReadiness],
  );
  const groupOrder: readonly ReadinessGroup[] = [
    "ready",
    "missing",
    "unavailable",
    "unknown",
  ];
  const orderedBase = groupOrder.flatMap((group) =>
    baseRows.filter((row) => row.group === group),
  );
  const matchesOrigin = (profile: AuditProfile) =>
    !material ||
    orderedInputs(profile).some(
      ([, slot]) => candidatesFor(slot, [material]).length > 0,
    );
  const fallbackName = material
    ? (orderedBase.find((row) => matchesOrigin(row.family.preferred))?.family
        .name ?? orderedBase[0]?.family.name)
    : (opening.suggestion?.checkType ?? orderedBase[0]?.family.name);
  const selectedName = requested?.name ?? fallbackName;

  const rows: RowView[] = orderedBase
    .filter((base) => matchesOrigin(base.family.preferred))
    .map((base) => {
      const chosen = base.row.variants.find(
        (family) => family.name === selectedName,
      );
      const family = chosen ?? base.family;
      return {
        key: base.row.primary.name,
        row: base.row,
        family,
        presentation: presentCheckType(base.row.primary.preferred),
        outputs: base.outputs,
        group: base.group,
        uses: base.uses,
        href: hrefWith(params, { type: family.name }),
        selected: chosen !== undefined,
        suggested: base.row.variants.some(
          (variant) => variant.name === suggestions.suggestion?.checkType,
        ),
      };
    });
  const selectedRow = rows.find((row) => row.selected);
  const selectedFamily = selectedRow?.family;
  const selectedVersion =
    selectedFamily === undefined
      ? undefined
      : (versions[selectedFamily.name] ?? selectedFamily.preferred.ref.version);
  const selectedProfile =
    selectedFamily?.versions.find(
      (profile) => profile.ref.version === selectedVersion,
    ) ?? selectedFamily?.preferred;
  const selection: Selection | undefined =
    selectedRow === undefined ||
    selectedFamily === undefined ||
    selectedProfile === undefined
      ? undefined
      : {
          row: selectedRow,
          family: selectedFamily,
          profile: selectedProfile,
          presentation: presentCheckType(selectedProfile),
        };

  const editorContext = `${projectId}:${selectedProfile === undefined ? "" : versionKey(selectedProfile)}`;
  const setChecklistEditorOpen = useCallback(
    (open: boolean) => {
      setChecklistEditor((current) =>
        !open && current.context !== editorContext
          ? current
          : { context: editorContext, open },
      );
    },
    [editorContext],
  );

  const detail = useProfileDetail(selectedProfile);
  const exact =
    detail.data !== undefined &&
    selectedProfile !== undefined &&
    versionKey(detail.data) === versionKey(selectedProfile)
      ? detail.data
      : undefined;
  const preview = useModelPreview(
    projectId,
    "auditProfile",
    exact && exact.ref.name + "@" + exact.ref.version,
  );
  const launch = useLaunch(
    projectId,
    `${projectId}:${selectedProfile === undefined ? "" : versionKey(selectedProfile)}`,
    preview.rejected,
  );
  const usesWebScan = exact !== undefined && isWebScanProfile(exact);
  const scanInputs = useWebScanDraft(
    projectId,
    project,
    usesWebScan ? exact : undefined,
  );
  const webScan = usesWebScan ? scanInputs : undefined;
  const contractProfile = exact ?? selectedProfile;
  const parameterKey = `${projectId}:${exact === undefined ? "" : versionKey(exact)}`;
  const declaredParameters = exact?.program?.parameters ?? {};
  const parameterFields = Object.entries(declaredParameters)
    .filter(([name]) => webScan === undefined || name === "credential_id")
    .map(([name, slot]) => ({
      name,
      required: slot.required,
      value: parameterDrafts[parameterKey]?.[name] ?? "",
    }));
  const executionParameters = Object.fromEntries(
    parameterFields
      .filter((field) => field.value !== "")
      .map((field) => [field.name, field.value]),
  );
  const missingParameter = parameterFields.find(
    (field) => field.required && field.value.trim() === "",
  );
  const invalidParameter = parameterFields.find(
    (field) =>
      new TextEncoder().encode(field.value).length > 4096 ||
      field.value.includes("\0"),
  );
  function setParameter(name: string, value: string) {
    setParameterDrafts((previous) => ({
      ...previous,
      [parameterKey]: { ...previous[parameterKey], [name]: value },
    }));
  }

  const scopeFields = useMemo(
    () =>
      exact === undefined ? new Set<ScopeField>() : scopeFieldsUsed(exact),
    [exact],
  );
  const usesTarget = scopeFields.has("target");
  const readiness =
    selectedProfile === undefined || materialItems === undefined
      ? undefined
      : readinessOf(selectedProfile, {
          materials: materialItems,
          hasLiveTarget,
          needsLiveTarget: usesTarget,
        });

  // Explicit material choices last while the input contract stays the same.
  const contract =
    contractProfile === undefined
      ? ""
      : JSON.stringify(
          orderedInputs(contractProfile)
            .filter(([name]) => !usesWebScan || name === "engagement")
            .map(([name, input]) => [name, input.required, input.media_types]),
        );
  const explicitChoices =
    choices.contract === contract
      ? choices.values
      : initialChoices(contractProfile, repeat, material);
  const contractInputs =
    contractProfile === undefined
      ? []
      : orderedInputs(contractProfile).filter(
          ([name]) => !usesWebScan || name === "engagement",
        );
  // A slot gets its only format match automatically, once every page is
  // read. A material that is the only match of several slots is ambiguous
  // and waits for a choice.
  const soleMatches = new Map<string, number>();
  if (materials.complete) {
    for (const [name, input] of contractInputs) {
      if (Object.hasOwn(explicitChoices, name)) continue;
      const candidates = candidatesFor(input, materialItems ?? []);
      if (candidates.length !== 1) continue;
      const key = materialKey(candidates[0]!);
      soleMatches.set(key, (soleMatches.get(key) ?? 0) + 1);
    }
  }
  const slots: InputSlot[] = contractInputs.map(([name, input]) => {
    const candidates = candidatesFor(input, materialItems ?? []);
    const explicit = Object.hasOwn(explicitChoices, name);
    const only =
      materials.complete &&
      candidates.length === 1 &&
      soleMatches.get(materialKey(candidates[0]!)) === 1
        ? candidates[0]
        : undefined;
    const selectionKey = explicit
      ? (explicitChoices[name] ?? "")
      : only === undefined
        ? ""
        : materialKey(only);
    return {
      name,
      input,
      label: inputLabel(name),
      formats: formatList(input.media_types),
      candidates,
      selection: selectionKey,
      selected: candidates.find(
        (candidate) => materialKey(candidate) === selectionKey,
      ),
      automatic: !explicit && only !== undefined,
      explicit,
    };
  });

  const effectiveTarget =
    target ?? (usesTarget ? (project?.httpTarget?.url ?? "") : "");
  const parsedLabels = useMemo(
    () => parseRuntimeLabels(runtimeLabels),
    [runtimeLabels],
  );
  const deadlineSeconds = timeLimitSeconds(timeLimit);

  // What keeps the check from being created, most basic first.
  let draftBlocker: string | undefined;
  const missingSlot = slots.find(
    (slot) => slot.input.required && slot.selected === undefined,
  );
  if (selection === undefined) draftBlocker = "Choose a check type.";
  else if (checklistEditor.context === editorContext && checklistEditor.open)
    draftBlocker =
      "Save and attach your checklist, or close the editor to use the selected material.";
  else if (project?.lifecycle === "deleting")
    draftBlocker = "This project is being deleted.";
  else if (exact === undefined)
    draftBlocker =
      detail.error === null
        ? "Loading the check type…"
        : "The check type could not be loaded.";
  else if (webScan !== undefined && webScan.blocker !== undefined)
    draftBlocker = webScan.blocker;
  else if (materialItems === undefined)
    draftBlocker =
      materials.error === null
        ? "Loading the project's materials…"
        : "The project's materials could not be loaded.";
  else if (materials.loading) draftBlocker = "Loading the project's materials…";
  else if (previous.pending) draftBlocker = "Loading original revisions…";
  else if (
    material &&
    !slots.some(
      (slot) =>
        slot.selected && materialKey(slot.selected) === materialKey(material),
    )
  )
    draftBlocker =
      "Assign the selected material to an input or clear it above.";
  else if (slots.some((slot) => slot.selection !== "" && !slot.selected))
    draftBlocker = "Replace or remove unavailable materials.";
  else if (missingSlot !== undefined)
    draftBlocker =
      missingSlot.candidates.length > 0
        ? `Choose the ${inSentence(missingSlot.label)} material.`
        : materials.complete
          ? `Add ${inSentence(missingSlot.label)} (${missingSlot.formats}) to the project first.`
          : `No match for ${inSentence(missingSlot.label)} in the materials loaded so far.`;
  else if (missingParameter !== undefined)
    draftBlocker = `Enter ${missingParameter.name.replaceAll("_", " ")}.`;
  else if (invalidParameter !== undefined)
    draftBlocker =
      "Execution values must be at most 4096 UTF-8 bytes and contain no null characters.";
  else if (scopeFields.has("objective") && objective.trim() === "")
    draftBlocker = "Write your objective; this check type uses it.";
  else if (webScan === undefined && usesTarget && effectiveTarget.trim() === "")
    draftBlocker = "Enter the target to test.";
  else if (
    scopeFields.has("authorizationScope") &&
    authorizationScope.trim() === ""
  )
    draftBlocker = "Describe the authorization scope.";
  else if (parsedAuditLabels.error !== undefined)
    draftBlocker = parsedAuditLabels.error;
  else if (parsedLabels.invalid.length > 0)
    draftBlocker = "Fix the runtime labels.";
  else if (parsedLabels.labels.length > MAX_RUNTIME_LABELS)
    draftBlocker = `Use at most ${MAX_RUNTIME_LABELS} runtime labels.`;

  function requestFor(
    inputs: Record<string, ExactArtifactRef>,
  ): CreateAuditRequest {
    if (exact === undefined) throw new Error("The check type is not loaded");
    return {
      ...preview.precondition,
      ...createRequest({
        profile: exact.ref,
        inputs: {
          ...Object.fromEntries(
            slots
              .filter((slot) => slot.selected !== undefined)
              .map((slot) => [slot.name, slot.selected!.artifact]),
          ),
          ...inputs,
        },
        parameters: { ...executionParameters, ...webScan?.parameters },
        objective,
        target: webScan?.target ?? effectiveTarget,
        authorizationScope,
        runtimeLabels: parsedLabels.labels,
        labels: parsedAuditLabels.labels,
      }),
    };
  }
  let request: CreateAuditRequest | undefined;
  if (
    draftBlocker === undefined &&
    exact !== undefined &&
    (webScan === undefined || webScan.inputs !== undefined)
  ) {
    const inputs: Record<string, ExactArtifactRef> = {};
    for (const slot of slots) {
      if (slot.selected !== undefined)
        inputs[slot.name] = slot.selected.artifact;
    }
    request = requestFor(webScan?.inputs ?? inputs);
  }
  // What the page's earlier attempts mean for this one.
  const created = launch.draft;
  const failure = launch.startFailure;
  const sameAsCreated = request !== undefined && launch.isDraftRequest(request);
  let launchBlocker: string | undefined;
  let saveBlocked = false;
  if (created !== undefined && created.state !== "draft" && sameAsCreated) {
    // Nothing left to create or start for this request.
    launchBlocker = `${
      created.state === "deleting"
        ? "This check is being deleted."
        : "This check has already started."
    } To start another one, change the form.`;
    saveBlocked = true;
  } else if (
    (failure?.kind === "lost" || failure?.kind === "unconfirmed") &&
    !sameAsCreated
  ) {
    // A changed form makes a second check, and the first may be running.
    launchBlocker =
      "The first check may already be running. Retry the first request or open the check before you start another one.";
  }
  if (preview.blocked && draftBlocker === undefined)
    draftBlocker = "Review the model choices before continuing.";
  const saveBlocker = draftBlocker ?? (saveBlocked ? launchBlocker : undefined);
  const startBlocker =
    draftBlocker ??
    launchBlocker ??
    (deadlineSeconds === undefined
      ? "Enter a time limit from 0.01 to 8760 hours."
      : undefined);

  function chooseMaterial(input: string, value: string): void {
    setChoices({
      contract,
      values: { ...explicitChoices, [input]: value },
    });
  }

  function submit(intent: "start" | "draft"): void {
    if (
      (intent === "start" ? startBlocker : saveBlocker) !== undefined ||
      launch.pending !== undefined
    )
      return;
    const seconds = deadlineSeconds ?? 0;
    if (webScan !== undefined) {
      launch.launch(intent, {
        prepare: async (ensureCurrent) =>
          requestFor(await webScan.prepare(ensureCurrent)),
        deadlineSeconds: seconds,
      });
    } else if (request !== undefined)
      launch.launch(intent, { request, deadlineSeconds: seconds });
  }

  return {
    repeat,
    previous,
    restoreInputs(latest) {
      if (!repeat) return;
      const values = initialChoices(repeat.profile, repeat, undefined);
      if (latest)
        for (const slot of slots) {
          const original = repeat.audit.inputs[slot.name]?.ref;
          if (!original) continue;
          const head = slot.candidates.find(
            (item) =>
              item.current &&
              item.artifact.name === original.name &&
              item.artifact.namespace === original.namespace,
          );
          if (head) values[slot.name] = materialKey(head);
        }
      setChoices({ contract, values });
    },
    webScan,
    parameterFields,
    setParameter,
    projectId,
    project,
    href: (changes) => hrefWith(params, changes),
    catalog,
    materials,
    // From the pages read, not the query status: a failed refetch or "Load
    // more" keeps the pages, and the list says what failed above them.
    listReady:
      (repeat !== undefined || catalog.query.data !== undefined) &&
      catalog.detailsSettled &&
      projectQuery.status !== "pending" &&
      (materialItems !== undefined
        ? !materials.loading
        : materials.error !== null),
    rows,
    unknownType:
      typeParam !== undefined &&
      catalog.query.data !== undefined &&
      requested === undefined
        ? { name: typeParam, partial: catalog.query.hasNextPage }
        : undefined,
    selection,
    typeChosen: requested !== undefined,
    detail,
    exact,
    readiness,
    objective,
    setObjective,
    suggestions,
    isReady,
    slots,
    setChecklistEditorOpen,
    registerAuthoredMaterial(input, material) {
      setAuthored({
        projectId,
        items: [
          material,
          ...authoredItems.filter(
            (known) => materialKey(known) !== materialKey(material),
          ),
        ],
      });
      chooseMaterial(input, materialKey(material));
    },
    chooseMaterial,
    scopeFields,
    target: effectiveTarget,
    setTarget,
    authorizationScope,
    setAuthorizationScope,
    runtimeLabels,
    labels,
    setLabels,
    labelError: parsedAuditLabels.error,
    setRuntimeLabels,
    parsedLabels,
    timeLimit,
    setTimeLimit,
    deadlineSeconds,
    chooseVersion: (version) => {
      if (selectedFamily === undefined) return;
      setVersions((current) => ({
        ...current,
        [selectedFamily.name]: version,
      }));
    },
    request,
    draftBlocker,
    saveBlocker,
    startBlocker,
    preview,
    launch,
    start: () => submit("start"),
    saveDraft: () => submit("draft"),
  };
}
