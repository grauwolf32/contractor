import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { getProjectFindingSource } from "../../api/audits";
import { SourceEvidence } from "./evidence-panel";
import type { ArtifactMetadata, ExactArtifactRef } from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import { conformsTo, schemaViolation } from "../../api/contract";
import type { components } from "../../api/generated/public";
import { isRecord } from "../../api/json-guards";
import { isTerminalRunState } from "../../api/runs";
import { artifactDetailPath } from "../../app/artifact-path";
import { ErrorNotice } from "../../app/error-notice";
import { QueryView } from "../../app/query-view";
import { RecordedTime } from "../../app/recorded-time";
import { readableValue, runStateLabel } from "../../app/vocabulary";
import type { CheckResultItem } from "../../modules/checks/results";
import {
  ResultConditions,
  ResultVerdict,
} from "../../widgets/check-result/assessment";
import { Button, TechnicalDetails } from "../../ui";
import { runStatusQuery } from "../runs/status";
import { DirectVerificationRecord } from "./direct-verification-record";
import { EvidenceFile } from "./evidence-file";
import type { FindingCheckSelection } from "./finding-check-command";
import {
  checkEvidence,
  checkHistoryKey,
  checkMaterials,
  exactRef,
  projectDocumentKey,
  readFindingResult,
  readProjectDocument,
} from "./finding-check-data";

interface Context {
  projectId: string;
  findingId: string;
  receiptId: string;
  onCheck: (selection: FindingCheckSelection) => void;
}

/** Metadata pages remain cheap; opening one record reads only its exact body. */
export function FindingCheckHistoryRecord({
  record,
  open,
  onOpenChange,
  ...context
}: Context & {
  record: ArtifactMetadata;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <details
      className="issues-check-record"
      open={open}
      onToggle={(e) => onOpenChange(e.currentTarget.open)}
    >
      <summary>
        Saved record · <RecordedTime value={record.createdAt} />
      </summary>
      {open && <ReadRecord {...context} artifact={record.artifact} />}
      <Link
        to={artifactDetailPath(
          { kind: "project", id: context.projectId },
          record.artifact,
        )}
      >
        Open exact record
      </Link>
    </details>
  );
}

type ExactMaterial = components["schemas"]["FindingExactArtifact"];

function isMaterial(value: unknown): value is ExactMaterial {
  return conformsTo("FindingExactArtifact", value);
}

function isOperationRecord(value: unknown): value is ExactMaterial {
  return (
    isMaterial(value) &&
    value.ref.namespace === "finding-materials" &&
    value.mediaType === "application/vnd.contractor.operation+json" &&
    value.sizeBytes > 0 &&
    value.sizeBytes <= 256 * 1024
  );
}

function ReadRecord({
  artifact,
  ...context
}: Context & { artifact: ExactArtifactRef }) {
  const api = usePublicAPI(),
    cache = useQueryClient();
  const read = useQuery({
    queryKey: projectDocumentKey(context.projectId, artifact),
    queryFn: ({ signal }) =>
      readProjectDocument(api, cache, context.projectId, artifact, signal),
    staleTime: Infinity,
    retry: false,
  });
  return (
    <QueryView query={read}>
      {(value) => {
        if (
          !isRecord(value) ||
          value.schema !== "contractor.finding.source-history.v1" ||
          value.receiptId !== context.receiptId
        )
          return (
            <p role="alert">This record is unavailable as source history.</p>
          );
        if (value.kind === "operations") {
          const operations: unknown = value.operations;
          if (
            !Array.isArray(operations) ||
            operations.length === 0 ||
            operations.length > 256 ||
            !operations.every(isOperationRecord) ||
            operations.reduce((size, item) => size + item.sizeBytes, 0) >
              4 * 1024 * 1024 ||
            new Set(operations.map((item) => item.ref.name)).size !==
              operations.length
          )
            return <p role="alert">The saved tool records are incomplete.</p>;
          return (
            <section aria-label="Tool calls">
              <h5>Tool calls</h5>
              <p>These calls supplied the materials for this report.</p>
              <ul>
                {operations.map((item, index) => (
                  <li key={item.ref.name}>
                    <Link
                      to={artifactDetailPath(
                        { kind: "project", id: context.projectId },
                        item.ref,
                      )}
                    >
                      Open saved call {index + 1}
                    </Link>
                  </li>
                ))}
              </ul>
            </section>
          );
        }
        if (value.kind === "judgment")
          return <AcceptedResult {...context} artifact={artifact} />;
        if (value.kind === "evidence") {
          if (
            typeof value.runId !== "string" ||
            !isRecord(value.link) ||
            value.link.scope !== "project" ||
            !isRecord(value.link.artifact)
          )
            return <p role="alert">The evidence acknowledgement is invalid.</p>;
          if (
            schemaViolation("ExactArtifactRef", value.link.artifact.ref) !==
            undefined
          )
            return <p role="alert">The evidence reference is invalid.</p>;
          return (
            <>
              <CheckRun {...context} runId={value.runId} />
              <ReadEvidence
                {...context}
                artifact={exactRef(value.link.artifact.ref)}
                runId={value.runId}
              />
            </>
          );
        }
        if (value.kind === "execution") {
          if (
            !isRecord(value.finding) ||
            value.finding.findingId !== context.findingId ||
            value.finding.receiptId !== context.receiptId ||
            schemaViolation("WorkflowRunState", value.state) !== undefined
          )
            return (
              <p role="alert">
                The retained execution does not match this Finding.
              </p>
            );
          return (
            <>
              <h5>Retained execution outcome</h5>
              <p>
                {typeof value.state === "string"
                  ? value.state
                  : "State unavailable"}
              </p>
              {typeof value.reasonCode === "string" && (
                <p>Execution reason: {readableValue(value.reasonCode)}</p>
              )}
              {typeof value.finishedAt === "string" && (
                <p>
                  Finished <RecordedTime value={value.finishedAt} />
                </p>
              )}
              <TechnicalDetails>
                <pre>{JSON.stringify(value, null, 2)}</pre>
              </TechnicalDetails>
            </>
          );
        }
        if (value.kind === "direct-verification")
          return (
            <DirectVerificationRecord
              value={value}
              projectId={context.projectId}
            />
          );
        if (value.kind === "source-discovery")
          return (
            <>
              <h5>Original source discovery</h5>
              <p>
                This retained executor describes source discovery, not an
                accepted check conclusion or a live deployment.
              </p>
              <TechnicalDetails>
                <pre>{JSON.stringify(value, null, 2)}</pre>
              </TechnicalDetails>
            </>
          );
        if (value.kind === "validation" || value.kind === "retest")
          return <LaunchRecord {...context} value={value} />;
        return (
          <p className="ui-caption">
            Source or analyst history; open the exact record for its details.
          </p>
        );
      }}
    </QueryView>
  );
}

function CheckRun({
  runId,
  projectId,
  findingId,
  receiptId,
}: Omit<Context, "onCheck"> & { runId: string }) {
  const api = usePublicAPI(),
    cache = useQueryClient();
  const run = useQuery({ ...runStatusQuery(api, runId, true), retry: false });
  const active = useRef(false);
  useEffect(() => {
    if (!run.data) return;
    if (!isTerminalRunState(run.data.state)) {
      active.current = true;
      return;
    }
    if (!active.current) return;
    active.current = false;
    void cache.invalidateQueries({
      queryKey: ["project-findings", projectId, findingId],
      exact: true,
    });
    void cache.resetQueries({
      queryKey: checkHistoryKey(projectId, receiptId),
      exact: true,
    });
  }, [cache, run.data, projectId, findingId, receiptId]);
  return (
    <div>
      <p>
        <Link to={`/runs/${encodeURIComponent(runId)}`}>
          Open check execution
        </Link>{" "}
        ·{" "}
        {run.data
          ? runStateLabel(run.data.state).label
          : run.isPending
            ? "Loading execution state…"
            : "Execution state unavailable"}
      </p>
      {run.error && (
        <ErrorNotice
          error={run.error}
          context="Execution unavailable; retained evidence and conclusions remain independent."
          onRetry={() => void run.refetch()}
        />
      )}
    </div>
  );
}

function Conclusion({
  item,
  title,
  ...context
}: Context & { item: CheckResultItem; title: string }) {
  return (
    <section aria-label={title}>
      <h5>{title}</h5>
      <p className="ui-caption">
        {item.origin.finding?.source
          ? "Source analysis · the archive does not establish live deployment identity"
          : "HTTP observation"}
      </p>
      <ResultVerdict item={item} />
      <p className="ui-caption">
        Model conclusion accepted by the Server; analyst assessment is separate.
      </p>
      {item.origin.finding?.source && (
        <p className="ui-caption">
          Inspected archive ·{" "}
          <code>
            {item.origin.finding.source.namespace}/
            {item.origin.finding.source.name}@
            {item.origin.finding.source.revision}
          </code>
        </p>
      )}
      <p>{item.rationale}</p>
      <ResultConditions
        conditions={item.tested_conditions}
        limitations={item.limitations}
      />
      <Materials
        {...context}
        runId={item.origin.run_id}
        materials={item.evidence}
      />
      <TechnicalDetails>
        <pre>{JSON.stringify(item.origin, null, 2)}</pre>
      </TechnicalDetails>
    </section>
  );
}

function AcceptedResult({
  artifact,
  ...context
}: Context & { artifact: ExactArtifactRef }) {
  const api = usePublicAPI(),
    cache = useQueryClient();
  const result = useQuery({
    queryKey: [
      ...projectDocumentKey(context.projectId, artifact),
      "accepted",
      context.findingId,
      context.receiptId,
    ],
    queryFn: ({ signal }) =>
      readFindingResult(
        api,
        cache,
        context.projectId,
        context.findingId,
        context.receiptId,
        artifact,
        signal,
      ),
    staleTime: Infinity,
    retry: false,
  });
  return (
    <QueryView query={result}>
      {(data) => (
        <>
          <CheckRun {...context} runId={data.runId} />
          <Conclusion
            {...context}
            item={data.item}
            title="Accepted check conclusion"
          />
          <Button
            size="xs"
            onClick={() =>
              context.onCheck({
                receiptId: context.receiptId,
                title: "Selected accepted check result",
                assertion: data.item.origin.finding!.assertion,
                baseline: artifact,
                ...(data.item.origin.finding?.source
                  ? {
                      method: "source" as const,
                      baselineSource: data.item.origin.finding.source,
                    }
                  : {}),
                materials: [
                  data.resultRef,
                  ...data.item.evidence.map((e) => e.ref),
                ],
                conditions: data.item.tested_conditions,
              })
            }
          >
            Retest this result
          </Button>
          {data.item.origin.finding?.baseline && (
            <Comparison
              {...context}
              selected={data.item}
              baseline={data.item.origin.finding.baseline}
            />
          )}
        </>
      )}
    </QueryView>
  );
}

function Comparison({
  selected,
  baseline,
  ...context
}: Context & { selected: CheckResultItem; baseline: ExactArtifactRef }) {
  const [open, setOpen] = useState(false);
  return (
    <details onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Compare with selected baseline</summary>
      {open && (
        <ReadComparison {...context} selected={selected} baseline={baseline} />
      )}
    </details>
  );
}

function ReadComparison({
  selected,
  baseline,
  ...context
}: Context & { selected: CheckResultItem; baseline: ExactArtifactRef }) {
  return baseline.namespace === "finding-history" ? (
    <ReadAcceptedComparison
      {...context}
      selected={selected}
      baseline={baseline}
    />
  ) : (
    <ReadDiscoveryComparison
      {...context}
      selected={selected}
      baseline={baseline}
    />
  );
}

function ReadDiscoveryComparison({
  selected,
  baseline,
  ...context
}: Context & { selected: CheckResultItem; baseline: ExactArtifactRef }) {
  const api = usePublicAPI();
  const source = useQuery({
    queryKey: [
      "project-findings",
      context.projectId,
      "sources",
      context.receiptId,
    ],
    queryFn: ({ signal }) =>
      getProjectFindingSource(
        api,
        context.projectId,
        context.receiptId,
        signal,
      ),
    retry: false,
  });
  return (
    <QueryView query={source}>
      {(value) => {
        const ref = value.projectProposal?.ref;
        if (
          !selected.origin.finding?.source ||
          ref?.namespace !== baseline.namespace ||
          ref.name !== baseline.name ||
          ref.revision !== baseline.revision
        )
          return (
            <p role="alert">
              The original discovery does not match this selected baseline.
            </p>
          );
        return (
          <>
            <h5>Original source claim</h5>
            <p>{value.document.title}</p>
            <p>{value.document.description}</p>
            <p className="ui-caption">
              A discovery claim is not a prior accepted checking conclusion.
              Retest examines the selected new archive and does not establish
              deployment identity.
            </p>
            <SourceEvidence source={value} />
            <Conclusion {...context} title="Source retest" item={selected} />
          </>
        );
      }}
    </QueryView>
  );
}

function ReadAcceptedComparison({
  selected,
  baseline,
  ...context
}: Context & { selected: CheckResultItem; baseline: ExactArtifactRef }) {
  const api = usePublicAPI(),
    cache = useQueryClient();
  const read = useQuery({
    queryKey: [
      ...projectDocumentKey(context.projectId, baseline),
      "accepted",
      context.findingId,
      context.receiptId,
    ],
    queryFn: ({ signal }) =>
      readFindingResult(
        api,
        cache,
        context.projectId,
        context.findingId,
        context.receiptId,
        baseline,
        signal,
      ),
    staleTime: Infinity,
    retry: false,
  });
  return (
    <QueryView query={read}>
      {(data) =>
        data.item.origin.finding?.assertion !==
        selected.origin.finding?.assertion ? (
          <p role="alert">These results do not share the selected assertion.</p>
        ) : Boolean(data.item.origin.finding?.source) !==
          Boolean(selected.origin.finding?.source) ? (
          <p role="alert">These results use different verification methods.</p>
        ) : (
          <>
            {selected.origin.finding?.source ? (
              <p className="ui-caption">
                Compare the two selected archive revisions and their reported
                conditions. Deployment correspondence is unverified.
              </p>
            ) : (
              <p className="ui-caption">
                Two exact results. Compare the reported conditions and
                limitations; matching URLs do not establish the same deployment
                or role. Historical targets and profiles are retained in each
                launch record.
              </p>
            )}
            <div className="issues-check-comparison">
              <Conclusion {...context} title="Baseline" item={data.item} />
              <Conclusion {...context} title="Retest" item={selected} />
            </div>
          </>
        )
      }
    </QueryView>
  );
}

function Materials({
  materials,
  runId,
  ...context
}: Context & {
  materials: components["schemas"]["AuditTaskMaterial"][];
  runId: string;
}) {
  // The common descriptor schema owns scope/shape. No fallback to the producer Run.
  let values: typeof materials;
  try {
    values = checkMaterials(materials, context.projectId);
  } catch (error) {
    return <ErrorNotice error={error} />;
  }
  return (
    <div>
      {values.map((material, i) => (
        <div key={JSON.stringify(material.ref)}>
          <EvidenceFile
            evidence={{
              ref: material.ref,
              digest: material.digest,
              mediaType: material.media_type,
              sizeBytes: material.size_bytes,
            }}
            scope={{ kind: "project", id: context.projectId }}
            label={`Check evidence ${i + 1}`}
          />
          {material.media_type === "application/json" && (
            <EvidenceDisclosure
              {...context}
              artifact={material.ref}
              runId={runId}
            />
          )}
        </div>
      ))}
    </div>
  );
}

function EvidenceDisclosure(
  props: Context & { artifact: ExactArtifactRef; runId: string },
) {
  const [open, setOpen] = useState(false);
  return (
    <details onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Read evidence and captures</summary>
      {open && <ReadEvidence {...props} />}
    </details>
  );
}

function ReadEvidence({
  artifact,
  runId,
  ...context
}: Context & { artifact: ExactArtifactRef; runId: string }) {
  const api = usePublicAPI(),
    cache = useQueryClient();
  const read = useQuery({
    queryKey: projectDocumentKey(context.projectId, artifact),
    queryFn: ({ signal }) =>
      readProjectDocument(api, cache, context.projectId, artifact, signal),
    staleTime: Infinity,
    retry: false,
  });
  return (
    <QueryView query={read}>
      {(value) => {
        if (!isRecord(value) || value.schema !== "contractor.audit.evidence.v1")
          return (
            <p className="ui-caption">
              This is a retained source material. Use its preview or download.
            </p>
          );
        let evidence: ReturnType<typeof checkEvidence>;
        try {
          evidence = checkEvidence(
            value,
            context.projectId,
            context.findingId,
            context.receiptId,
            runId,
          );
        } catch (error) {
          return <ErrorNotice error={error} />;
        }
        return (
          <>
            <h5>Accepted evidence</h5>
            <p>{evidence.interpretation}</p>
            <ResultConditions
              conditions={evidence.conditions}
              limitations={evidence.limitations}
            />
            {evidence.sources.map((material, i) => (
              <EvidenceFile
                key={JSON.stringify(material.ref)}
                evidence={{
                  ref: material.ref,
                  digest: material.digest,
                  mediaType: material.media_type,
                  sizeBytes: material.size_bytes,
                }}
                scope={{ kind: "project", id: context.projectId }}
                label={`Retained capture or source ${i + 1}`}
              />
            ))}
          </>
        );
      }}
    </QueryView>
  );
}

function LaunchRecord({
  value,
  ...context
}: Context & { value: Record<string, unknown> }) {
  if (
    !isRecord(value.finding) ||
    schemaViolation("FindingCheck", value.finding) !== undefined ||
    value.finding.findingId !== context.findingId ||
    value.finding.receiptId !== context.receiptId ||
    typeof value.runId !== "string" ||
    (value.finding.source === undefined &&
      schemaViolation("ProjectHTTPTarget", value.target) !== undefined)
  )
    return (
      <p role="alert">
        The saved launch does not match this Finding or target contract.
      </p>
    );
  const target = value.finding.source
    ? undefined
    : (value.target as components["schemas"]["ProjectHTTPTarget"]);
  return (
    <>
      <h5>{value.kind === "retest" ? "Retest launch" : "Validation launch"}</h5>
      <p>{String(value.finding.assertion)}</p>
      {target ? (
        <>
          <p>Recorded target: {target.url}</p>
          <p>
            Authentication:{" "}
            {target.credential?.kind === "http-origin-basic@1"
              ? "Basic"
              : target.credential
                ? "Bearer"
                : "None configured"}
            . Deployment and role mapping are unverified.
          </p>
        </>
      ) : (
        <p>
          Source analysis of the selected exact archive; live deployment mapping
          remains unverified. The exact source version is saved in Technical
          details.
        </p>
      )}
      <CheckRun {...context} runId={value.runId} />
      <TechnicalDetails description="Exact source versions, target identity reference and resolved executor at admission.">
        <pre>{JSON.stringify(value, null, 2)}</pre>
      </TechnicalDetails>
    </>
  );
}
