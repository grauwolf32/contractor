import { useQueries } from "@tanstack/react-query";
import type { ArtifactMetadata } from "../../../api/artifacts";
import type { Audit, AuditProfile } from "../../../api/audits";
import { usePublicAPI } from "../../../api/context";
import { ENDED_AUDIT_STATES, isStateIn } from "../../../api/states";
import { exactMaterialQuery } from "../../artifacts/launch-material";
import { materialKey } from "../../artifacts/material-library-filter";
import { candidatesFor, orderedInputs } from "./check-types";

export function canRepeat(audit: Audit) {
  return (
    audit.state !== "deleting" && isStateIn(ENDED_AUDIT_STATES, audit.state)
  );
}

export interface RepeatSetup {
  audit: Audit;
  profile: AuditProfile;
}

export function usePreviousMaterials(
  repeat: RepeatSetup | undefined,
  current: ArtifactMetadata[] | undefined,
) {
  const api = usePublicAPI();
  const known = new Set(current?.map(materialKey));
  const missing = new Map(
    (repeat && current ? Object.values(repeat.audit.inputs) : [])
      .map(({ ref }) => [materialKey({ artifact: ref }), ref] as const)
      .filter(([key]) => !known.has(key)),
  );
  const reads = useQueries({
    queries: repeat
      ? Array.from(missing.values(), (ref) =>
          exactMaterialQuery(api, repeat.audit.projectId, ref),
        )
      : [],
  });
  return {
    items: reads.flatMap((read) => (read.isSuccess ? [read.data] : [])),
    pending: reads.some((read) => read.isPending),
    retry: reads.some((read) => read.isError)
      ? () => {
          for (const read of reads) if (read.isError) void read.refetch();
        }
      : undefined,
  };
}

export function initialChoices(
  profile: AuditProfile | undefined,
  repeat: RepeatSetup | undefined,
  material: ArtifactMetadata | undefined,
) {
  if (!profile) return {};
  const inputs = orderedInputs(profile);
  if (repeat)
    return Object.fromEntries(
      inputs.map(([name]) => {
        const ref = repeat.audit.inputs[name]?.ref;
        return [name, ref ? materialKey({ artifact: ref }) : ""];
      }),
    );
  if (!material) return {};
  const matches = inputs.filter(
    ([, input]) => candidatesFor(input, [material]).length > 0,
  );
  const required = matches.filter(([, input]) => input.required);
  const roles = required.length ? required : matches;
  return Object.fromEntries(
    matches.map(([name]) => [
      name,
      roles.length === 1 && roles[0]?.[0] === name ? materialKey(material) : "",
    ]),
  );
}
