import { useMemo } from "react";

import type { Audit, AuditState } from "../../api/audits";
import { useAllChecks, useAllPossibleIssues } from "../../api/cross-project";

/** What the projects list says about one project's checks. */
export interface ProjectActivity {
  /** How many of the project's listed checks are in each state. */
  states: Partial<Record<AuditState, number>>;
  /** Counts cover the loaded window. Incomplete results are lower bounds. */
  checksIncomplete: boolean;
  possibleIssues: {
    count: number;
    oldest?: string;
    more: boolean;
    settled: boolean;
  };
  /** The project's most recently updated check. */
  latest: Audit | undefined;
}

/** Group the same canonical project records used by the Issues list. */
export function useProjectActivity() {
  const checks = useAllChecks();
  const issues = useAllPossibleIssues({ needsReview: true });
  return useMemo(() => {
    const byProject = new Map<string, ProjectActivity>();
    const checksIncomplete = checks.partial || checks.truncated;
    const incomplete = checksIncomplete || issues.partial || issues.truncated;
    const settled = !checks.isPending && !issues.isPending;
    function activity(id: string) {
      let current = byProject.get(id);
      if (!current) {
        current = {
          states: {},
          checksIncomplete,
          possibleIssues: { count: 0, more: incomplete, settled },
          latest: undefined,
        };
        byProject.set(id, current);
      }
      return current;
    }
    for (const { project, audit } of checks.checks) {
      const current = activity(project.projectId);
      current.latest ??= audit;
      current.states[audit.state] = (current.states[audit.state] ?? 0) + 1;
    }
    for (const issue of issues.issues) {
      // The owner list already orders canonical records newest first.
      const bucket = activity(issue.project.projectId).possibleIssues;
      bucket.count++;
      bucket.oldest = issue.finding.createdAt;
    }
    return {
      byProject,
      incomplete,
      settled,
      checks: checks.checks,
      checksIncomplete,
      issuesIncomplete: issues.partial || issues.truncated,
    };
  }, [checks, issues]);
}
