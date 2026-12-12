"""Reconstruct the archived per-member measures from whole Runs, including failures."""

CAPS = (2_000_000, 4_000_000, 8_000_000)


def stats(runs):
    return {
        "tokens": sum(r.tokens for r in runs),
        "checks": sum(not r.generator for r in runs),
        "useful": sum(r.grade == "useful" for r in runs),
    }


def prefix(runs, budget):
    remaining = budget
    for i, run in enumerate(runs):
        if run.tokens > remaining:
            return dict(stats(runs[:i]), status="boundary_reached")
        remaining -= run.tokens
    status = "ended_before_boundary" if remaining else "completed_at_boundary"
    return dict(stats(runs), status=status)


def summarize(key, member, runs):
    generators = [r for r in runs if r.generator]
    checks_after = [r for r in runs if not r.generator and r.before_submit]
    useful = [r for r in runs if r.grade == "useful"]
    families = {r.family for r in useful if r.family}
    return {
        "id": key,
        "profile": member["profile"],
        "case": member["case"],
        "runs": len(runs),
        **stats(runs),
        "generatorRuns": len(generators),
        "generatorsReadingAggregate": sum(bool(r.offsets) for r in generators),
        "generatorsReadingMoreThanOnce": sum(len(r.offsets) > 1 for r in generators),
        "aggregateReads": sum(len(r.offsets) for r in generators),
        "generatorTokens": sum(r.tokens for r in generators),
        "cpTokens": sum(r.compaction for r in runs),
        "checkpoints": sum(r.checkpoints for r in runs),
        "postChecks": len(checks_after),
        "postUseful": sum(r.grade == "useful" for r in checks_after),
        "prefixes": {str(limit): prefix(runs, limit) for limit in CAPS},
        # All six failed Runs in the frozen export were final compaction failures.
        "terminal": dict(member["last"], compaction_failure=runs[-1].failed),
        "distinctLiteralKeysAmongUseful": len({r.literal for r in useful}),
        "semanticFamiliesAmongUseful": len(families)
        if member["case"] == "crapi-workshop"
        else None,
    }
