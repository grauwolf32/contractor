"""Aggregate immutable member measurements and verify the original comparison."""

import hashlib
import json
from decimal import Decimal

from all_reads import count_reads
from combine_metrics import summarize
from metrics_resume import PROFILES

ADDITIVE = (
    "runs",
    "tokens",
    "checks",
    "useful",
    "generatorRuns",
    "generatorsReadingAggregate",
    "generatorsReadingMoreThanOnce",
    "aggregateReads",
    "generatorTokens",
    "cpTokens",
    "checkpoints",
    "postChecks",
    "postUseful",
)


def aggregate(profile, members, ledger):
    pair = [m for m in members if m["profile"] == profile]
    if len(pair) != 2 or {m["case"] for m in pair} != {"crapi-workshop", "vaultpay"}:
        raise ValueError(f"{profile}: need both projects exactly once")
    totals = {k: sum(m[k] for m in pair) for k in ADDITIVE}
    return {
        "profile": profile,
        **totals,
        "matched4M": {
            k: sum(m["prefixes"]["4000000"][k] for m in pair)
            for k in ("checks", "useful", "tokens")
        },
        "lastCompactFailures": sum(m["terminal"]["compaction_failure"] for m in pair),
        "compactionPercent": round(100 * totals["cpTokens"] / totals["tokens"], 2),
        **count_reads(r for m in pair for r in ledger[m["id"]] if r.generator),
    }


def assemble(snapshot, ledger):
    members = [summarize(k, m, ledger[k]) for k, m in snapshot["members"].items()]
    profiles = [aggregate(profile, members, ledger) for profile in PROFILES]
    result = {"members": members, "profiles": profiles}
    canonical = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != snapshot["published_metrics_sha256"]:
        raise ValueError("computed metrics differ from the historical comparison")
    return result


def review_cost(review):
    """The unmetered request has a reservation but no known price or token count."""
    requests = review["resumed_requests"]
    metered = [r for r in requests if r["gateway_usd"] is not None]
    estimate = sum(Decimal(str(r["estimate_usd"])) for r in requests)
    return {
        "requests": len(requests),
        "metered": len(metered),
        "tokens": sum(r["tokens"] for r in metered),
        "known_usd": str(sum(Decimal(str(r["gateway_usd"])) for r in metered)),
        "estimate_usd": str(estimate),
        "combined_estimate_usd": str(
            Decimal(str(review["previous_estimate_usd"])) + estimate
        ),
        "limit_usd": review["limit_usd"],
    }
