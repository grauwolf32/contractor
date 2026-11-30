"""Explicit new-campaign identities and unchanged historical corpus checks."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import study_recipe as r

CAMPAIGN = re.compile(r"[a-z][a-z0-9-]{0,63}\Z")


def identity(campaign, study):
    if not isinstance(campaign, str) or CAMPAIGN.fullmatch(campaign) is None:
        raise ValueError("bounded explicit campaign identity required")
    if study not in {"i1", "m1", "calibration"}:
        raise ValueError("unknown study")
    return campaign + "-" + study


def selectors(study):
    if study == "i1":
        return {"control": "eval-i1-graph@2", "candidate": "eval-i1-shallow@2"}
    if study == "m1":
        return {"control": "eval-m1-source@2", "candidate": "eval-m1-annotations@2"}
    raise ValueError("unknown study")


def verify_original_corpus(baseline, study, cases, truth, producers, rubric):
    original = json.loads((Path(baseline) / "manifest.json").read_text())
    if original["study"] != study or original["rubric"] != rubric:
        raise ValueError("original study/quality rule drift")
    if set(cases) != set(original["cases"]):
        raise ValueError("original source case denominator drift")
    for key, case in cases.items():
        previous = original["cases"][key]
        if case["parameters"] != previous["parameters"]:
            raise ValueError("original visible task drift")
        if r.digest(case["programArchive"]) != previous["programSHA256"]:
            raise ValueError("original program drift")
        current = {role: r.digest(raw) for role, (_media, raw) in case["inputs"].items()}
        old = {role: value["sha256"] for role, value in previous["inputs"].items()}
        if current != old:
            raise ValueError("original visible material drift")
    if r.digest(r.encoded(truth)) != original["truthSHA256"]:
        raise ValueError("original private truth drift")
    if r.digest(r.encoded(producers)) != original["producerLibrarySHA256"]:
        raise ValueError("original producer library drift")
    return original


def await_comparison_views(
    client, experiment_id, *, clock=time.monotonic, pause=time.sleep, expected_pairs=12
):
    # Ready membership and comparison materialization are different read boundaries.
    from study_live import h

    deadline = clock() + 90
    while True:
        try:
            pairs = client.pages("/v1/eval-experiments/" + experiment_id + "/pairs")
            if len(pairs) != expected_pairs:
                raise ValueError("native pair denominator drift")
            return
        except h.Rejected as error:
            if str(error) != "API rejected request: 409" or clock() >= deadline:
                raise
        pause(0.5)
