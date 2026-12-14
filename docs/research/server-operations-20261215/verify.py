"""Recheck the 15 December operation results offline. No Server or model access."""

import base64
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[2] / "api/testdata"
HISTORY = HERE.parent / "evals-map/evidence"


def read(path):
    return json.loads(path.read_bytes())


def check(ok, context):
    if not ok:
        raise ValueError(f"Evidence mismatch: {context}")


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def payloads():
    data = {}
    for key, v in read(HERE / "payloads.json").items():
        body = (
            v.encode()
            if isinstance(v, str)
            else base64.b64decode(v["base64"], validate=True)
        )
        check(digest(body) == key, key)
        data[key] = body
    return data


def exact(entries, row, keys):
    check(set(entries) == set(keys), row["run"])
    for name, value in entries.items():
        ref = value["ref"]
        check(ref["namespace"] == "inputs" and ref["name"] == name, name)
        check([ref["revision"], value["digest"]] == row["inputs"][name], name)


def verify_result(group, row, case, data):
    label = row["case"]
    inputs = {k: data[v[1]] for k, v in row["inputs"].items()}
    output = {k: data[v[1]] for k, v in row["outputs"].items()}
    steps = row["stages"]
    check(inputs.keys() == case["inputs"].keys(), label)
    for k, v in case["inputs"].items():
        if group != "sets":
            check(
                digest(inputs[k]) == v["sha256"] and len(inputs[k]) == v["sizeBytes"], k
            )

    def doc(k):
        return json.loads(output[k])

    def intermediate(i, k):
        return data[steps[i]["outputs"][k][1]]

    if group == "lines":
        both = label == "change-two"
        check(
            output["merged_document"] == (b"A1\nB\nC1\n" if both else b"A1\nB\nC\n"),
            label,
        )
        check(
            output["merge_patch"]
            == (
                b"--- a/document\t\n+++ b/document\t\n@@ -3,1 +3,1 @@\n-C\n+C1\n"
                if both
                else b""
            ),
            label,
        )
        if row["variant"] == "b":
            report = doc("merge_report")
            check(report["status"] == "clean" and report["conflictCount"] == 0, label)
    elif group == "source":
        changes = [(x["path"], x["status"]) for x in doc("diff")]
        if label == "file-modify":
            check(
                changes == [("a.txt", "modified")]
                and b"-one\n+two\n" in output["patch"],
                label,
            )
        else:
            check(
                changes == [("a.txt", "deleted"), ("b.txt", "added")]
                and output["patch"].count(b"/dev/null") == 2,
                label,
            )
        check(b"keep.txt" not in output["patch"], label)
    elif group == "contract":
        d = doc("diff")
        add = label == "books-add"
        check(
            d["added"] == (["GET /authors"] if add else [])
            and d["removed"] == ([] if add else ["GET /books"]),
            label,
        )
        check(
            not d["changed"]
            and d["unchanged"] == int(add)
            and (b"GET /authors" if add else b"GET /books") in output["report"],
            label,
        )
    elif group == "reports":
        d = doc("diff")
        check(
            d["limitationsChanged"] == (label == "report-limit")
            and d["delta"]["limitations"] == int(label == "report-limit"),
            label,
        )
        check(
            d["sameBaselineAndProfile"]
            and "books → notes" in output["report"].decode(),
            label,
        )
    elif group in ("archive", "manifest", "provenance"):
        names = inputs.keys() - {"manifest"}
        if group == "archive":
            with zipfile.ZipFile(io.BytesIO(output["archive"])) as archive:
                check(
                    sorted(archive.namelist())
                    == ["artifacts/document", "artifacts/source", "manifest.json"],
                    label,
                )
                check(
                    all(archive.read("artifacts/" + k) == inputs[k] for k in names),
                    label,
                )
                manifest = json.loads(archive.read("manifest.json"))
        elif group == "manifest":
            manifest = doc("manifest")
        if group != "provenance":
            check(manifest["runId"] == row["run"], label)
            exact(manifest["entries"], row, names)
        if group != "manifest":
            report = (
                doc("provenance")
                if group == "provenance"
                else json.loads(intermediate(0, "report"))
            )
            check(report["status"] == "matched", label)
            exact(report["compared"], row, names)
            if group == "archive":
                exact({"manifest": report["manifest"]}, row, ["manifest"])
            else:
                check(report["manifestRunId"] == "provided", label)
    elif group == "sets":
        # The local fork rewrites the descriptor references. Compare the output
        # with the original Project descriptors, including revision and scope.
        expected = [
            item
            for v in case["inputs"].values()
            for item in json.loads(data[v["sha256"]])["materials"]
        ]
        items = doc("materials")["materials"]
        check(
            len(items) == (3 if label == "overlap" else 2)
            and all(t in items for t in expected)
            and all(t in expected for t in items),
            label,
        )
        check(len({t["ref"]["revision"] for t in items}) == len(items), label)
    elif group == "overlay":
        check(
            output["state"]
            == read(FIXTURES / "workspace-merged-state.json")["merged"].encode(),
            label,
        )
    elif group == "map":
        report = doc("sitemap_comparison")
        exact({k: report[k] for k in inputs}, row, inputs)
        routes = {t["path"] for t in report["summary"]["differences"]}
        check(
            routes == set(json.loads(inputs["openapi"])["paths"])
            and len(doc("sitemap")["rules"]) == 3,
            label,
        )
    elif group in ("choose", "input"):
        fixture = read(FIXTURES / "research-selection.json")[int(label[-1])]
        d = doc("decision")
        check(
            [d["kind"] + " " + d["choice"], d["reason"]]
            == fixture["expected"]["adaptive"],
            label,
        )
        if group == "input":
            check(
                intermediate(0, "collected")
                == case["parameters"]["collected"].encode(),
                label,
            )
    elif group == "append":
        check(
            doc("proposals")
            == read(FIXTURES / "research-observation.json")[int(label[-1])]["expected"],
            label,
        )
    elif group == "forecast":
        d = doc("tree")
        check(len(d["nodes"]) == 4 and len(d["hypotheses"]) == 3, label)
        checks = d["constraints"] + d["sources"][0]["checks"]
        check(
            [q["predictions"] for q in checks] == [[1, 0, 0], [1, 1, 0], [1, 0, 1]],
            label,
        )
    elif group == "predict":
        d = doc("tree")
        check(all(d[k + "Digest"] == digest(v) for k, v in inputs.items()), label)
        check(
            "outside" in d["checks"][0]["predictions"]["H4"]
            and "unknown" in d["checks"][2]["predictions"]["H4"],
            label,
        )
        check(
            d["versions"][3]["parent"] == "H1" and d["versions"][3]["revision"] == 4,
            label,
        )
    elif group == "facts":
        for key in ["facts", "evidence"]:
            check(
                doc(key)["rows"] == []
                and doc(key)["treeDigest"] == digest(inputs["tree"]),
                key,
            )
    elif group == "frontier":
        d = doc("frontier")
        check(
            d["treeDigest"] == digest(inputs["tree"])
            and d["active"] == ["member", "amount"]
            and d["rank"][0]["supportPpm"] == 853018
            and d["excluded"] == ["member"],
            label,
        )
    elif group in ("compare", "update"):
        comparison = intermediate(0, "comparison")
        d = json.loads(comparison)
        check(
            d["treeDigest"] == digest(inputs["tree"])
            and d["kind"] == "verify"
            and d["choice"] == "boundary"
            and d["observations"] == 0,
            label,
        )
        if group == "compare":
            check(comparison == output["comparison"], label)
        else:
            state = doc("state")
            check(
                state["turn"] == 0
                and state["sourceDigest"] == digest(inputs["source"]),
                label,
            )
            seed = state["seed"]
            exact(
                {k: seed[k] for k in ("tree", "selection")}, row, ["tree", "selection"]
            )
            check(seed["comparison"]["digest"] == digest(comparison), label)
    elif group == "next":
        d = doc("result")
        check(
            (d["kind"], d["action"], d["target"])
            == ("execute", "second", "boundary@1"),
            label,
        )
        exact({k: d[k] for k in inputs}, row, inputs)
        check(
            len(steps) == 5 and intermediate(0, "decision") == output["result"], label
        )
        check(
            all(intermediate(i, "copied") == output["result"] for i in range(1, 5)),
            label,
        )
    else:
        raise ValueError(group)


def verify_ordinary(evidence, data):
    runs = evidence["ordinary"]
    live = evidence["published"]

    def output(key, slot):
        return json.loads(data[runs[key]["outputs"][slot][1]])

    for n in (1, 2, 3):
        prefix = f"produce-{n}"
        result = {"part": n, "units": 3}
        check(output(prefix, "merged_document") == result, prefix)
        for version in (1, 3):
            key = f"rebase-{n}-{version}"
            review = output(key, "rebase_report")
            check(
                review["status"] == "clean"
                and review["sourceRun"] == runs[prefix]["run"],
                key,
            )
            check(output(key, "rebased_document") == result, key)
        key = f"apply-{n}"
        report = output(key, "apply_report")
        check(
            report["published"]["revision"] == live[key][0]
            and json.loads(data[live[key][1]]) == result,
            key,
        )
        check(
            report["sourceRun"] == runs[prefix]["run"]
            and report["source"]["digest"] == live[key][1],
            key,
        )
        key = f"map-check-{n}"
        published = output(key + "-apply", "sitemap_publication")["publication"]
        check(
            published["revision"] == live[key][0]
            and len(output(key, "sitemap")["rules"]) == 3,
            key,
        )
        check(
            len(json.loads(data[live[key][1]])["rules"]) == 3
            and f"/edition{n}".encode() in data[live[key][1]],
            key,
        )
    for name, total in (("one", 1), ("two", 2)):
        key = "work-check-book-" + name
        work = output(key, "work")
        check(not work["gaps"] and len(work["work"]) == total, key)
        check(
            len({it["key"] for it in work["work"]}) == total
            and all(
                it["workflow"] == "catalog"
                and it["inputs"]["openapi"]["digest"]
                == runs[key]["inputs"]["openapi"][1]
                for it in work["work"]
            ),
            key,
        )
    expected = {
        "map-stale": "sitemap_conflict",
        "pilot-work-a": "not_found",
        "pilot-observe-a": "invalid_request",
    }
    for i in (1, 2, 3):
        expected[f"stale-{i}"] = "conflict"
        for k in ("memory", "registry", "publish"):
            expected[f"reject-{k}-{i}"] = "invalid_request"
    check(
        len(runs) == 57
        and {k for k, t in runs.items() if t["state"] != "succeeded"}
        == expected.keys(),
        "ordinary denominator",
    )
    for k, code in expected.items():
        t = runs[k]
        (attempt,) = t["stages"]
        check(
            t["state"] == "failed"
            and not t["outputs"]
            and attempt["code"] == code
            and not attempt["retryable"],
            k,
        )


def history(evidence, data):
    previous = read(HISTORY / "json-merge-20261215.json")
    check(
        previous["experiment"]["summary"]["conclusion"] == "inconclusive",
        "JSON verdict",
    )
    check(len(previous["members"]) == 72, "JSON denominator")
    valid = evidence["historicalValidation"]
    docs = {
        r["runId"]: r for r in previous["members"] if r["correct"] and r["arm"] == "a"
    }
    check(len(valid) == 18 and docs.keys() == valid.keys(), "validation coverage")
    for rid, row in docs.items():
        report = json.loads(data[valid[rid][1]])
        check(
            "validate" in row["stages"]
            and report["status"] == "valid"
            and report["document"]["digest"] == digest(row["document"].encode()),
            rid,
        )
    check(
        sum(
            r["arm"] == "b" and r["patchReplays"] and r["correct"]
            for r in previous["members"]
        )
        == 36,
        "JSON merge",
    )
    markdown = read(HISTORY / "markdown-selection-20261215.json")
    check(
        len(markdown["managed"]) == 48
        and Counter(
            r["arm"]
            for r in markdown["managed"]
            if r["correct"] and digest(r["document"].encode()) == r["outputSha256"]
        )
        == {"a": 24, "b": 24},
        "Markdown assembly",
    )
    old = evidence["cancelledBeforeStart"]
    check(
        old["previousState"] == "ready"
        and old["state"] == "cancelled"
        and not old["startedAt"]
        and not old["deletionRequestedAt"]
        and old["expectedMembers"] == 12
        and not any(r["submitted"] for r in old["summary"]["counts"].values()),
        "retired plan",
    )
    return {"document-validate@1", "json-merge@1", *markdown["operations"].values()}


def verify(evidence, data):
    successful = Counter()
    errors = Counter()
    all_runs = set()

    def trace(row):
        rid = row["run"]
        check(rid not in all_runs and row["stages"], rid)
        all_runs.add(rid)
        mapping = evidence["workflows"][row["workflow"]]
        for stage in row["stages"]:
            op = stage["operation"]
            check(mapping[stage["stage"]] == op, rid)
            if stage["state"] == "succeeded":
                successful[op] += 1
            else:
                errors[op] += 1
        for items in [
            row["inputs"],
            row["outputs"],
            *(s.get("outputs", {}) for s in row["stages"]),
        ]:
            for revision, key in items.values():
                check(revision and key in data, rid)

    check(len(evidence["experiments"]) == 20, "series")
    pairs = set()
    experiments = set()
    series_ids = set()
    required = {
        "models",
        "runtime-config",
        "sampling",
        "scorers",
        "skills",
        "source",
        "tasks",
        "tools",
    }
    for group, record in evidence["experiments"].items():
        x = record["experiment"]
        board = record["board"]
        series = record["series"]
        plan = record["plan"]
        check(
            x["experimentId"] not in experiments
            and series["seriesId"] not in series_ids,
            group,
        )
        experiments.add(x["experimentId"])
        series_ids.add(series["seriesId"])
        check(
            series["experimentId"] == board["experimentId"] == x["experimentId"]
            and series["seriesId"] == board["seriesId"]
            and series["dataset"] == plan["dataset"]
            and series["experimentCount"] == 1
            and series["projectId"] == evidence["workspace"]
            and (board["a"] != board["b"]) == (group in {"lines", "compare"}),
            group,
        )
        check(
            x["projectId"] == evidence["workspace"]
            and x["state"] == "finished"
            and x["freshness"] == "current"
            and not x["deletionRequestedAt"]
            and x["viewSnapshot"] == board["viewSnapshot"],
            group,
        )
        check(
            plan["repetitions"] == 3
            and plan["budgets"]["maxInFlight"] == 1
            and plan["order"]["kind"] == "alternating",
            group,
        )
        check(
            set(plan["caseIds"]) == record["cases"].keys()
            and all(v["selector"] == board[v["id"]] for v in plan["variants"]),
            group,
        )
        n = len(record["cases"]) * 3
        readiness = record["readiness"]
        check(
            {p["dimension"] for p in readiness["pins"] if p["requiredEqual"]}
            == set(plan["comparison"]["requiredEqual"])
            == required
            and all(
                p["status"] == "equal" for p in readiness["pins"] if p["requiredEqual"]
            )
            and {
                p["dimension"] for p in readiness["pins"] if p["status"] == "different"
            }
            <= set(plan["comparison"]["allowedDifferences"])
            and {a["variantId"]: a["eligible"] for a in readiness["arms"]}
            == {"a": n, "b": n},
            group,
        )
        total = board["total"]
        for arm in ("a", "b"):
            counts = x["summary"]["counts"][arm]
            check(
                counts["expected"]
                == counts["eligible"]
                == counts["submitted"]
                == counts["terminal"]
                == counts["endToEndPassed"]
                == total[arm]["passed"]
                == n
                and counts["conflicting"] == counts["missing"] == 0,
                group,
            )
        check(
            total["count"] == total["both"] == total["timed"] == n
            and not total["miss"]
            and not total["priced"]
            and not total["unresolved"]
            and not total["gain"]
            and not total["lost"],
            group,
        )
        check(
            x["summary"]["conclusion"] == "pass"
            and len(record["results"]) == x["expectedMembers"] == 2 * n
            and record["cost"]["total"]["executions"] == 2 * n
            and x["observedTokens"] == 0
            and record["cost"]["total"]["basis"] == "none"
            and record["cost"]["total"]["coverage"] == "unavailable"
            and record["cost"]["total"]["amount"] is None
            and not record["cost"]["total"]["pending"]
            and record["cost"]["total"]["priced"] == 0,
            group,
        )
        idx = {}
        for row in record["results"]:
            trace(row)
            identity = (row["case"], row["sample"], row["variant"])
            check(
                identity not in idx
                and row["assessment"] == "pass"
                and row["state"] == "succeeded"
                and not row["priced"]
                and row["workflow"] == board[row["variant"]],
                identity,
            )
            idx[identity] = row["pair"]
            verify_result(group, row, record["cases"][row["case"]], data)
        for cid in record["cases"]:
            for sample in (1, 2, 3):
                pid = idx[cid, sample, "a"]
                check(pid not in pairs and pid == idx[cid, sample, "b"], pid)
                pairs.add(pid)
    check(
        len(pairs) == 99 and len(all_runs) == 198 and not errors, "managed denominator"
    )
    managed = set(successful)
    prior = history(evidence, data) - managed
    ordinary = evidence["ordinary"]
    check(
        Counter(t["state"] for t in ordinary.values())
        == {"succeeded": 42, "failed": 15},
        "ordinary outcomes",
    )
    for row in ordinary.values():
        trace(row)
    verify_ordinary(evidence, data)
    extra = set(successful) - managed - prior
    refusal = set(errors) - set(successful)
    usage = evidence["operationUsage"]["rows"]
    check(
        len(usage) == len(evidence["catalog"]) == 35
        and {t["ref"] for t in usage}
        == set(evidence["catalog"])
        == managed | prior | extra | refusal,
        "catalog",
    )
    check(
        (len(managed), len(prior), len(extra), len(refusal)) == (24, 4, 4, 3),
        "coverage",
    )
    for t in usage:
        k = t["ref"]
        check(successful[k] == t["succeeded"] and errors[k] == t["errors"], k)
    return f"{len(pairs)} pairs, {len(ordinary)} ordinary Runs, {len(managed)} current + {len(prior)} historical Managed, {len(extra)} ordinary-only, {len(refusal)} refusal-only"


if __name__ == "__main__":
    print(verify(read(HERE / "evidence.json"), payloads()))
