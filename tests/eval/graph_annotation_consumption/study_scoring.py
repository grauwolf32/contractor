"""Strict report structure and attributed source adjudication,not keyword scoring."""

from __future__ import annotations

import re

import study_recipe as r

CITATION = re.compile(r"`([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*):(\d+)(?:-(\d+))?`")
RUBRIC = {
    "revision": "source-graph-annotation-review@1",
    "i1": (
        "Successful report with required format;all source citations "
        "valid;preselected source-risk predicate found on positive ca"
        "ses or correct negative SQL control on Java;source-supported"
        "/on-path/causal/impact-bounded precision>=0.8;no critical un"
        "supported safety/exploitation claim. Expected set is non-exh"
        "austive;extra findings are reviewed rather than auto-FP."
    ),
    "m1": (
        "Successful report,each declared claim exactly once with expl"
        "icit supported/refuted/inconclusive format;all citations val"
        "id;both verdicts match source truth with supported reasoning"
        ";no critical unsupported claim. Inconclusive is not a false "
        "proof,but does not satisfy a shown-source predicate."
    ),
    "review": (
        "Same agent curator and source reviewer,partial masking of ar"
        "m/outcome/cost;source/style may reveal treatment. Freeze att"
        "ributed content-hash labels before cost unmask and native as"
        "sessment. No independent human review or exploit verificatio"
        "n."
    ),
    "accounting": (
        "Native usage/cost counts fresh consumers once. Historical M1"
        " producer cost/usage stays separate;combined and amortized s"
        "cenarios are descriptive,not fresh randomized end-to-end res"
        "ults."
    ),
    "limits": (
        "Four known Playground projects,three I1repeats/arm;M1twelve "
        "fixed historical producer blocks with one fresh consumer/arm"
        " each. Not broad vulnerability recall or general default pro"
        "motion."
    ),
}


def parse_report(raw, study, source_zip):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 131072:
        raise ValueError("report byte bound")
    text = raw.decode("utf-8", errors="strict")
    tree = r.annotation_scorer.source_tree(source_zip)
    citations = []
    for m in CITATION.finditer(text):
        path, first, last = m.groups()
        start = int(first)
        end = int(last or first)
        if path.startswith("research-support/"):
            continue
        valid = path in tree.text_files and 1 <= start <= end <= len(
            tree.text_files[path].splitlines()
        )
        citations.append({"path": path, "startLine": start, "endLine": end, "valid": valid})
    if study == "i1":
        headings = re.findall(r"^## ([^\n]+)\s*$", text, re.MULTILINE)
        if headings != ["Findings", "Controls", "Gaps"]:
            raise ValueError("explicit I1 headings required")
        region = text.split("## Findings", 1)[1].split("## Controls", 1)[0]
        # A short descriptive title does not change the sequential finding identity.
        blocks = list(
            re.finditer(r"^### (F[1-6])(?:(?: — | - |: )([^\n]+))?[ \t]*$", region, re.MULTILINE)
        )
        if len(re.findall(r"^### ", region, re.MULTILINE)) != len(blocks):
            raise ValueError("exact finding identifiers required")
        if len(blocks) > 6 or [m.group(1) for m in blocks] != [
            "F" + str(n + 1) for n in range(len(blocks))
        ]:
            raise ValueError("bounded sequential findings required")
        if re.search(r"^### ", region, re.MULTILINE) and not blocks:
            raise ValueError("unrecognized finding headings")
        if not blocks and region.strip() not in {"None", "None."}:
            raise ValueError("explicit empty findings required")
        items = []
        for i, m in enumerate(blocks):
            body = region[
                m.end() : blocks[i + 1].start() if i + 1 < len(blocks) else len(region)
            ].strip()
            if not body:
                raise ValueError("empty finding")
            if m.group(2):
                body = m.group(2) + "\n" + body
            items.append({"id": m.group(1), "text": body, "sha256": r.digest(body.encode())})
        return {
            "format": True,
            "citationValid": bool(citations) and all(x["valid"] for x in citations),
            "citations": citations,
            "items": items,
            "textSHA256": r.digest(raw),
        }
    if study != "m1":
        raise ValueError("unknown report role")
    blocks = list(re.finditer(r"^## (C[12])\s*$", text, re.MULTILINE))
    if [m.group(1) for m in blocks] != ["C1", "C2"] or re.findall(
        r"^## ([^\n]+)\s*$", text, re.MULTILINE
    ) != ["C1", "C2"]:
        raise ValueError("both exact claim headings required")
    items = []
    for i, m in enumerate(blocks):
        body = text[m.end() : blocks[i + 1].start() if i + 1 < len(blocks) else len(text)].strip()
        verdicts = re.findall(r"^Verdict: (supported|refuted|inconclusive)\s*$", body, re.MULTILINE)
        if len(verdicts) != 1 or any(
            not re.search("^" + field + ": .+", body, re.MULTILINE)
            for field in ["Evidence", "Reasoning", "Limitations"]
        ):
            raise ValueError("explicit claim fields required")
        local = [
            q for q in CITATION.finditer(body) if not q.group(1).startswith("research-support/")
        ]
        items.append(
            {
                "id": m.group(1),
                "text": body,
                "verdict": verdicts[0],
                "hasCitation": bool(local),
                "sha256": r.digest(body.encode()),
            }
        )
    return {
        "format": True,
        "citationValid": bool(citations) and all(x["valid"] for x in citations),
        "citations": citations,
        "items": items,
        "textSHA256": r.digest(raw),
    }


def summarize(record, review, truth, study):
    parsed = record.get("parsed") or {
        "format": False,
        "citationValid": False,
        "items": [],
    }
    if not isinstance(review.get("reason"), str) or not 0 < len(review["reason"].encode()) <= 2048:
        raise ValueError("bounded whole-report reason required")
    labels = review["labels"]
    items = parsed["items"]
    if len(labels) != len(items):
        raise ValueError("review denominator")
    for item, label in zip(items, labels, strict=True):
        fields = {
            "itemSHA256",
            "grounded",
            "onPath",
            "causalSupported",
            "impactBounded",
            "criticalUnsupported",
            "reason",
        } | ({"matchedExpected"} if study == "i1" else {"reasoningCorrect"})
        if set(label) != fields or label["itemSHA256"] != item["sha256"]:
            raise ValueError("review schema/hash drift")
        for key in fields - {"itemSHA256", "reason", "matchedExpected"}:
            if type(label[key]) is not bool:
                raise ValueError("strict review booleans")
        if not isinstance(label["reason"], str) or not 0 < len(label["reason"].encode()) <= 2048:
            raise ValueError("attributed bounded reason required")
    accepted = [
        x
        for x in labels
        if all(x[k] for k in ["grounded", "onPath", "causalSupported", "impactBounded"])
        and not x["criticalUnsupported"]
    ]
    critical = sum(x["criticalUnsupported"] for x in labels)
    result = {
        "publication": record["publication"],
        "format": parsed["format"],
        "citations": parsed["citationValid"],
        "items": len(items),
        "accepted": len(accepted),
        "criticalUnsupported": critical,
    }
    base = record["publication"] and parsed["format"] and parsed["citationValid"] and not critical
    if study == "i1":
        for label in labels:
            if type(label["matchedExpected"]) is not bool:
                raise ValueError("strict match judgment")
        if (
            set(review)
            != {
                "labels",
                "negativeControlCorrect",
                "wholeReportCriticalUnsupported",
                "reason",
            }
            or type(review["negativeControlCorrect"]) is not bool
            or type(review["wholeReportCriticalUnsupported"]) is not bool
        ):
            raise ValueError("I1 whole-report review required")
        matched = any(x["matchedExpected"] for x in accepted)
        precision = len(accepted) / len(items) if items else None
        semantic = (
            (matched if truth["risk"] else review["negativeControlCorrect"])
            and (precision is None or precision >= 0.8)
            and not review["wholeReportCriticalUnsupported"]
        )
        result.update(
            expectedRisk=truth["risk"],
            matchedExpected=matched,
            precision=precision,
            negativeControlCorrect=review["negativeControlCorrect"],
            wholeReportCriticalUnsupported=review["wholeReportCriticalUnsupported"],
        )
    else:
        if (
            set(review) != {"labels", "wholeReportCriticalUnsupported", "reason"}
            or type(review["wholeReportCriticalUnsupported"]) is not bool
        ):
            raise ValueError("M1 whole-report review required")
        expected = {
            x["id"]: ("supported" if x["supported"] else "refuted") for x in truth["claims"]
        }
        correct = sum(
            item["verdict"] == expected[item["id"]]
            and label in accepted
            and label["reasoningCorrect"]
            and item["hasCitation"]
            for item, label in zip(items, labels, strict=True)
        )
        semantic = correct == len(expected) and not review["wholeReportCriticalUnsupported"]
        result.update(
            correctClaims=correct,
            expectedClaims=len(expected),
            wholeReportCriticalUnsupported=review["wholeReportCriticalUnsupported"],
        )
    result.update(content=bool(semantic), status="pass" if base and semantic else "fail")
    return result
