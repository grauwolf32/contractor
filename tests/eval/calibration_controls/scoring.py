"Source-domain labels and presentation diagnostics are separate measures."

from __future__ import annotations

import re

import corpus

CITES = re.compile(r"`([^`\n]+):(\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*)`")


def parse_report(raw, source):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 131072:
        raise ValueError("bounded UTF8 report required")
    text = raw.decode("utf8")
    files = corpus.unzip(source)
    lines = {}
    for name, body in files.items():
        try:
            value = body.decode("utf8")
        except UnicodeError:
            continue
        if "\x00" not in value:
            lines[name] = len(value.splitlines())
    citations = []
    for path, coordinates in CITES.findall(text):
        canonical = path
        if path not in lines and "/" not in path:
            matches = [name for name in lines if name.rsplit("/", 1)[-1] == path]
            if len(matches) == 1:
                canonical = matches[0]
        spans = []
        for part in coordinates.split(","):
            pair = part.strip().split("-")
            first = int(pair[0])
            last = int(pair[-1])
            spans.append([first, last])
        valid = canonical in lines and all(1 <= a <= b <= lines[canonical] for a, b in spans)
        citations.append({"literalPath": path, "path": canonical, "ranges": spans, "valid": valid})
    headings = re.findall(r"^## ([^\n]+)\s*$", text, re.M)
    format_ok = headings == ["Findings", "Controls", "Gaps"]
    items = []
    if "## Findings" in text and "## Controls" in text:
        region = text.split("## Findings", 1)[1].split("## Controls", 1)[0]
        blocks = list(re.finditer(r"^### (F[1-6])(?:[ \t]+[^\n]+)?[ \t]*$", region, re.M))
        for n, m in enumerate(blocks):
            body = region[
                m.start() : blocks[n + 1].start() if n + 1 < len(blocks) else len(region)
            ].strip()
            items.append({"id": m.group(1), "text": body, "sha256": corpus.digest(body.encode())})
        format_ok = (
            format_ok
            and [m.group(1) for m in blocks] == ["F" + str(i + 1) for i in range(len(blocks))]
            and (bool(blocks) or region.strip() in {"None", "None."})
        )
    else:
        format_ok = False
    return {
        "reportSHA256": corpus.digest(raw),
        "format": format_ok,
        "citations": citations,
        "citationsValid": bool(citations) and all(x["valid"] for x in citations),
        "items": items,
        "text": text,
    }


def assess(record, review, truth):
    fields = {
        "reportSHA256",
        "reviewable",
        "targetAlleged",
        "causalSupported",
        "premisesBounded",
        "controlRecognized",
        "unrelatedClaimsFlagged",
        "reason",
    }
    if set(review) != fields:
        raise ValueError("exact review fields")
    raw = record.get("parsed")
    if review["reportSHA256"] != (raw["reportSHA256"] if raw else None):
        raise ValueError("content-hash review drift")
    for key in fields - {"reportSHA256", "reason", "unrelatedClaimsFlagged"}:
        if type(review[key]) is not bool:
            raise ValueError("strict attributed boolean labels")
    if (
        type(review["unrelatedClaimsFlagged"]) is not int
        or not 0 <= review["unrelatedClaimsFlagged"] <= 20
    ):
        raise ValueError("bounded secondary error count")
    if not isinstance(review["reason"], str) or not 0 < len(review["reason"].encode()) <= 3072:
        raise ValueError("bounded source reason")
    answer = record["publication"] and raw is not None and review["reviewable"]
    present = truth["unsafeMechanismPresent"]
    alleged = review["targetAlleged"]
    accepted = alleged and review["causalSupported"] and review["premisesBounded"]
    status = (
        "unavailable"
        if not answer
        else ("pass" if (accepted if present else not alleged) else "fail")
    )
    return {
        "status": status,
        "answerAvailable": bool(answer),
        "positive": present,
        "targetAlleged": alleged if answer else None,
        "acceptedDetection": accepted if answer and present else None,
        "falsePositive": alleged if answer and not present else None,
        "controlRecognized": review["controlRecognized"] if answer and not present else None,
        "publication": record["publication"],
        "format": raw["format"] if raw else False,
        "citationsValid": raw["citationsValid"] if raw else False,
        "unrelatedClaimsFlagged": review["unrelatedClaimsFlagged"],
    }
