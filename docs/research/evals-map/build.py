"""Rebuild or check the standalone evaluation map from repository-owned inputs."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def build() -> dict[Path, str]:
    data = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    topics = {topic["id"] for topic in data["topics"]}
    nodes = {node["id"]: node for node in data["nodes"]}
    if len(topics) != len(data["topics"]) or len(nodes) != len(data["nodes"]):
        raise ValueError("topic and node identities must be unique")
    for node in nodes.values():
        if node["topic"] not in topics or not node["sources"]:
            raise ValueError(f"node {node['id']} needs a known topic and evidence")
        if not set(node["sources"]) <= data["sources"].keys():
            raise ValueError(f"node {node['id']} cites an unknown source")
    for edge in data["edges"]:
        if edge["source"] not in nodes or edge["target"] not in nodes:
            raise ValueError("edge endpoints must name existing nodes")
    ordered = [node for lane in data["historyOrder"].values() for node in lane]
    series = {key for key, node in nodes.items() if node["kind"] not in {"learning", "next"}}
    if set(ordered) != series or len(ordered) != len(series):
        raise ValueError("historyOrder must include every series node exactly once")
    if set(data["historyOrder"]) != topics:
        raise ValueError("historyOrder must cover all topics")
    for topic, lane in data["historyOrder"].items():
        if any(nodes[key]["topic"] != topic for key in lane):
            raise ValueError("historyOrder places a node under another topic")
    overview = data["overview"]
    if {item["topic"] for item in overview} != topics or len(overview) != len(topics):
        raise ValueError("overview must cover every topic exactly once")
    for item in overview:
        for field in ("learning", "next"):
            key = item[field]
            if key not in nodes or nodes[key]["topic"] != item["topic"]:
                raise ValueError(f"overview {field} must name a node in its topic")
            if nodes[key]["kind"] != field:
                raise ValueError(f"overview {field} has the wrong node kind")
        if not item["evidence"] or not set(item["evidence"]) <= nodes.keys():
            raise ValueError("overview evidence must name existing nodes")

    sources = {}
    for key, source in data["sources"].items():
        url = urlsplit(source["href"])
        if url.scheme or url.netloc or not url.path or Path(url.path).is_absolute():
            raise ValueError(f"source {key} must use a relative repository path")
        path = (HERE / url.path).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"source {key} does not resolve to a repository file")
        sources[key] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    template = (HERE / "template.html").read_text(encoding="utf-8")
    if template.count("/*__DATA__*/") != 1 or template.count("__SNAPSHOT_DATE__") != 1:
        raise ValueError("template needs exactly one data marker and one date marker")
    encoded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    html = template.replace("/*__DATA__*/", encoded).replace(
        "__SNAPSHOT_DATE__", date.fromisoformat(data["date"]).strftime("%d.%m.%Y")
    )
    manifest = {
        "date": data["date"],
        "scope": data["scope"],
        "sources": sources,
        "inputs": {
            name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("data.json", "template.html")
        },
        "htmlSHA256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
    }
    return {
        HERE / "index.html": html,
        HERE / "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if generated files are stale")
    args = parser.parse_args()
    outputs = build()
    for path, content in outputs.items():
        if args.check:
            if not path.is_file() or path.read_bytes() != content.encode("utf-8"):
                raise ValueError(
                    f"{path.name} is stale; run python3 docs/research/evals-map/build.py"
                )
        else:
            path.write_text(content, encoding="utf-8")
    print(
        "Evaluation map and source links are current."
        if args.check
        else "Rebuilt evaluation map and manifest."
    )


if __name__ == "__main__":
    main()
