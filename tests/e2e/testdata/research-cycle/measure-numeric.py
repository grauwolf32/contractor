"""Neutral test adapter: sum the selected bounded numeric sample."""

import hashlib
import json
from pathlib import Path



def read(path):
    with Path(path).open("rb") as source:
        raw = source.read(32769)
    if len(raw) > 32768:
        raise ValueError("input too large")
    return raw


manifest = json.loads(read("handoff/manifest.json"))
if manifest["schema"] != "contractor.artifact-manifest.v1":
    raise ValueError("invalid handoff")
documents = {}
for name in ("proposals", "decision"):
    raw = read("handoff/artifacts/" + name)
    pin = manifest["entries"][name]
    if (pin["digest"] != "sha256:" + hashlib.sha256(raw).hexdigest()
            or pin["sizeBytes"] != len(raw) or pin["mediaType"] != "application/json"
            or not pin["ref"]["revision"]):
        raise ValueError("changed handoff")
    documents[name] = json.loads(raw)
decision, proposals = documents["decision"], documents["proposals"]
if (decision["kind"] != "observe" or len(proposals["observations"]) >= 8
        or decision["choice"] not in {row["id"] for row in proposals["checks"]}):
    raise ValueError("no permitted measurement")
samples = json.loads(read("driver/samples.json"))
value = sum(samples[decision["choice"]])
Path("measurement.json").write_text(json.dumps({
    "schema": "contractor.research.measurement.v1",
    "id": decision["choice"], "observed": value,
}, sort_keys=True, separators=(",", ":")))
print("READY")
