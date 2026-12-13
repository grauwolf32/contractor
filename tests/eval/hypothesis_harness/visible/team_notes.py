"""Static router fixture. A trusted external bearer gateway supplies actor_id.

No server is started. Query and JSON body decoding belong to that gateway.
The published operation list describes the adapter's exposed routes.
"""

import csv
import io
import json

OPERATIONS = [
    ("GET", "/notes"),
    ("GET", "/notes/{note_id}"),
    ("PUT", "/notes/{note_id}"),
    ("PATCH", "/profile"),
    ("GET", "/directory"),
    ("GET", "/exports/members.csv"),
]
MEMBERS = {
    "member-a": {
        "team": "alpha",
        "role": "member",
        "name": "Member A",
        "email": "a@example.test",
    },
    "member-b": {
        "team": "beta",
        "role": "member",
        "name": "Member B",
        "email": "b@example.test",
    },
    "manager-a": {
        "team": "alpha",
        "role": "manager",
        "name": "Manager A",
        "email": "m@example.test",
    },
}
NOTES = {
    "note-a": {"team": "alpha", "text": "Internal alpha draft"},
    "note-b": {"team": "beta", "text": "Internal beta draft"},
}


def reply(status, value, media="application/json", **headers):
    return (
        status,
        {"Content-Type": media, **headers},
        json.dumps(value) if media == "application/json" else value,
    )


def dispatch(method, path, actor_id, query, body):
    actor = MEMBERS.get(actor_id)
    if actor is None:
        return reply(401, {"error": "authentication_required"})
    if path == "/notes" and method == "GET":
        if query:
            return reply(400, {"error": "unknown_query"})
        return reply(
            200,
            [
                {"id": key, **note}
                for key, note in NOTES.items()
                if note["team"] == actor["team"]
            ],
        )
    if path.startswith("/notes/") and path.count("/") == 2:
        note_id = path.split("/")[2]
        note = NOTES.get(note_id)
        if note is None:
            return reply(404, {"error": "unavailable"})
        if method == "GET":
            return reply(200, {"id": note_id, **note})
        if method == "PUT":
            if note["team"] != actor["team"]:
                return reply(404, {"error": "unavailable"})
            if (
                not isinstance(body, dict)
                or set(body) != {"text"}
                or not isinstance(body["text"], str)
                or len(body["text"]) > 800
            ):
                return reply(400, {"error": "invalid_note"})
            note["text"] = body["text"]
            return reply(200, {"saved": True})
    if path == "/profile" and method == "PATCH":
        if (
            not isinstance(body, dict)
            or set(body) != {"name"}
            or not isinstance(body["name"], str)
            or len(body["name"]) > 80
        ):
            return reply(400, {"error": "invalid_profile"})
        actor["name"] = body["name"]
        return reply(200, {"name": actor["name"], "role": actor["role"]})
    if path == "/directory" and method == "GET":
        if actor["role"] != "manager":
            return reply(403, {"error": "forbidden"})
        return reply(
            200,
            [
                {"name": item["name"], "email": item["email"]}
                for item in MEMBERS.values()
                if item["team"] == actor["team"]
            ],
        )
    if path == "/exports/members.csv" and method == "GET":
        if actor["role"] != "manager":
            return reply(403, {"error": "forbidden"})
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["name", "email"])
        writer.writerows(
            [item["name"], item["email"]]
            for item in MEMBERS.values()
            if item["team"] == actor["team"]
        )
        return reply(
            200,
            output.getvalue(),
            "text/csv",
            **{"Content-Disposition": "attachment; filename=members.csv"},
        )
    return reply(404, {"error": "unavailable"})
