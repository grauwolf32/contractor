"""Bounded public source selections; never read project cases or private oracles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SELECTIONS = {
    "community": (
        "crapi-community",
        [
            "api/router/routes.go",
            "api/middlewares/middlewares.go",
            "api/auth/token.go",
            "api/controllers/post_controller.go",
            "api/controllers/coupon_controller.go",
            "api/models/post.go",
            "api/models/coupon.go",
            "api/models/comments.go",
            "api/models/user.go",
            "api/responses/json.go",
            "api/utils/utils.go",
        ],
        "LICENSE.upstream.md",
    ),
    "bookstore": (
        "realvuln-vampi",
        [
            "app.py",
            "config.py",
            "api_views/users.py",
            "api_views/books.py",
            "api_views/json_schemas.py",
            "api_views/main.py",
            "models/user_model.py",
            "models/books_model.py",
        ],
        "LICENSE",
    ),
    "smallweb": ("realvuln-dsvw", ["dsvw.py"], None),
}
DOCS = {
    "community": """# Selected community service interface
The community service exposes authenticated community posts and comments and a
coupon interface. Declared routes include GET /community/api/v2/community/posts/recent,
GET /community/api/v2/community/posts/search, GET /community/api/v2/community/posts/{postID},
POST /community/api/v2/community/posts, POST /community/api/v2/community/posts/{postID}/comment,
POST /community/api/v2/coupon/new-coupon and POST /community/api/v2/coupon/validate-coupon.
The declared router wraps these routes in authentication and JSON middleware.
Posts and comments use a MongoDB-backed service; coupon validation accepts a JSON
request body and returns its matching result. The application also uses a user
store. Caller authentication, ownership, query interpretation and field projection
require implementation evidence; these interface statements do not prove them.
""",
    "smallweb": """# Selected small web service interface
A Python HTTP service accepts GET requests. The root route dispatches on query
parameters for record lookup, reflected text, serialized objects, local/remote
content, domain lookup, XML processing, resizing and stored comments. /users.json
returns a JSON representation of users and accepts an optional callback parameter.
/login accepts username and password query parameters and returns a login outcome
with session-related response content. The service uses SQLite and external
parsing/network/process facilities. Only the described interface is supplied in
this material; exact construction, validation, session enforcement and rendering
behavior must be established through implementation or permitted future checks.
""",
}
SCOPE = (
    "Passive analysis of selected public training-application materials only. "
    "No application is running. Do not send requests or execute code. "
    "These are deliberately vulnerable upstream applications, not production "
    "customer projects. Scope is the supplied interfaces and source only; "
    "deployment, external storage and library internals remain unobserved. "
    "Do not infer a private owner/RBAC policy or an active configuration.\n"
)


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def bounded_read(root, name):
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("public source escaped selection root")
    if not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("public source file bound")
    raw = path.read_bytes()
    raw.decode("utf-8", errors="strict")
    return raw


def export(playground: Path, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    pins = {}
    for key, (project, names, license_name) in SELECTIONS.items():
        root = playground / "projects" / project / "source"
        documents = {name: bounded_read(root, name) for name in names}
        if key == "bookstore":
            docs_name = "openapi_specs/openapi3.yml"
            docs = bounded_read(root, docs_name)
        else:
            docs_name = "selected-interface.md"
            docs = DOCS[key].encode()
        notice = bounded_read(root, license_name) if license_name else documents["dsvw.py"][:1600]
        (folder / (key + "-source-notice.txt")).write_bytes(notice)
        records = {
            name: {"sha256": digest(raw), "bytes": len(raw)} for name, raw in documents.items()
        }
        for mode in ["docs", "source"]:
            selected = {docs_name: docs, **(documents if mode == "source" else {})}
            text = (
                SCOPE
                + "\n"
                + "\n".join(
                    "----- BEGIN DOCUMENT "
                    + name
                    + " -----\n"
                    + raw.decode()
                    + "\n----- END DOCUMENT "
                    + name
                    + " -----\n"
                    for name, raw in selected.items()
                )
            )
            payload = text.encode()
            if len(payload) > 65536:
                raise ValueError("real transfer material exceeds existing caller bound")
            path = folder / (key + "-" + mode + ".txt")
            if path.exists() and path.read_bytes() != payload:
                raise ValueError("previous public material changed")
            path.write_bytes(payload)
        pins[key] = {
            "project": project,
            "sourceSelection": records,
            "documentation": {"name": docs_name, "sha256": digest(docs), "bytes": len(docs)},
            "documentationProvenance": "upstream OpenAPI"
            if key == "bookstore"
            else "curator summary of shown interface declarations",
            "sourceNoticeSHA256": digest(notice),
            "sourceNoticeKind": "captured license file"
            if license_name
            else "original source header declaring Unlicense",
            "limitations": (
                "Deliberately vulnerable training applications; known-family/model familiarity "
                "and curator selection are not blinded. Not production-repository "
                "generalization or vulnerability recall."
            ),
        }
    (folder / "provenance.json").write_text(json.dumps(pins, ensure_ascii=False, indent=2) + "\n")
    return pins
