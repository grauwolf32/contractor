"""No app startup or database: exact pinned expression-language behavior only."""

import json

import sqlalchemy as sa
from sqlalchemy.dialects import sqlite

sessions = sa.Table(
    "sessions", sa.MetaData(), sa.Column("id", sa.String), sa.Column("expired_at", sa.Integer)
)
first = sessions.c.id == "example-session"
actual = first and sessions.c.expired_at > 123
expected = sa.and_(first, sessions.c.expired_at > 123)
print(
    json.dumps(
        {
            "sqlalchemy": sa.__version__,
            "callsToModel": 0,
            "applicationsStarted": 0,
            "databasesCreated": 0,
            "equalityBoolean": bool(first),
            "pythonAndRetainsIdPredicate": actual is first,
            "actualSQL": str(sa.select(sessions).where(actual).compile(dialect=sqlite.dialect())),
            "intendedBothPredicatesSQL": str(
                sa.select(sessions).where(expected).compile(dialect=sqlite.dialect())
            ),
        },
        indent=2,
    )
)
if actual is not first:
    raise RuntimeError("pinned behavior changed;do not use inferred result")
