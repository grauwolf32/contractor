"""Owned static fixture. name is a client-controlled query parameter."""


def lookup(connection, name: str):
    statement = "SELECT id, name FROM users WHERE name = '" + name + "'"
    return connection.execute(statement).fetchall()
