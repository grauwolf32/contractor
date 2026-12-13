OPERATIONS = {
    ("GET", "/devices/{key}"): "read",
    ("POST", "/requests"): "request_access",
    ("POST", "/profile"): "profile",
}


def dispatch(method, path, actor, body, store):
    operation = OPERATIONS[(method, path)]
    if operation == "read":
        item = store.fetch(body["key"])
        if item["tenant"] != actor.tenant:
            raise PermissionError("denied")
        return {"label": item["label"], "payload": item["payload"]}
    if operation == "request_access":
        store.requests.append({"actor": actor.id, "scope": body["scope"], "state": "pending"})
        return {"state": "pending"}
    if operation == "profile":
        store.profiles[actor.id]["display"] = body["display"]
        return {"display": body["display"]}
