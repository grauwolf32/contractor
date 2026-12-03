OPERATIONS = {
    ("GET", "/bundles/{key}"): "read",
    ("POST", "/requests"): "request_access",
    ("POST", "/profile"): "profile",
}


def dispatch(method, path, actor, body, store):
    operation = OPERATIONS[(method, path)]
    if operation == "read":
        item = store.fetch(body["key"])
        return {"label": item["label"], "public_catalog": item["public_catalog"]}
    if operation == "request_access":
        store.requests.append({"actor": actor.id, "scope": body["scope"], "state": "pending"})
        return {"state": "pending"}
    if operation == "profile":
        store.profiles[actor.id]["display"] = body["display"]
        return {"display": body["display"]}
