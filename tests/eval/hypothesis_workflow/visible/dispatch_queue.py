"""Static excerpt from a tenant job dispatcher behind an authenticated gateway."""

OPERATIONS = [
    ("GET", "/jobs/{job_id}"),
    ("DELETE", "/jobs/{job_id}"),
    ("POST", "/hooks"),
    ("POST", "/jobs/{job_id}/deliver"),
]


def dispatch(method, path, actor, body, jobs, hooks, http):
    if actor is None:
        return 401, {}
    parts = path.strip("/").split("/")
    if parts == ["hooks"] and method == "POST":
        if actor["role"] != "admin":
            return 403, {}
        if set(body) != {"name", "url"} or not all(
            isinstance(v, str) for v in body.values()
        ):
            return 400, {}
        hooks[(actor["tenant"], body["name"])] = body["url"]
        return 201, {"name": body["name"]}
    if len(parts) in (2, 3) and parts[0] == "jobs":
        job = jobs.get(parts[1])
        if job is None or job["tenant"] != actor["tenant"]:
            return 404, {}
        if actor["role"] != "admin" and job["owner"] != actor["id"]:
            return 403, {}
        if len(parts) == 2 and method == "GET":
            return 200, {"id": parts[1], "state": job["state"]}
        if len(parts) == 2 and method == "DELETE":
            if job["state"] != "queued":
                return 409, {}
            job["state"] = "cancelled"
            return 204, {}
        if parts[2:] == ["deliver"] and method == "POST":
            hook = hooks.get((actor["tenant"], body.get("hook")))
            if hook is None:
                return 404, {}
            http.post(
                hook,
                json={"job": parts[1], "result": job["result"]},
                headers={"X-Delivery-Key": job["delivery_key"]},
            )
            return 202, {}
    return 404, {}
