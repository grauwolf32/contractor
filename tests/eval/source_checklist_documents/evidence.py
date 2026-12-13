"""Project accepted batch results by trusted Task origin, never by array position."""


def assertion_rows(tasks, hypotheses, statements):
    expected = {statement: key for key, statement in statements}
    if len(expected) != 6 or len(tasks) > 6 or len(hypotheses) > 6:
        raise ValueError("fixed assertion bound")
    assigned = {
        (h["document"]["id"], h["document"]["revision"]): h["document"]["statement"]
        for h in hypotheses
    }
    if len(assigned) != len(hypotheses):
        raise ValueError("duplicate hypothesis identity")
    seen = set()
    rows = []
    for task in tasks:
        document = task["document"]
        identity = document["task_id"]
        reference = document["hypothesis"]
        statement = assigned.get((reference["id"], reference["revision"]))
        if statement is None:
            raise ValueError("assigned hypothesis revision missing")
        key = expected.get(statement)
        if key is None or key in seen:
            raise ValueError("unexpected or duplicate assigned assertion")
        seen.add(key)
        package = task.get("collectedResult")
        selected = [] if package is None else [
            item for item in package["items"]
            if item.get("origin", {}).get("task_id") == identity
        ]
        if len(selected) > 1 or (package is not None and not selected):
            raise ValueError("accepted result lacks a unique trusted Task origin")
        rows.append({
            "key": key, "taskId": identity, "statement": statement,
            "state": task["state"], "technicalGap": task.get("gap_code"),
            "result": selected[0] if selected else None,
            "taskInputs": document["inputs"],
            "attempts": task.get("collectedAttempts", []),
        })
    return sorted(rows, key=lambda row: row["key"])
