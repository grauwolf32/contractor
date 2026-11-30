## C1

Verdict: supported

Evidence: `api/controllers/post_controller.go:116-120`, `api/controllers/post_controller.go:144`, `api/models/post.go:174-181`

Reasoning: The GET search route (`api/router/routes.go:49`) dispatches to `GetPostsByTitle`, which reads the raw user query string with `title := r.URL.Query().Get("title")` (`api/controllers/post_controller.go:116`), rejects only the empty string (`api/controllers/post_controller.go:117-120`), and otherwise passes `title` unchanged to `models.FindPostsByTitle(s.Client, title, offset, limit)` (`api/controllers/post_controller.go:144`). There, the value is bound into the filter as `"title": bson.M{"$regex": title, "$options": "i"}` with no transformation (`api/models/post.go:174-179`) and executed via `collection.Find(ctx, filter, options)` (`api/models/post.go:181`). A workspace-wide regex grep for `QuoteMeta|regexp\.` returned no matches, so no escape step is applied anywhere on this path.

Limitations: Only this entrypoint path was inspected; other handlers are out of scope.

## C2

Verdict: refuted

Evidence: `api/models/post.go:174-179`

Reasoning: The only validation on this path is the nonempty check at `api/controllers/post_controller.go:117-120`, which no longer applies once `title` is nonempty. The value is passed unchanged into the `$regex` operator (`api/models/post.go:174-179`), so regex metacharacters such as `.*`, `^`, `$`, `[`, `(`, or `|` in the user-supplied string directly alter the pattern's semantics — they are interpreted as regex syntax by MongoDB rather than as literal characters. Only escaping (e.g., QuoteMeta) or a literal-match mechanism could prevent that, and neither exists on this path.

Limitations: Claims about actual server-side regex evaluation are runtime premises of the MongoDB server; the source shows the raw user value is what the `$regex` operator receives.