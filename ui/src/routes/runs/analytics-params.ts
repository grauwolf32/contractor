export function analyticsScope(params: URLSearchParams) {
  const scope = params.get("scope");
  return scope === "all" || scope === "eval" ? scope : "project";
}
