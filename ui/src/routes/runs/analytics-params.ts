export function isRunScope(value: unknown) {
  return value === "all" || value === "project" || value === "eval";
}

export function analyticsScope(params: URLSearchParams) {
  const scope = params.get("scope");
  return isRunScope(scope) ? scope : "project";
}
