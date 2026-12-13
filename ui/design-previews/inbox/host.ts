const main = document.querySelector("main")!;
const frame = document.querySelector("iframe")!;
const back = document.querySelector<HTMLButtonElement>("#back")!;
const query = new URLSearchParams(location.search);
const layouts = [...document.querySelectorAll<HTMLButtonElement>("nav button")];
if (query.get("version") !== "production") query.set("version", "new");
function fit() {
  const width = Number(query.get("width")) || main.clientWidth;
  const scale = Math.min(1, main.clientWidth / width);
  frame.style.width = width + "px";
  frame.style.height = Math.ceil(main.clientHeight / scale) + "px";
  frame.style.transform = "translateX(-50%) scale(" + scale + ")";
}
for (const pick of document.querySelectorAll("select")) {
  const value = query.get(pick.id);
  if (value && Array.from(pick.options).some((o) => o.value === value))
    pick.value = value;
  query.set(pick.id, pick.value);
  pick.onchange = () => {
    query.set(pick.id, pick.value);
    if (pick.id === "state") reset();
    show(pick.id !== "width");
  };
}
function reset() {
  for (const key of [
    "project",
    "group",
    "item",
    "order",
    "age",
    "queue",
    "origin",
  ])
    query.delete(key);
}
function show(reload = true) {
  history.replaceState(null, "", "?" + query);
  layouts.forEach((b) =>
    b.setAttribute(
      "aria-pressed",
      String(b.dataset.layout === query.get("version")),
    ),
  );
  localStorage.setItem("contractor.theme", query.get("theme")!);
  fit();
  if (reload) {
    back.hidden = true;
    const value = new URLSearchParams(query);
    value.set("sample", query.get("state")!);
    value.delete("state");
    frame.src = "/study?" + value;
  }
}
for (const el of layouts)
  el.onclick = () => {
    query.set("version", el.dataset.layout!);
    reset();
    show();
  };
window.addEventListener("message", (e) => {
  if (
    e.origin !== location.origin ||
    e.source !== frame.contentWindow ||
    typeof e.data?.view !== "string"
  )
    return;
  back.hidden = e.data.view === "/";
  if (query.get("version") === "new" && back.hidden) {
    const next = new URLSearchParams(e.data.query);
    reset();
    for (const key of [
      "project",
      "group",
      "item",
      "order",
      "age",
      "queue",
      "origin",
    ]) {
      const v = next.get(key);
      if (v) query.set(key, v);
    }
    show(false);
  }
});
back.onclick = () => {
  reset();
  show();
};
new ResizeObserver(fit).observe(main);
show();
