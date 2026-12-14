export { catalogReturnState, locationDestination } from "../../app/navigation";

export const SERVER_OPERATIONS = "/catalog/operations";

export function operationPath(ref: string) {
  const [name, version] = ref.split("@");
  return (
    SERVER_OPERATIONS +
    "/" +
    encodeURIComponent(name!) +
    "/" +
    encodeURIComponent(version!)
  );
}

interface LibrarySection {
  to: string;
  label: string;
  /** Further path prefixes that belong to the section. */
  also?: readonly string[];
}

/**
 * Match Skills before Files so packages under /artifacts/skills/…
 * keep their section when opened.
 */
export const LIBRARY_SECTIONS: readonly LibrarySection[] = [
  { to: "/catalog/audit-presets", label: "Check types" },
  { to: "/catalog/workflows", label: "Workflows" },
  { to: "/catalog/agents", label: "Agents" },
  { to: SERVER_OPERATIONS, label: "Operations" },
  { to: "/catalog/skills", label: "Skills", also: ["/artifacts/skills"] },
  { to: "/artifacts", label: "Files" },
];

function under(pathname: string, prefix: string): boolean {
  return pathname === prefix || pathname.startsWith(`${prefix}/`);
}

/** The Library section a path belongs to, if any. */
export function librarySectionOf(pathname: string): LibrarySection | undefined {
  return LIBRARY_SECTIONS.find((section) =>
    [section.to, ...(section.also ?? [])].some((prefix) =>
      under(pathname, prefix),
    ),
  );
}
