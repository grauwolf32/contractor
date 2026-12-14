import {
  ENGAGEMENT_MEDIA_TYPE,
  SITEMAP_MEDIA_TYPE,
  SITEMAP_CONTEXT_MEDIA_TYPE,
} from "../../api/artifacts";

// Display labels for saved documents. Keep upload suggestions separate.
export function sitemapFormatLabel(mediaType: string): string | undefined {
  if (mediaType === SITEMAP_MEDIA_TYPE) return "Sitemap";
  if (mediaType === SITEMAP_CONTEXT_MEDIA_TYPE) return "Sitemap snapshot";
  return undefined;
}

export const workflowFormats: Record<string, string> = {
  [ENGAGEMENT_MEDIA_TYPE]: "Engagement",
  "application/json": "JSON",
  "application/pdf": "PDF",
  "application/zip": "ZIP",
  "application/vnd.contractor.agent-skill+zip": "Skill package",
  "application/yaml": "YAML",
  "text/plain": "Text",
  "text/vnd.contractor.wordlist": "Wordlist",
  "text/markdown": "Markdown",
  "text/vnd.likec4": "LikeC4",
  "text/x-diff": "Diff",
  "application/vnd.contractor.workspace-overlay+json": "Workspace overlay",
  "application/vnd.contractor.findings-collection+zip": "Findings ZIP",
};
