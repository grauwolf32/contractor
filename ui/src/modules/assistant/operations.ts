// These fixed operations have reviewable input contracts. Neither a model
// response nor a user supplied selector can become an executable request.
export const operations = [
  {
    title: "Project overview",
    selector: "project-discovery@2",
    detail:
      "Check · Describe the source structure and dependencies. Time limit 75 minutes.",
    inputs: ["source"],
    media: ["application/zip"],
    match: /project overview|обзор проект|project-discovery/i,
  },
  {
    title: "Combine documents",
    selector: "document-compose@3",
    detail: "Workflow · Join two Markdown files in order.",
    inputs: ["first", "second"],
    media: ["text/markdown"],
    match: /combin|merge documents|объедин|document-compose/i,
  },
  {
    title: "Compare documents",
    selector: "artifact-text-diff@2",
    detail: "Workflow · Generate a text diff between two files.",
    inputs: ["before", "after"],
    media: [
      "text/plain",
      "text/markdown",
      "application/json",
      "application/yaml",
      "text/vnd.likec4",
      "text/x-diff",
    ],
    match:
      /compare (files|documents)|сравни (файл|документ)|artifact-text-diff/i,
  },
  {
    title: "Architecture model",
    selector: "likec4-from-materials@2",
    detail: "Workflow · Build a LikeC4 model from a Markdown draft.",
    inputs: ["draft"],
    media: ["text/markdown"],
    match: /likec4|architecture model|модель архитектур/i,
  },
];
export type Operation = (typeof operations)[number];
export function launchIntent(text: string) {
  text = text.trim();
  const action = operations.find((o) => o.match.test(text));
  if (
    !action &&
    !/^(?:\/(?:run|check)\b|(?:please )?(?:start|run|launch) (?:a )?(?:workflow|check)\b|(?:запусти|запустить) (?:проверк|воркфлоу|workflow|check))/i.test(
      text,
    )
  )
    return;
  if (
    /^\/(run|check)\b|^(?:please )?(?:start|run|launch|create|generate|compare|combine)\b|^(?:запусти|запустить|сделай|составь|построй|сравни|объедини)/i.test(
      text,
    )
  )
    return action ?? null;
  return undefined;
}
