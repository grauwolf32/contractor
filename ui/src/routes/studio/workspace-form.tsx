import { Button, Field } from "../../ui";
import { appendDraft, at, record, uniqueName, type Path } from "./document";
import { DraftChoice, DraftField } from "./advanced-fields";
import { useDraftEdit, type FormEditor } from "./form-editor";

const OVERLAY_MEDIA_TYPE = "application/vnd.contractor.workspace-overlay+json";
export function WorkspaceForm({
  editor,
  stagePath,
}: {
  editor: FormEditor;
  stagePath: Path;
}) {
  const { draft, onPatch, onRemove, onReplace } = editor;
  const path = [...stagePath, "context", "workspace"];
  const workspace = at(draft.value, path);
  const row = record(workspace);
  const documentsPath = [...stagePath, "context", "documents"];
  const documents = at(draft.value, documentsPath);
  const sets = Array.isArray(row.sets) ? row.sets : [];
  const documentName =
    Array.isArray(documents) && record(documents[0]).toolset === "likec4@1"
      ? "LikeC4"
      : "OpenAPI";
  const files = Array.isArray(row.files) ? row.files : [];
  const inputs = record(
    at(draft.value, [...stagePath, "context", "artifacts"]),
  );
  const slots = Object.keys(inputs);
  const workflowInputs = record(record(draft.value.spec).inputs);
  const setAliases = slots.filter((name) => {
    const a = record(inputs[name]);
    return (
      a.namespace === "inputs" &&
      typeof a.name === "string" &&
      record(workflowInputs[a.name]).materialSet === true
    );
  });
  const ordinary = slots.filter((name) => !setAliases.includes(name));
  const required = ordinary.filter(
    (name) => record(inputs[name]).required === true,
  );
  const archives = required.filter((name) => {
    const alias = record(inputs[name]);
    const types = record(workflowInputs[String(alias.name)]).mediaTypes;
    return (
      alias.namespace !== "inputs" ||
      !Array.isArray(types) ||
      types.some((type) =>
        ["application/zip", "application/*", "*/*"].includes(type),
      )
    );
  });
  const results = record(
    at(draft.value, [...stagePath, "result", "artifacts"]),
  );
  const outputs = Object.keys(results).filter(
    (name) => record(record(results[name]).from).name === name,
  );
  const { edit, error } = useDraftEdit(draft, onReplace);
  const binding = (label: string, path: Path, options: string[]) => (
    <DraftChoice editor={editor} label={label} path={path} options={options} />
  );
  return (
    <details className="studio-settings" open>
      <summary>Workspace</summary>
      {workspace === undefined ? (
        <>
          <p>Mount stage input files into a workspace.</p>
          <Button
            onClick={() =>
              onPatch(path, {
                mode: "direct",
                sources: archives.length
                  ? [{ artifact: archives[0], target: "" }]
                  : [],
              })
            }
          >
            Configure workspace
          </Button>
        </>
      ) : workspace === null ||
        typeof workspace !== "object" ||
        Array.isArray(workspace) ? (
        <p role="alert">
          Workspace must be a mapping. Repair it in block YAML.
        </p>
      ) : (
        <>
          <DraftChoice
            editor={editor}
            label="Workspace mode"
            path={[...path, "mode"]}
            options={["direct", "overlay"]}
          />
          <p>
            ZIP sources are optional when you mount a file or a material set.
            Leave the target empty to mount an archive at the root.
          </p>
          {Array.isArray(row.sources)
            ? row.sources.map((_, index) => (
                <div className="studio-group" key={index}>
                  <strong>Source {index + 1}</strong>
                  {binding(
                    `Source ${index + 1} artifact`,
                    [...path, "sources", index, "artifact"],
                    archives,
                  )}
                  <DraftField
                    editor={editor}
                    label={`Source ${index + 1} target`}
                    path={[...path, "sources", index, "target"]}
                    placeholder="Workspace root"
                  />
                  <Button
                    onClick={() =>
                      onRemove(
                        [...path, "sources", index],
                        `workspace source ${index + 1}`,
                      )
                    }
                  >
                    Remove source {index + 1}
                  </Button>
                </div>
              ))
            : row.sources !== undefined && (
                <p>Sources must be a list. Repair this value in block YAML.</p>
              )}
          <Button
            disabled={Array.isArray(row.sources) && row.sources.length >= 32}
            onClick={() => {
              try {
                onReplace(
                  appendDraft(draft, [...path, "sources"], {
                    artifact: archives[0] ?? "",
                    target: `source-${Array.isArray(row.sources) ? row.sources.length + 1 : 1}`,
                  }),
                );
              } catch {
                edit(() => {
                  throw new Error(
                    "Repair workspace sources in block YAML before adding a source.",
                  );
                });
              }
            }}
          >
            Add workspace source
          </Button>
          <h4>Reference files</h4>
          <p>
            Mount text, PNG or JPEG files with one passthrough@1 agent. To edit
            a required text file, select a stage result and enable save_file.
            Each save publishes a new revision and keeps the original intact.
          </p>
          {row.files !== undefined && !Array.isArray(row.files) ? (
            <p role="alert">Repair the reference file list in block YAML.</p>
          ) : (
            <>
              {files.slice(0, 32).map((raw, index) => {
                const file = record(raw);
                const current =
                  typeof file.output === "string" ? file.output : "";
                const outputPath = [...path, "files", index, "output"];
                return (
                  <div className="studio-group" key={index}>
                    {binding(
                      `Reference file ${index + 1}`,
                      [...path, "files", index, "artifact"],
                      ordinary,
                    )}
                    <DraftField
                      editor={editor}
                      label={`File ${index + 1} path`}
                      path={[...path, "files", index, "target"]}
                      placeholder=".materials/notes.md"
                    />
                    <Field
                      label={`File ${index + 1} output`}
                      className="studio-field"
                    >
                      {(control) => (
                        <select
                          {...control}
                          value={current}
                          disabled={
                            !current &&
                            !required.includes(String(file.artifact))
                          }
                          onChange={(event) =>
                            event.target.value
                              ? onPatch(outputPath, event.target.value)
                              : edit((doc) => doc.deleteIn(outputPath))
                          }
                        >
                          <option value="">Read only</option>
                          {current && !outputs.includes(current) && (
                            <option>{current}</option>
                          )}
                          {outputs.map((name) => (
                            <option key={name}>{name}</option>
                          ))}
                        </select>
                      )}
                    </Field>
                    <Button
                      onClick={() =>
                        onRemove(
                          files.length === 1
                            ? [...path, "files"]
                            : [...path, "files", index],
                          `reference file ${index + 1}`,
                        )
                      }
                    >
                      Remove file {index + 1}
                    </Button>
                  </div>
                );
              })}
              <Button
                disabled={files.length >= 32}
                onClick={() =>
                  edit((document) => {
                    const list = [...path, "files"];
                    const file = { artifact: "", target: "" };
                    if (!document.hasIn(list)) document.setIn(list, [file]);
                    else document.addIn(list, file);
                  })
                }
              >
                Add reference file
              </Button>
            </>
          )}
          <h4>Material sets</h4>
          <p>
            Choose a material set input to mount its selected files in a
            read-only directory.
          </p>
          {row.sets !== undefined && !Array.isArray(row.sets) ? (
            <p role="alert">Repair the material set list in block YAML.</p>
          ) : (
            <>
              {sets.slice(0, 32).map((_, i) => (
                <div className="studio-group" key={i}>
                  {binding(
                    `Material set ${i + 1}`,
                    [...path, "sets", i, "artifact"],
                    setAliases,
                  )}
                  <DraftField
                    editor={editor}
                    label={`Set ${i + 1} directory`}
                    path={[...path, "sets", i, "target"]}
                    placeholder="references"
                  />
                  <Button
                    onClick={() =>
                      onRemove(
                        sets.length === 1
                          ? [...path, "sets"]
                          : [...path, "sets", i],
                        `material set ${i + 1}`,
                      )
                    }
                  >
                    Remove set {i + 1}
                  </Button>
                </div>
              ))}
              <Button
                disabled={sets.length >= 32}
                onClick={() =>
                  edit((document) => {
                    const list = [...path, "sets"];
                    const set = {
                      artifact:
                        setAliases.find(
                          (name) =>
                            !sets.some(
                              (entry) => record(entry).artifact === name,
                            ),
                        ) ?? "",
                      target: "",
                    };
                    if (!document.hasIn(list)) document.setIn(list, [set]);
                    else document.addIn(list, set);
                  })
                }
              >
                Add material set
              </Button>
            </>
          )}
          <h4>Prepared document</h4>
          <p>
            The agent edits a separate copy through the selected document tools.
          </p>
          {documents === undefined ? (
            (["OpenAPI", "LikeC4"] as const).map((name) => (
              <Button
                key={name}
                onClick={() =>
                  onPatch(documentsPath, [
                    {
                      artifact: "",
                      toolset: name === "LikeC4" ? "likec4@1" : "openapi@1",
                      target: name === "LikeC4" ? "architecture" : "openapi",
                    },
                  ])
                }
              >
                Prepare {name} document
              </Button>
            ))
          ) : (
            <>
              {Array.isArray(documents) && documents.length === 1 ? (
                binding(
                  `${documentName} input`,
                  [...documentsPath, 0, "artifact"],
                  ordinary,
                )
              ) : (
                <p role="alert">Repair the document list in block YAML.</p>
              )}
              <Button
                onClick={() =>
                  onRemove(
                    documentsPath,
                    `${documentName} document configuration`,
                  )
                }
              >
                Remove {documentName} document
              </Button>
            </>
          )}
          <h4>Restore state</h4>
          {row.state === undefined ? (
            <Button
              onClick={() =>
                onPatch([...path, "state"], {
                  artifact:
                    slots.find((name) => name.includes("state")) ??
                    slots[0] ??
                    "",
                })
              }
            >
              Add state input
            </Button>
          ) : (
            <>
              {binding(
                "State input artifact",
                [...path, "state", "artifact"],
                slots,
              )}
              <Button
                onClick={() =>
                  onRemove([...path, "state"], "workspace state input")
                }
              >
                Remove state input
              </Button>
            </>
          )}
          <h4>Export</h4>
          {row.export === undefined ? (
            <Button
              disabled={row.mode !== "overlay"}
              onClick={() =>
                edit((document) => {
                  const available = { ...results };
                  const slot = (base: string, mediaType: string) => {
                    const existing = Object.keys(available).find((name) => {
                      const item = record(available[name]);
                      return (
                        item.from === undefined &&
                        Array.isArray(item.mediaTypes) &&
                        item.mediaTypes.length === 1 &&
                        item.mediaTypes[0] === mediaType
                      );
                    });
                    if (existing) return existing;
                    const name = uniqueName(available, base);
                    const value = { required: true, mediaTypes: [mediaType] };
                    document.setIn(
                      [...stagePath, "result", "artifacts", name],
                      value,
                    );
                    available[name] = value;
                    return name;
                  };
                  document.setIn([...path, "export"], {
                    state: slot("workspace_state", OVERLAY_MEDIA_TYPE),
                    diff: slot("workspace_diff", "text/x-diff"),
                  });
                })
              }
            >
              Add workspace export
            </Button>
          ) : (
            <>
              {binding(
                "State output",
                [...path, "export", "state"],
                Object.keys(results),
              )}
              {binding(
                "Diff output",
                [...path, "export", "diff"],
                Object.keys(results),
              )}
              <Button
                onClick={() =>
                  onRemove(
                    [...path, "export"],
                    "workspace export configuration",
                  )
                }
              >
                Remove workspace export
              </Button>
            </>
          )}
          {row.mode !== "overlay" ? <p>Export requires overlay mode.</p> : null}
          {documents !== undefined && (
            <p>Remove the prepared document before removing the workspace.</p>
          )}
          <Button
            disabled={documents !== undefined}
            onClick={() => onRemove(path, "workspace configuration")}
          >
            Remove workspace
          </Button>
        </>
      )}
      {error ? <p role="alert">{error}</p> : null}
    </details>
  );
}
