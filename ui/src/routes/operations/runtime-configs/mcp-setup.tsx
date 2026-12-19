import { useRef, useState } from "react";
import { Link, useLocation } from "react-router";

import type {
  RuntimeConfigAuthorDocument,
  RuntimeConfigResource,
  RuntimeLabelBinding,
} from "../../../api/operations";
import { Dialog, DialogHeader } from "../../../app/dialog";
import { MutationDraftKeyring } from "../../../mutations/idempotency";
import { Button, TechnicalDetails } from "../../../ui";
import { RuntimeBindingsDialog } from "./bindings";
import {
  RuntimeCredentialCreateForm,
  type RuntimeCredentialAttempt,
} from "./credentials";
import { emptyConfigDraft } from "./draft";
import { exactKey } from "./identity";
import { RuntimeConfigPublishForm } from "./publish-form";

/** Existing Operations dialogs in sequence; only safe state survives closure. */
export function MCPSetupAction({
  configs,
  bindings,
}: {
  configs: readonly RuntimeConfigResource[];
  bindings: readonly RuntimeLabelBinding[];
}) {
  const location = useLocation();
  const [open, setOpen] = useState(
    () => new URLSearchParams(location.search).get("setup") === "mcp",
  );
  const [step, setStep] = useState<
    "credential" | "config" | "binding" | "complete"
  >("credential");
  const [identity, setIdentity] = useState({ credentialId: "", endpoint: "" });
  const attempt = useRef<RuntimeCredentialAttempt | null>(null);
  const [draft, setDraft] = useState(() => ({
    ...emptyConfigDraft(),
    mcp: true,
  }));
  const [published, setPublished] = useState<RuntimeConfigResource>();
  const [label, setLabel] = useState("");
  const [bound, setBound] = useState<RuntimeLabelBinding>();
  const [publicationKeys] = useState(
    () =>
      new MutationDraftKeyring<RuntimeConfigAuthorDocument>(
        "publish-runtime-config",
      ),
  );
  const [bindingKeys] = useState(
    () =>
      new MutationDraftKeyring<{ label: string; config: string }>(
        "create-runtime-label",
      ),
  );
  const state = location.state as { returnTo?: unknown } | null;
  const returnTo =
    typeof state?.returnTo === "string" &&
    state.returnTo.startsWith("/") &&
    !state.returnTo.startsWith("//")
      ? state.returnTo
      : undefined;
  const knownConfigs =
    published === undefined ||
    configs.some((value) => exactKey(value.ref) === exactKey(published.ref))
      ? configs
      : [...configs, published];
  return (
    <>
      <Button size="sm" aria-haspopup="dialog" onClick={() => setOpen(true)}>
        {step === "credential"
          ? "Set up MCP connection"
          : "Resume MCP connection setup"}
      </Button>
      {open && step === "credential" && (
        <RuntimeCredentialCreateForm
          initialKind="mcp-gateway-key@1"
          initialCredentialId={identity.credentialId}
          initialEndpoint={identity.endpoint}
          attempt={attempt}
          onSafeChange={setIdentity}
          onClose={() => setOpen(false)}
          onCreated={(metadata, endpoint) => {
            setIdentity({ credentialId: metadata.credentialId, endpoint });
            setDraft((current) => ({
              ...current,
              mcp: true,
              mcpEndpoint: endpoint,
              mcpCredential: metadata.credentialId,
            }));
            setStep("config");
          }}
        />
      )}
      {open && step === "config" && (
        <RuntimeConfigPublishForm
          configs={knownConfigs}
          initialDraft={draft}
          onDraftChange={setDraft}
          mutationKeys={publicationKeys}
          requireMCP
          onClose={() => setOpen(false)}
          onPublished={(resource) => {
            setPublished(resource);
            setStep("binding");
          }}
        />
      )}
      {open && step === "binding" && published !== undefined && (
        <RuntimeBindingsDialog
          target={published}
          configs={[published]}
          bindings={bindings}
          initialLabel={label}
          onLabelChange={setLabel}
          mutationKeys={bindingKeys}
          onClose={() => setOpen(false)}
          onBound={(binding) => {
            setBound(binding);
            setStep("complete");
          }}
        />
      )}
      {open && step === "complete" && bound !== undefined && (
        <Dialog
          labelledBy="mcp-setup-complete"
          onRequestClose={() => setOpen(false)}
          className="ui-dialog ui-panel ops-dialog"
        >
          <DialogHeader
            id="mcp-setup-complete"
            title="Connection configured"
            close={{
              label: "Close connection setup",
              onClose: () => setOpen(false),
            }}
          />
          <div className="ops-dialog-form">
            <p>
              Choose the {bound.label} label in the Run draft. Tool access and
              availability will be checked when it starts.
            </p>
            <TechnicalDetails>
              <p>
                {bound.config.name}@{bound.config.version} · binding revision{" "}
                {bound.revision}
              </p>
              <code>{bound.config.digest}</code>
            </TechnicalDetails>
            {returnTo !== undefined && (
              <Link to={returnTo}>Return to Run draft</Link>
            )}
            <Button onClick={() => setOpen(false)}>Done</Button>
          </div>
        </Dialog>
      )}
    </>
  );
}
