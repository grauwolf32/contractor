"""Cross-language probe used by the Go private Artifact API integration test."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from fakes.worker_state import WorkerState

from contractor_runtime._rpc_connections import RPCConnections
from contractor_runtime.artifacts import ArtifactAPIError, ArtifactClient, MTLSArtifactTransport
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.mtls import runtime_agent_client_context
from contractor_runtime.toolsets.run_artifacts.tools import RunArtifactsToolsetFactory
from contractor_runtime.workspace import AllocationWorkspace


async def run(args: argparse.Namespace) -> dict[str, object]:
    # Component probes bypass the production CLI bootstrap deliberately.
    from contractor_runtime.contracts.codec import decode_private
    from contractor_runtime.contracts.shared_config import SharedConfig
    from contractor_runtime.shared_config import install_shared_config

    install_shared_config(
        decode_private(
            SharedConfig, (Path(__file__).parent / "testdata/shared-config.json").read_bytes()
        ).snapshot()
    )
    connections = RPCConnections(
        runtime_agent_client_context(
            ca_file=args.ca,
            certificate_file=args.certificate,
            private_key_file=args.private_key,
        ),
        bulk=True,
    )
    rpc_connections = RPCConnections(
        runtime_agent_client_context(
            ca_file=args.ca, certificate_file=args.certificate, private_key_file=args.private_key
        )
    )
    try:
        return await probe(args, connections, rpc_connections)
    finally:
        await rpc_connections.aclose()
        await connections.aclose()


async def probe(
    args: argparse.Namespace,
    connections: RPCConnections,
    rpc_connections: RPCConnections,
) -> dict[str, object]:
    client = ArtifactClient(
        args.allocation_id,
        MTLSArtifactTransport(
            args.api_url,
            bulk_connections=connections,
            timeout_seconds=3,
            runtime_instance_id=args.instance_id,
            rpc_connections=rpc_connections,
        ),
    )
    if args.mode == "reconcile":
        from contractor_runtime.toolsets.common.artifact_write import (
            AUTHORITY_DENIALS,
            definite_write_rejection,
            write_artifact_exact,
        )

        payload = bytes(range(256)) * 2049
        result = await write_artifact_exact(
            client,
            ArtifactRef(namespace="builder", name="reconciled"),
            data=payload,
            media_type="application/octet-stream",
            expected_revision=None,
            max_bytes=len(payload),
            reject_first=definite_write_rejection,
            reject_replay=lambda error: error.code in AUTHORITY_DENIALS,
        )
        return {"revision": result.artifact.revision, "size": len(payload)}
    if args.mode == "cookies":
        from http_cookie_probe import cookie_probe

        return await cookie_probe(client, args.cookie_action, args.cookie_proxy)
    if args.mode == "memory":
        from contractor_runtime.toolsets.memory.tools import MemoryToolError, _MemorySession

        session = _MemorySession(client, "builder", WorkerState().resources)
        try:
            records = await session.search_memory(["batch"])
        except MemoryToolError as error:
            return {"error": error.code}
        return {"count": len(records), "names": sorted(note["name"] for note in records)}
    if args.mode == "page":
        return await page_through(client, args.limit)
    if args.mode == "binary-read":
        return await read_binary(client)
    if args.mode == "fenced":
        try:
            await client.write_artifact(
                ArtifactRef(namespace="builder", name="source"),
                data=b"must not commit",
                media_type="text/plain",
                expected_revision=args.expected_revision,
            )
        except ArtifactAPIError as error:
            return {"code": error.code, "retryable": error.retryable}
        raise RuntimeError("fenced write unexpectedly succeeded")

    created = await client.write_artifact(
        ArtifactRef(namespace="builder", name="source"),
        data=b"first payload",
        media_type="text/plain",
        expected_revision=None,
    )
    current = await client.read_artifact(ArtifactRef(namespace="builder", name="source"))
    exact = await client.read_artifact(created.artifact)
    listed = (await client.list_artifact_page("builder", limit=10)).artifacts
    updated = await client.write_artifact(
        ArtifactRef(namespace="builder", name="source"),
        data=b"second payload",
        media_type="text/plain",
        expected_revision=created.artifact.revision,
    )
    metadata = await client.read_artifact_metadata(ArtifactRef(namespace="builder", name="source"))
    exact_metadata = await client.read_artifact_metadata(created.artifact)
    try:
        await client.write_artifact(
            ArtifactRef(namespace="inputs", name="invented"),
            data=b"forbidden",
            media_type="text/plain",
            expected_revision=None,
        )
    except ArtifactAPIError as error:
        input_error = error.code
    else:
        raise RuntimeError("Worker-created input unexpectedly succeeded")
    try:
        await client.write_artifact(
            ArtifactRef(namespace="outputs", name="result"),
            data=b"forbidden",
            media_type="text/plain",
            expected_revision=None,
        )
    except ArtifactAPIError as error:
        output_error = error.code
    else:
        raise RuntimeError("reserved output write unexpectedly succeeded")
    return {
        "createdRevision": created.artifact.revision,
        "createdBindingAt": created.binding_created_at.isoformat(),
        "createdRevisionAt": created.revision_created_at.isoformat(),
        "updatedRevision": updated.artifact.revision,
        "updatedBindingAt": updated.binding_created_at.isoformat(),
        "updatedRevisionAt": updated.revision_created_at.isoformat(),
        "currentRevision": current.artifact.revision,
        "currentBindingAt": current.binding_created_at.isoformat(),
        "currentRevisionAt": current.revision_created_at.isoformat(),
        "exactRevision": exact.artifact.revision,
        "exactBindingAt": exact.binding_created_at.isoformat(),
        "exactRevisionAt": exact.revision_created_at.isoformat(),
        "payload": current.data.decode(),
        "metadata": metadata.model_dump(by_alias=True),
        "exactMetadata": exact_metadata.model_dump(by_alias=True),
        "listed": [ref.model_dump(by_alias=True, exclude_none=True) for ref in listed],
        "outputError": output_error,
        "inputError": input_error,
    }


async def read_binary(client: ArtifactClient) -> dict[str, object]:
    """Read an archive through the read_artifact tool, which refuses its media
    type from metadata before the payload is downloaded."""

    await client.write_artifact(
        ArtifactRef(namespace="builder", name="archive"),
        data=b"PK\x03\x04 archive bytes",
        media_type="application/zip",
        expected_revision=None,
    )
    tools = await RunArtifactsToolsetFactory(lambda _allocation, _settings: client).create_selected(
        selected=["read_artifact"],
        allocation_id="allocation-1",
        run_id="run-a",
        namespace="builder",
        runtime_settings=RuntimeSettings(
            llmGatewayUrl="https://llm.invalid/v1",
            artifactApiUrl="https://control.invalid",
            requestTimeoutSeconds=30,
        ),
        workspace=AllocationWorkspace(
            root=Path("/nonexistent/contractor-probe"),
            path=Path("/nonexistent/contractor-probe/allocation-1"),
        ),
        resources=WorkerState().resources,
    )
    try:
        await tools["read_artifact"]("builder", "archive")
    except ToolInputError as error:
        return {"error": str(error)}
    raise RuntimeError("binary read unexpectedly succeeded")


async def page_through(client: ArtifactClient, limit: int) -> dict[str, object]:
    """Follow every page through the client and through the list_artifacts tool."""

    client_refs: list[list[str]] = []
    client_pages = 0
    cursor: str | None = None
    while True:
        page = await client.list_artifact_page(limit=limit, cursor=cursor)
        client_pages += 1
        client_refs += [[ref.namespace, ref.name] for ref in page.artifacts]
        cursor = page.next_cursor
        if cursor is None:
            break
    state = WorkerState()
    tools = await RunArtifactsToolsetFactory(lambda _allocation, _settings: client).create_selected(
        selected=["list_artifacts"],
        allocation_id="allocation-1",
        run_id="run-a",
        namespace="builder",
        runtime_settings=RuntimeSettings(
            llmGatewayUrl="https://llm.invalid/v1",
            artifactApiUrl="https://control.invalid",
            requestTimeoutSeconds=30,
        ),
        workspace=AllocationWorkspace(
            root=Path("/nonexistent/contractor-probe"),
            path=Path("/nonexistent/contractor-probe/allocation-1"),
        ),
        resources=state.resources,
    )
    tool_refs: list[list[str]] = []
    tool_pages = 0
    tool_cursor: str | None = None
    while True:
        result = await tools["list_artifacts"](cursor=tool_cursor)
        tool_pages += 1
        tool_refs += [[ref["namespace"], ref["name"]] for ref in result["artifacts"]]
        tool_cursor = result["nextCursor"]
        if tool_cursor is None:
            break
    return {
        "client": client_refs,
        "clientPages": client_pages,
        "tool": tool_refs,
        "toolPages": tool_pages,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--allocation-id", required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--ca", type=Path, required=True)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("normal", "fenced", "page", "binary-read", "cookies", "reconcile", "memory"),
        default="normal",
    )
    parser.add_argument(
        "--cookie-action",
        default="login",
        choices=("login", "read", "clear", "delete", "fenced", "faults"),
    )
    parser.add_argument("--cookie-proxy", action="store_true")
    parser.add_argument("--expected-revision")
    parser.add_argument("--limit", type=int, default=256)
    print(json.dumps(asyncio.run(run(parser.parse_args())), separators=(",", ":")))


if __name__ == "__main__":
    main()
