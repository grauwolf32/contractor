from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes.worker_state import WorkerState
from http_cookie_store import CookieArtifactStore, HTTPToolsetFactory

from contractor_runtime.adapters import AdapterHandles
from contractor_runtime.adapters.http_proxy import ProxyHTTPClient
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.settings import HTTPProxySettings, RuntimeSettings
from contractor_runtime.toolsets.http.tools import HTTPToolError
from contractor_runtime.workspace import AllocationWorkspace


def test_close_erases_ephemeral_auth_and_replacement_restores_cookies(tmp_path: Path) -> None:
    clients: list[httpx.AsyncClient] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"ok", request=request)

    def direct() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)
        clients.append(client)
        return client

    store = CookieArtifactStore()

    async def create(allocation_id: str) -> dict[str, Any]:
        factory = HTTPToolsetFactory(direct, artifact_client_factory=lambda *_: store)
        settings = RuntimeSettings(
            llmGatewayUrl="https://gateway.example/v1",
            llmGatewayToken="gateway-token",
            artifactApiUrl="https://control.example",
            requestTimeoutSeconds=30,
        )
        result = await factory.create_selected(
            selected=sorted(factory.exported_tools),
            allocation_id=allocation_id,
            run_id="run-http",
            namespace="worker",
            runtime_settings=settings,
            workspace=AllocationWorkspace(root=tmp_path, path=tmp_path / allocation_id),
            resources=WorkerState().resources,
        )
        return dict(result)

    async def scenario() -> None:
        first = await create("allocation-first")
        await first["http_session_set"](
            cookies={"sid": "private"}, auth={"kind": "bearer", "token": "private"}
        )
        await first["http_request"]("https://target.example/one")
        for tool in first.values():
            await tool.close()
        with pytest.raises(HTTPToolError):
            await first["http_session_get"]()
        assert clients[0].is_closed

        second = await create("allocation-second")
        assert await second["http_session_get"]() == {
            "auth_kind": "none",
            "default_headers": {},
            "cookie_names": ["sid"],
            "cookie_count": 1,
            "history_count": 0,
        }
        for tool in second.values():
            await tool.close()

    asyncio.run(scenario())


def test_tool_cleanup_succeeds_after_terminal_proxy_adapter_detach(tmp_path: Path) -> None:
    async def scenario() -> None:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=b"ok", request=request)
            ),
            trust_env=False,
        )
        handle = ProxyHTTPClient(client)
        factory = HTTPToolsetFactory()
        settings = RuntimeSettings(
            llmGatewayUrl="https://gateway.example/v1",
            llmGatewayToken="gateway-token",
            artifactApiUrl="https://control.example",
            httpProxy=HTTPProxySettings(
                adapter="http-proxy@1",
                proxyUrl="https://proxy.example",
                targets=["tool-http"],
            ),
            requestTimeoutSeconds=30,
        )
        tools = dict(
            await factory.create_selected(
                selected=sorted(factory.exported_tools),
                allocation_id="allocation-proxy-terminal",
                run_id="run-proxy-terminal",
                namespace="worker",
                runtime_settings=settings,
                workspace=AllocationWorkspace(root=tmp_path, path=tmp_path / "allocation"),
                resources=WorkerState().resources,
                adapter_handles=AdapterHandles(tool_http=handle),
            )
        )
        await tools["http_session_set"](
            cookies={"sid": "private"}, auth={"kind": "bearer", "token": "private"}
        )

        # AllocationService terminates the adapter before its release phase
        # closes tools.  Detach models that exact lifecycle boundary.
        await client.aclose()
        handle.detach()
        for tool in tools.values():
            await tool.close()

        with pytest.raises(HTTPToolError):
            await tools["http_session_get"]()

    asyncio.run(scenario())


class FakeArtifactClient:
    def __init__(self) -> None:
        self.payloads: dict[tuple[str, str, str], bytes] = {}
        self.media_types: dict[tuple[str, str, str], str] = {}
        self.writes = 0

    async def write_artifact(
        self,
        target: ArtifactRef,
        *,
        data: bytes,
        media_type: str,
        expected_revision: str | None,
    ) -> Any:
        assert expected_revision is None
        self.writes += 1
        exact = target.model_copy(update={"revision": f"revision-{self.writes}"})
        key = (exact.namespace, exact.name, exact.revision)
        self.payloads[key] = data
        self.media_types[key] = media_type
        return type("Write", (), {"artifact": exact})()

    async def read_artifact(self, ref: ArtifactRef) -> Any:
        exact = ref.require_exact()
        key = (exact.namespace, exact.name, exact.revision)
        return type(
            "Value",
            (),
            {"data": self.payloads[key], "media_type": self.media_types[key]},
        )()
