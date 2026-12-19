from __future__ import annotations

import asyncio
from types import MappingProxyType

import httpx
import pytest
from fakes.mcp import MCPFixture
from test_mcp_session import configuration, create_owner, deadline

from contractor_runtime.mcp_client.errors import MCPCleanupError, MCPError


def assert_no_sdk_tasks() -> None:
    for task in asyncio.all_tasks():
        if task is asyncio.current_task():
            continue
        for frame in task.get_stack():
            assert "/site-packages/mcp/" not in frame.f_code.co_filename


@pytest.mark.parametrize("phase", ["initialize", "tools/list", "tools/call"])
def test_cancellation_joins_sdk_tasks_in_every_network_phase(phase) -> None:
    async def scenario() -> None:
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            if phase == "tools/call":
                await owner.prepare(deadline=deadline())
                server.block_method = phase
                operation = asyncio.create_task(
                    owner.call("search", {"query": "cancel"}, deadline=deadline())
                )
            else:
                server.block_method = phase
                operation = asyncio.create_task(owner.prepare(deadline=deadline()))
            await asyncio.wait_for(server.entered.wait(), 1)
            operation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await operation
            await asyncio.gather(*(owner.close(deadline=deadline()) for _ in range(3)))
            assert owner.closed
            assert_no_sdk_tasks()
            assert len(server.calls) == (1 if phase == "tools/call" else 0)

    asyncio.run(scenario())


def test_accepted_call_with_lost_response_has_one_unknown_outcome_and_no_reconnect() -> None:
    async def scenario() -> None:
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            server.drop_call = True
            with pytest.raises(MCPError, match="outcome_unknown"):
                await owner.call("search", {"query": "accepted-once"}, deadline=deadline())
            await owner.close(deadline=deadline())
            assert len(server.calls) == 1 and len(server.sessions) == 1
            with pytest.raises(MCPError, match="session_closed"):
                await owner.call("search", {"query": "never-replayed"}, deadline=deadline())
            assert owner.closed
            assert_no_sdk_tasks()

    asyncio.run(scenario())


def test_unconfirmed_local_transport_close_retains_owner_and_original_deadline() -> None:
    class SlowClose(httpx.AsyncBaseTransport):
        def __init__(self):
            self.inner = httpx.AsyncHTTPTransport(trust_env=False)
            self.allow_close = asyncio.Event()

        async def handle_async_request(self, request):
            return await self.inner.handle_async_request(request)

        async def aclose(self):
            await self.allow_close.wait()
            await self.inner.aclose()

    async def scenario() -> None:
        async with MCPFixture() as server:
            transport = SlowClose()
            owner = create_owner(configuration(server.url), ["search"], transport=transport)
            await owner.prepare(deadline=deadline())
            with pytest.raises(MCPCleanupError):
                await owner.close(deadline=deadline(0.04))
            saved = owner._close_deadline
            await asyncio.sleep(0)
            with pytest.raises(MCPCleanupError):
                await owner.close(deadline=deadline(20))
            assert owner._close_deadline == saved and not owner.closed
            assert owner._client is not None and owner._settings is not None
            assert_no_sdk_tasks()
            # The test owns the injected failure. Drain its real pool without
            # changing the production owner's unconfirmed release outcome.
            transport.allow_close.set()
            await transport.inner.aclose()

    asyncio.run(scenario())


class OwnedTool:
    def __init__(self, name, owner):
        self.name, self.owner = name, owner

    async def close(self):
        return


class OwnedFactory:
    ref = "mcp@1"
    exported_tools = frozenset()
    infrastructure_channels = MappingProxyType({})

    async def probe(self):
        return "allocation"

    async def create_selected(self, *, selected, resources, **kwargs):
        self.owner = resources.mcp
        assert self.owner.schema_digest is not None
        self.created = {name: OwnedTool(name, self.owner) for name in selected}
        return self.created


@pytest.mark.parametrize("operation", ["finalize", "lease", "cancel_prepare", "failed_prepare"])
def test_allocation_owns_session_before_prepare_and_closes_it_on_every_exit(
    tmp_path, operation, monkeypatch
):
    from datetime import timedelta

    from fakes.worker_runtime import StubADKWorkerRuntimeFactory
    from test_allocation import NOW, make_spec, resign_template

    import contractor_runtime.allocation.preparation as module
    from contractor_runtime.allocation import AllocationError, AllocationService
    from contractor_runtime.capabilities import discover_capabilities
    from contractor_runtime.contracts.allocation import (
        FinalizeAllocationRequest,
        ReleaseAllocationRequest,
    )
    from contractor_runtime.contracts.base import API_VERSION
    from contractor_runtime.contracts.settings import (
        RuntimeCredentialRef,
        ToolsetRef,
        ToolsetSelection,
    )
    from contractor_runtime.factories import FactoryRegistry
    from contractor_runtime.mcp_client.session import MCPSessionOwner
    from contractor_runtime.state import ProcessState, RuntimeState
    from contractor_runtime.workspace import LocalWorkdirFactory

    owners = []

    def own(*args, **kwargs):
        owner = MCPSessionOwner(*args, **kwargs)
        owners.append(owner)
        return owner

    monkeypatch.setattr(module, "MCPSessionOwner", own)

    async def scenario():
        async with MCPFixture() as server:
            factory = OwnedFactory()
            registry = FactoryRegistry(
                worker_runtimes={"adk@1": StubADKWorkerRuntimeFactory()},
                sandbox_profiles={"local-workdir@1": LocalWorkdirFactory(tmp_path)},
                toolsets={"mcp@1": factory},
            )
            state = RuntimeState(instance_id="mcp-lifecycle")
            await state.mark_registered()
            exits = []
            service = AllocationService(
                state,
                registry,
                await discover_capabilities(registry),
                a2a_base_url="https://runtime.example",
                now=lambda: NOW,
                force_exit=exits.append,
            )
            spec = make_spec()
            spec.agent_template.toolsets = [
                ToolsetSelection(
                    ref=ToolsetRef(toolsetId="mcp", version="1"), tools=["search", "fetch"]
                )
            ]
            spec.runtime_settings.mcp = configuration(server.url)
            spec.resolved_runtime_config_provenance.runtime_credential_refs = [
                RuntimeCredentialRef(credentialId="docs-key", kind="mcp-gateway-key@1")
            ]
            resign_template(spec.agent_template)
            if operation == "cancel_prepare":
                server.block_method = "tools/list"
                prepare = asyncio.create_task(service.prepare(spec))
                await asyncio.wait_for(server.entered.wait(), 2)
                prepare.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await prepare
                assert (await state.snapshot()).process_state is ProcessState.IDLE
            elif operation == "failed_prepare":
                server.pages = [[{"name": "other", "inputSchema": {"type": "object"}}]]
                with pytest.raises(AllocationError) as failure:
                    await service.prepare(spec)
                assert failure.value.code == "allocation_preparation_failed"
                assert not failure.value.retryable
                assert (await state.snapshot()).process_state is ProcessState.IDLE
            else:
                await service.prepare(spec)
                assert factory.owner is owners[0]
                if operation == "lease":
                    await service.expire_control_lease(1)
                    assert (await state.snapshot()).process_state is ProcessState.FENCED
                else:
                    await service.finalize(
                        FinalizeAllocationRequest(
                            apiVersion=API_VERSION,
                            allocationId=spec.allocation_id,
                            finalizationId="finish-mcp",
                            deadline=NOW + timedelta(seconds=2),
                        )
                    )
                await service.release(
                    ReleaseAllocationRequest(
                        apiVersion=API_VERSION, allocationId=spec.allocation_id
                    )
                )
                await service.confirm_release(spec.allocation_id)
            assert len(owners) == 1 and owners[0].closed and not exits
            assert_no_sdk_tasks()

    asyncio.run(scenario())


def test_failed_prepare_retains_the_fenced_owner_and_rejects_release_confirmation(
    tmp_path, monkeypatch
):
    from fakes.worker_runtime import StubADKWorkerRuntimeFactory
    from test_allocation import NOW, make_spec, resign_template

    import contractor_runtime.allocation.preparation as module
    from contractor_runtime.allocation import AllocationError, AllocationService
    from contractor_runtime.capabilities import discover_capabilities
    from contractor_runtime.contracts.allocation import ReleaseAllocationRequest
    from contractor_runtime.contracts.base import API_VERSION
    from contractor_runtime.contracts.settings import (
        RuntimeCredentialRef,
        ToolsetRef,
        ToolsetSelection,
    )
    from contractor_runtime.factories import FactoryRegistry
    from contractor_runtime.mcp_client.session import MCPSessionOwner
    from contractor_runtime.state import ProcessState, RuntimeState
    from contractor_runtime.workspace import LocalWorkdirFactory

    class UnconfirmedOwner(MCPSessionOwner):
        async def close(self, **kwargs):
            await super().close(**kwargs)
            raise MCPCleanupError

    monkeypatch.setattr(module, "MCPSessionOwner", UnconfirmedOwner)

    async def scenario():
        async with MCPFixture() as server:
            server.pages = [[{"name": "other", "inputSchema": {"type": "object"}}]]
            registry = FactoryRegistry(
                worker_runtimes={"adk@1": StubADKWorkerRuntimeFactory()},
                sandbox_profiles={"local-workdir@1": LocalWorkdirFactory(tmp_path)},
                toolsets={"mcp@1": OwnedFactory()},
            )
            state = RuntimeState(instance_id="mcp-unconfirmed")
            await state.mark_registered()
            exits = []
            service = AllocationService(
                state,
                registry,
                await discover_capabilities(registry),
                a2a_base_url="https://runtime.example",
                now=lambda: NOW,
                force_exit=exits.append,
            )
            spec = make_spec()
            spec.agent_template.toolsets = [
                ToolsetSelection(ref=ToolsetRef(toolsetId="mcp", version="1"), tools=["search"])
            ]
            spec.runtime_settings.mcp = configuration(server.url)
            spec.resolved_runtime_config_provenance.runtime_credential_refs = [
                RuntimeCredentialRef(credentialId="docs-key", kind="mcp-gateway-key@1")
            ]
            resign_template(spec.agent_template)
            with pytest.raises(AllocationError):
                await service.prepare(spec)
            owner = service._allocations[spec.allocation_id]
            assert owner._preparation.mcp.closed
            assert exits == [70]
            assert (await state.snapshot(spec.allocation_id)).process_state is ProcessState.FENCED
            with pytest.raises(AllocationError, match="cleanup"):
                await service.release(
                    ReleaseAllocationRequest(
                        apiVersion=API_VERSION, allocationId=spec.allocation_id
                    )
                )
            with pytest.raises(AllocationError, match="cleanup"):
                await service.confirm_release(spec.allocation_id)
            assert service._allocations[spec.allocation_id] is owner
            assert_no_sdk_tasks()

    asyncio.run(scenario())


def test_known_auth_rejection_stays_distinct_from_lost_reply_and_business_error():
    async def scenario():
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            server.result["isError"] = True
            result = await owner.call("search", {"query": "business"}, deadline=deadline())
            assert result.response.isError
            server.status = 401
            with pytest.raises(MCPError, match="authentication_failed"):
                await owner.call("search", {"query": "auth"}, deadline=deadline())
            await owner.close(deadline=deadline())
            assert len(server.calls) == 2

    asyncio.run(scenario())


def test_close_before_sdk_task_start_settles_the_prepare_waiter():
    async def scenario():
        owner = create_owner(configuration("https://gateway.example/mcp"), ["search"])
        preparing = asyncio.create_task(owner.prepare(deadline=deadline()))
        await asyncio.sleep(0)
        assert owner._task is not None and not owner._started
        await owner.close(deadline=deadline())
        with pytest.raises(MCPError, match="session_closed"):
            await preparing
        assert owner.closed
        assert_no_sdk_tasks()

    asyncio.run(scenario())


def test_confirmed_close_erases_the_retained_http_headers_and_cookies():
    async def scenario():
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            client = owner._client
            assert client.headers.get("x-litellm-api-key") and client.cookies
            await owner.close(deadline=deadline())
            assert client.is_closed and not client.headers and not client.cookies
            assert owner._settings is None and owner._client is None

    asyncio.run(scenario())
