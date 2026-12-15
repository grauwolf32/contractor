"""Both document formats keep the pinned progress intact after a bad finish call."""

import asyncio
import json
from collections import Counter
from unittest.mock import AsyncMock

import pytest
from fakes.worker_state import WorkerState
from google.genai import types
from test_likec4_toolset import BASE_DOCUMENT, LikeC4ToolsetFactory, likec4_module
from test_openapi_toolset import (
    MemoryArtifactClient,
    OpenAPIToolsetFactory,
    StaticWorkspaceReader,
    clean_vacuum,
    openapi_module,
    runtime_settings,
)

from contractor_runtime.contracts.allocation import PreparedDocument
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.llm.request import _tools
from contractor_runtime.worker.function_tools import ContractorFunctionTool
from contractor_runtime.worker.instrumentation import _safe_tool_response
from contractor_runtime.workspace import AllocationWorkspace


async def checked_graph(*_args, **_kwargs):
    # The test isolates argument validation and publication from the LikeC4 CLI.
    return {
        "valid": True,
        "review": {"gapCount": 0, "structure": {"elements": Counter(app=1)}},
    }


@pytest.mark.parametrize("kind", ["openapi", "likec4"])
@pytest.mark.parametrize("scope", ["reminder", "groups"])
@pytest.mark.parametrize("field", ["reviewed", "remaining"])
def test_finish_text_boundary_preserves_progress(tmp_path, monkeypatch, kind, scope, field):
    check = AsyncMock(side_effect=clean_vacuum if kind == "openapi" else checked_graph)
    if kind == "openapi":
        monkeypatch.setattr(openapi_module, "_run_vacuum", check)
    else:
        monkeypatch.setattr(likec4_module, "_run_likec4", check)
    client = MemoryArtifactClient()
    if kind == "openapi":
        factory = OpenAPIToolsetFactory(lambda *_: client)
        read = "get_openapi_info"
        seed = client.seed(
            "prior",
            kind,
            "application/yaml",
            b"""openapi: 3.0.3
info: {title: Books, version: '1'}
paths:
  /books:
    x-path-files: [app.py]
    get:
      operationId: listBooks
      responses:
        '200': {description: OK}
""",
        )
    else:
        factory = LikeC4ToolsetFactory(lambda *_: client)
        read = "read_likec4"
        seed = client.seed("prior", "architecture", "text/vnd.likec4", BASE_DOCUMENT.encode())
    source = ArtifactRef(namespace="inputs", name="source", revision="s1")
    groups = ["orders"] if scope == "groups" else []
    previous = {
        "scope": scope,
        "source": source.model_dump(),
        "document": seed.model_dump(),
        "baseline": None,
        "decision": "continue",
        "reasons": ["initial", *(["groups"] if groups else [])],
        "reviewed": "books",
        "remaining": "",
        "metrics": {},
        "openGroups": groups,
        "resolutions": [],
    }
    prior = client.seed("prior", "progress", "application/json", json.dumps(previous).encode())
    name = f"finish_{kind}_pass"

    async def scenario():
        tools = await factory.create_selected(
            selected=[read, name],
            allocation_id="allocation-1",
            run_id="run-1",
            namespace="builder",
            runtime_settings=runtime_settings(),
            workspace=AllocationWorkspace(root=tmp_path.parent, path=tmp_path),
            project_workspace=StaticWorkspaceReader(
                {
                    "app.py": (
                        "from fastapi import FastAPI\napp = FastAPI()\n"
                        "@app.get('/books')\ndef books(): return []\n"
                    )
                }
            ),
            resources=WorkerState().resources,
            prepared_document=PreparedDocument(
                toolset=f"{kind}@1", seed=seed, scope=scope, progress=prior
            ),
            scope_source=source,
        )
        finish = tools[name]
        try:
            assert (await tools[read]())["previousPass"]["reviewed"] == "books"
            wrapper = ContractorFunctionTool(finish, logical_invocation_id=lambda _: "test-call")
            verify_model_schema(wrapper, name, bool(groups))
            args = {"reviewed": "books", "remaining": "orders"}
            if groups:
                args.update(opened=[], resolved=[])
            for size in (511, 512):
                # Include a non-BMP character to distinguish code points from bytes and UTF-16.
                args[field] = "я" * (size - 1) + "📚"
                saved = await wrapper.run_async(args=args.copy(), tool_context=None)
                assert saved["ready"] and saved[field] == args[field]
                assert saved["openGroups"] == groups
            binding = client.bindings["builder", "progress"]
            before = (binding.revision, binding.data, client.write_count)
            assert check.await_count > 0
            check.reset_mock()
            args[field] += "x"
            if groups:
                args["resolved"] = [{"group": "orders", "outcome": "checked", "reason": "checked"}]
            with pytest.raises(ToolInputError) as caught:
                await wrapper.run_async(args=args.copy(), tool_context=None)
            reply = _safe_tool_response(name, caught.value)
            assert reply["error"]["code"] == "tool_input_invalid"
            assert f"{field} has 513 characters (max 512)" in reply["error"]["message"]
            assert "before document checks" in reply["error"]["message"]
            assert "я" not in reply["error"]["message"]
            assert not reply["error"]["retryable"]
            check.assert_not_awaited()
            assert not finish.document_ready()
            after = client.bindings["builder", "progress"]
            assert (after.revision, after.data, client.write_count) == before
            assert json.loads(after.data)["openGroups"] == groups
            assert json.loads(client.bindings["prior", "progress"].data) == previous
            retry = {"reviewed": "books", "remaining": ""}
            if groups:
                retry.update(opened=[], resolved=[])
                wrong = [{"group": "orders", "outcome": "invalid-value", "reason": "checked"}]
                with pytest.raises(ToolInputError) as err:
                    await wrapper.run_async(args=dict(retry, resolved=wrong), tool_context=None)
                assert "resolved[0].outcome" in str(err.value)
                assert "invalid-value" not in str(err.value)
                check.assert_not_awaited()
            result = await wrapper.run_async(args=retry, tool_context=None)
            assert result["openGroups"] == groups
            assert result["decision"] == ("continue" if groups else "stop")
            if groups:
                retry["resolved"] = [
                    {"group": "orders", "outcome": "excluded", "reason": "Outside scope"}
                ]
                closed = await wrapper.run_async(args=retry, tool_context=None)
                assert closed["decision"] == "stop" and closed["openGroups"] == []
                assert closed["resolutions"] == retry["resolved"]
        finally:
            await finish.close()

    asyncio.run(scenario())


def verify_model_schema(wrapper, name, grouped):
    # Exercise ADK plus the actual request adapter, including nested record closure.
    tool = types.Tool(function_declarations=[wrapper._get_declaration()])
    declaration = _tools([tool])[0]["function"]
    assert declaration["name"] == name
    assert "512" in declaration["description"]
    schema = declaration["parameters"]
    fields = schema["properties"]
    expected = {"reviewed", "remaining"} | ({"opened", "resolved"} if grouped else set())
    assert set(fields) == set(schema["required"]) == expected
    assert schema["additionalProperties"] is False
    assert fields["reviewed"]["minLength"] == 1
    assert "short phrase" in fields["reviewed"]["description"]
    assert fields["reviewed"]["maxLength"] == fields["remaining"]["maxLength"] == 512
    if not grouped:
        return
    assert fields["opened"]["maxItems"] == fields["resolved"]["maxItems"] == 32
    assert fields["opened"]["items"]["maxLength"] == 96
    entry = fields["resolved"]["items"]
    assert entry["additionalProperties"] is False
    assert set(entry["required"]) == {"group", "outcome", "reason"}
    assert entry["properties"]["outcome"]["enum"] == ["checked", "excluded"]
    assert entry["properties"]["reason"]["maxLength"] == 160
    assert entry["properties"]["group"]["maxLength"] == 96
