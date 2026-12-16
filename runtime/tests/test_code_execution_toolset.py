from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest
from fakes.worker_state import WorkerStateStore
from google.adk.tools import FunctionTool

from contractor_runtime.sandbox.contracts import (
    ExecutionResult,
    ExecutionStatus,
    SandboxContractError,
    SandboxErrorCode,
)
from contractor_runtime.sandbox.podman.settings import PodmanSettings
from contractor_runtime.toolsets.code_execution.tools import (
    CodeExecutionToolsetFactory,
    ExecCommandTool,
)
from contractor_runtime.toolsets.common.execution import SandboxExecutionFailed


class Executor:
    networked = False

    def __init__(self, result=None):
        self.calls = []
        self.result = result or ExecutionResult(
            ExecutionStatus.COMPLETED, 3, "secret output", "", False, False, 5, stdout_bytes=13
        )

    async def execute(self, request, *, deadline):
        self.calls.append((request, deadline))
        return self.result


def test_exact_schema_nonzero_result_and_content_free_metrics():
    async def scenario():
        state = WorkerStateStore()
        executor = Executor()
        tool = ExecCommandTool(executor, state.resources)
        declaration = FunctionTool(tool)._get_declaration()
        assert set(declaration.parameters_json_schema["properties"]) == {
            "command",
            "cwd",
            "timeout_seconds",
            "action",
            "session_id",
            "stdin",
        }
        command = "printf '%s' 'private; $(shell)'; exit 3"
        result = await tool(command, "src")
        assert result == executor.result.observation()
        assert result["status"] == "completed" and result["exitCode"] == 3
        assert executor.calls[0][0].command == command
        assert executor.calls[0][0].timeout_seconds == 300
        assert declaration.parameters_json_schema["properties"]["timeout_seconds"]["default"] == 300
        assert "defaults to 300" in declaration.description
        encoded = json.dumps(state.metrics.counters) + state.metrics.tool_calls[0].model_dump_json()
        assert "private" not in encoded and "secret output" not in encoded
        assert state.metrics.counters["sandbox.stdout_bytes"] == 13

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "args",
    [
        {"command": ""},
        {"command": "a" * 65537},
        {"command": "я" * 32769},
        {"command": "x\x00"},
        {"command": "\ud800"},
        {"command": 3},
        {"command": "true", "cwd": "../escape"},
        {"command": "true", "cwd": "/tmp"},
        {"command": "true", "cwd": "link/../src"},
        {"command": "true", "cwd": None},
        {"command": "true", "timeout_seconds": True},
        {"command": "true", "timeout_seconds": 0},
        {"command": "true", "timeout_seconds": 3601},
        {"command": "true", "timeout_seconds": 1.2},
    ],
)
def test_invalid_arguments_launch_nothing(args):
    async def scenario():
        executor = Executor()
        state = WorkerStateStore()
        tool = ExecCommandTool(executor, state.resources)
        assert isinstance(tool.contractor_raw_argument_error(args), SandboxContractError)
        result = await tool(**args)
        assert result["status"] == "failed" and result["exitCode"] is None
        assert executor.calls == [] and state.resources.execution.failure is None

    asyncio.run(scenario())


@pytest.mark.parametrize("networked", [False, True])
def test_description_tracks_the_allocation_even_when_both_profiles_are_available(networked):
    settings = PodmanSettings(
        enabled=True,
        network_enabled=True,
        image="private.example/image@sha256:" + "a" * 64,
        owner="private-owner",
        tmpfs_bytes=67108864,
        workspace_quota=True,
        preview_bytes=4096,
        output_max_bytes=131072,
    )
    executor = Executor()
    executor.networked = networked
    tool = ExecCommandTool(executor, WorkerStateStore().resources, settings=settings)
    description = FunctionTool(tool)._get_declaration().description
    assert ("Network enabled under operator policy" in description) is networked
    assert ("Network disabled" in description) is not networked
    assert ("/opt/contractor/wheels" in description) is not networked
    assert "python3 -m pip install --user" in description and "/tmp/.local" in description
    assert all(f"{n} bytes" in description for n in (67108864, 4096, 131072))
    assert "Python 3" in description
    assert "/workspace holds at most 2147483648 bytes" in description
    assert "private.example" not in description and "private-owner" not in description


@pytest.mark.parametrize("action", ["run", "start"])
@pytest.mark.parametrize(("timeout", "seconds"), [(None, 300), (120, 120), (600, 600)])
def test_tool_command_deadline_uses_declared_default_or_explicit_duration(
    monkeypatch, action, timeout, seconds
):
    from datetime import timedelta

    now = datetime(2026, 12, 17, tzinfo=UTC)

    class Clock:
        @staticmethod
        def now(tz):
            return now.astimezone(tz)

    monkeypatch.setattr("contractor_runtime.toolsets.code_execution.tools.datetime", Clock)

    async def scenario():
        executor = Executor()
        tool = ExecCommandTool(
            executor, WorkerStateStore().resources, settings=PodmanSettings(command_max_seconds=600)
        )
        args = {"action": action, "command": "true"}
        if timeout is not None:
            args["timeout_seconds"] = timeout
        assert "from 1 to 600 seconds" in tool.description
        assert tool.contractor_raw_argument_error(args) is None
        await tool(**args)
        [(request, deadline)] = executor.calls
        assert request.timeout_seconds == seconds
        assert deadline == now + timedelta(seconds=seconds)

    asyncio.run(scenario())


def test_operator_maximum_is_advertised_and_larger_timeouts_are_rejected():
    async def scenario():
        policy = PodmanSettings(command_max_seconds=300, stop_grace_seconds=5)
        factory = CodeExecutionToolsetFactory(settings=lambda: policy)
        executor = Executor()
        state = WorkerStateStore()
        tools = await factory.create_selected(
            selected=["exec_command"],
            sandbox_executor=executor,
            allocation_id="a",
            run_id="r",
            namespace="n",
            runtime_settings=None,
            workspace=None,
            resources=state.resources,
        )
        tool = tools["exec_command"]
        declaration = FunctionTool(tool)._get_declaration()
        assert "/workspace holds at most" not in declaration.description
        assert "from 1 to 300 seconds" in declaration.description
        assert "up to 6 seconds kept for cleanup" in declaration.description
        too_long = {"command": "make", "timeout_seconds": 301}
        assert isinstance(tool.contractor_raw_argument_error(too_long), SandboxContractError)
        result = await tool(**too_long)
        assert result["errorCode"] == SandboxErrorCode.INVALID_COMMAND.value
        assert executor.calls == [] and state.resources.execution.failure is None
        longest = {"command": "make", "timeout_seconds": 300}
        assert tool.contractor_raw_argument_error(longest) is None
        assert (await tool("make", timeout_seconds=300))["status"] == "completed"
        assert executor.calls[0][0].timeout_seconds == 300

    asyncio.run(scenario())


def test_selected_factory_never_advertises_or_hands_out_unselected_executor():
    async def scenario():
        factory = CodeExecutionToolsetFactory()
        kwargs = dict(
            allocation_id="a",
            run_id="r",
            namespace="n",
            runtime_settings=None,
            workspace=None,
            resources=WorkerStateStore().resources,
        )
        assert await factory.probe() == frozenset()
        assert await factory.create_selected(selected=[], **kwargs) == {}
        for selected in (["unknown"], ["exec_command"]):
            with pytest.raises(SandboxContractError):
                await factory.create_selected(selected=selected, **kwargs)
        tools = await factory.create_selected(
            selected=["exec_command"], sandbox_executor=Executor(), **kwargs
        )
        assert set(tools) == {"exec_command"}

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "code",
    [SandboxErrorCode.TIMEOUT, SandboxErrorCode.OUTPUT_LIMIT, SandboxErrorCode.OUTCOME_UNKNOWN],
)
def test_fatal_observation_blocks_further_calls(code):
    async def scenario():
        executor = Executor(
            ExecutionResult(ExecutionStatus.FAILED, None, "", "", False, False, 1, code)
        )
        state = WorkerStateStore()
        tool = ExecCommandTool(executor, state.resources)
        assert (await tool("private"))["errorCode"] == code.value
        with pytest.raises(SandboxExecutionFailed):
            await tool("must not run")
        assert len(executor.calls) == 1

    asyncio.run(scenario())


def test_adk_fatal_execution_stops_model_finalizer_and_later_invocations(tmp_path):
    from fakes.model import scripted_model, tool_call
    from test_adk_runtime import create_runtime, stage_request

    async def scenario():
        state = WorkerStateStore()
        executor = Executor(
            ExecutionResult(
                ExecutionStatus.TIMED_OUT,
                None,
                "partial",
                "",
                False,
                False,
                1,
                SandboxErrorCode.TIMEOUT,
            )
        )
        model = scripted_model(
            [tool_call("exec_command", {"command": "private"}, call_id="exec-1")]
        )
        runtime = await create_runtime(
            tmp_path, state, {"exec_command": ExecCommandTool(executor, state.resources)}, model
        )
        try:
            completion = await runtime.invoke(stage_request())
            assert completion.result is None
            assert completion.failure.code == SandboxErrorCode.TIMEOUT.value
            assert not completion.failure.retryable
            assert state.metrics.counters["llm_calls"] == 1
            assert state.metrics.counters.get("llm_errors", 0) == 0
            assert (
                await runtime.invoke(stage_request())
            ).failure.code == SandboxErrorCode.TIMEOUT.value
            assert len(executor.calls) == 1
        finally:
            from datetime import timedelta

            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())


def test_adk_rejects_extra_authority_before_binding_without_metric_content(tmp_path):
    from fakes.model import scripted_model, tool_call
    from test_adk_runtime import create_runtime, stage_request, terminal_text

    async def scenario():
        state = WorkerStateStore()
        executor = Executor()
        model = scripted_model(
            [
                tool_call(
                    "exec_command",
                    {"command": "sensitive-shell", "env": "sensitive-env"},
                    call_id="invalid-exec",
                ),
                terminal_text("Argument rejected"),
            ]
        )
        runtime = await create_runtime(
            tmp_path, state, {"exec_command": ExecCommandTool(executor, state.resources)}, model
        )
        try:
            assert (await runtime.invoke(stage_request())).result is not None
            assert executor.calls == []
            assert "sensitive" not in repr(state.metrics)
            assert state.metrics.counters["tool_calls"] == 1
        finally:
            from datetime import timedelta

            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "open", "command": "true"},
        {"action": "start"},
        {"action": "start", "command": "cat", "session_id": "1" * 32},
        {"action": "run", "command": "cat", "stdin": "private"},
        {"action": "read"},
        {"action": "write", "session_id": "1" * 32},
        {"action": "write", "session_id": "1" * 32, "stdin": "a\x00b"},
        {"action": "write", "session_id": "1" * 32, "stdin": "ю" * 32769},
        {"action": "write", "session_id": "1" * 32, "stdin": "\ud800"},
        {"action": "write", "session_id": "1" * 32, "stdin": 123},
        {"action": "eof", "session_id": "1" * 32, "stdin": "x"},
        {"action": "stop", "session_id": "1" * 32, "cwd": "dir"},
        {"action": "read", "session_id": "1" * 32, "timeout_seconds": 60},
        {"action": "read", "session_id": "1" * 32, "command": "cat"},
        {"action": "read", "session_id": "x" * 32},
        {"action": True, "command": "cat"},
    ],
)
def test_session_action_validation_before_execution(arguments):
    executor = Executor()
    tool = ExecCommandTool(executor, WorkerStateStore().resources)
    assert isinstance(tool.contractor_raw_argument_error(arguments), SandboxContractError)
    assert not executor.calls


def test_running_observation_and_session_input_are_content_free_in_metrics():
    async def scenario():
        state = WorkerStateStore()
        token = "b" * 32
        result = ExecutionResult(
            ExecutionStatus.RUNNING,
            None,
            "answer",
            "",
            False,
            False,
            8,
            stdout_bytes=6,
            session_id=token,
        )
        executor = Executor(result)
        tool = ExecCommandTool(executor, state.resources)
        observation = await tool(action="write", session_id=token, stdin="private input\n")
        assert observation["status"] == "running" and observation["sessionId"] == token
        assert observation["exitCode"] is None and observation["stdout"] == "answer"
        request = executor.calls[0][0]
        assert request.stdin == "private input\n"
        encoded = state.metrics.tool_calls[0].model_dump_json() + repr(request) + repr(result)
        assert not any(value in encoded for value in (token, "private input", "answer"))

    asyncio.run(scenario())


def test_adk_receives_confirmed_timeout_and_continues_without_replay(tmp_path, monkeypatch):
    from datetime import timedelta

    from fakes.model import ScriptedLlm, scripted_model, tool_call
    from test_adk_runtime import create_runtime, stage_request, terminal_text

    async def scenario():
        observations = []
        original = ScriptedLlm.generate_content_async

        async def watch(self, llm_request, stream=False):
            for content in llm_request.contents:
                for part in content.parts or []:
                    if part.function_response is not None:
                        observations.append(part.function_response.response)
            async for response in original(self, llm_request, stream):
                yield response

        monkeypatch.setattr(ScriptedLlm, "generate_content_async", watch)
        state = WorkerStateStore()
        executor = Executor(
            ExecutionResult(
                ExecutionStatus.TIMED_OUT,
                None,
                "partial",
                "",
                False,
                False,
                1,
                SandboxErrorCode.TIMEOUT,
                sandbox_restarted=True,
            )
        )
        model = scripted_model(
            [
                tool_call("exec_command", {"command": "slow"}, call_id="one"),
                terminal_text("Use saved work"),
            ]
        )
        runtime = await create_runtime(
            tmp_path, state, {"exec_command": ExecCommandTool(executor, state.resources)}, model
        )
        try:
            assert (await runtime.invoke(stage_request())).result is not None
            assert len(executor.calls) == 1 and state.resources.execution.failure is None
            assert observations and "sandbox_timeout" in str(observations)
            assert any(o.get("sandboxRestarted") is True for o in observations)
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())
