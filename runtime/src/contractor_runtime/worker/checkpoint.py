"""One joined, isolated ADK turn. Only public conversation parts cross allocations."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from google.adk.events import Event
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.genai import types
from pydantic import Field

from contractor_runtime.contracts.base import WireModel
from contractor_runtime.threads import to_thread_until_done
from contractor_runtime.worker.prompts import _task_prompt

if TYPE_CHECKING:
    from google.adk.sessions.session import Session

    from contractor_runtime.artifacts import ArtifactClient
    from contractor_runtime.contracts.artifacts import ArtifactRef
    from contractor_runtime.contracts.worker import StageContentRequest
    from contractor_runtime.factories import WorkerBuildContext
    from contractor_runtime.worker.budget import _InvocationBudget
    from contractor_runtime.worker.sessions import WorkerSessionLifecycle

LIMIT = 4 << 20
MEDIA_TYPE = "application/vnd.contractor.worker-checkpoint+json"


def question_tool(options: list[str]) -> LongRunningFunctionTool:
    async def ask_human(question: str):
        if not isinstance(question, str) or not question.strip() or len(question.encode()) > 2048:
            raise ValueError("Invalid owner question")
        return None

    ask_human.__doc__ = (
        "Ask the owner one question before writing the result. The owner chooses one of "
        + ", ".join(options)
        + ". Wait for the answer before continuing."
    )
    return LongRunningFunctionTool(ask_human)


class Snapshot(WireModel):
    version: Literal[1]
    run_id: str
    source: str
    template_digest: str
    model_digest: str
    invocation_id: str = Field(min_length=1, max_length=128)
    sdk_invocation_id: str
    session_id: str = Field(pattern=r"^adk-session-[a-f0-9]{32}$")
    question: str
    operation_id: int = Field(gt=0)
    model_calls: int = Field(gt=0)
    tool_calls: int = Field(gt=0)
    total_tokens: int = Field(ge=0)
    events: list[dict[str, Any]] = Field(min_length=2, max_length=512)


class Delivery(WireModel):
    snapshot: Snapshot
    answer: str
    request_id: str = Field(min_length=1, max_length=128)


def _project(event: Event) -> dict[str, Any] | None:
    if event.partial or event.error_code or event.author not in {"user", "contractor_worker"}:
        raise ValueError("Unsettled checkpoint event")
    if not event.content:
        return None
    parts = []
    for part in event.content.parts or []:
        if part.thought:
            continue
        if part.function_call is not None:
            call = part.function_call
            if call.name not in {"read_artifact", "read_input", "list_artifacts", "ask_human"}:
                raise ValueError("Cannot pause after an effect")
            args = dict(call.args or {})
            if call.name == "list_artifacts":
                args.pop("cursor", None)
            parts.append({"function_call": {"id": call.id, "name": call.name, "args": args}})
        elif part.function_response is not None:
            result = part.function_response
            response = dict(result.response or {})
            if result.name == "list_artifacts":
                response.pop("nextCursor", None)
            parts.append(
                {
                    "function_response": {
                        "id": result.id,
                        "name": result.name,
                        "response": response,
                    }
                }
            )
        elif part.text is not None:
            parts.append({"text": part.text})
        else:
            raise ValueError("Unsupported conversation part")
    if not parts:
        return None
    return {
        "id": event.id,
        "invocation_id": event.invocation_id,
        "author": event.author,
        "timestamp": event.timestamp,
        "content": {"role": event.content.role, "parts": parts},
        "long_running_tool_ids": sorted(event.long_running_tool_ids or ()),
    }


def _validate(
    s: Snapshot, c: WorkerBuildContext, request: StageContentRequest
) -> tuple[list[Event], str]:
    policy = c.model_policy
    if (
        c.ask_human is None
        or policy is None
        or c.template_ref is None
        or s.run_id != c.run_id
        or s.source != c.ask_human.source_stage_execution_id
        or s.template_digest != c.template_ref.digest
        or s.model_digest != policy.ref.digest
        or s.sdk_invocation_id != s.invocation_id
        or s.model_calls >= (policy.max_model_calls or 0)
        or s.tool_calls >= (policy.max_tool_calls or 0)
        or s.total_tokens >= (policy.max_total_tokens or 0)
        or not s.question.strip()
        or len(s.question.encode()) > 2048
        or len(s.model_dump_json(by_alias=True).encode()) > LIMIT
    ):
        raise ValueError("Incompatible checkpoint")
    events = []
    seen = set()
    calls = {}
    pending = {}
    numbers = {s.operation_id}
    for data in s.events:
        event = Event.model_validate(data)
        if (
            not event.id
            or event.id in seen
            or event.invocation_id != s.sdk_invocation_id
            or _project(event) != data
        ):
            raise ValueError("Invalid event identity")
        seen.add(event.id)
        events.append(event)
        for call in event.get_function_calls():
            if not call.id or call.id in calls or event.author == "user":
                raise ValueError("Duplicate tool call")
            calls[call.id] = call.name
            pending[call.id] = call.name
            if call.name == "ask_human" and (
                call.id not in (event.long_running_tool_ids or ())
                or call.args != {"question": s.question}
            ):
                raise ValueError("Invalid question")
        for response in event.get_function_responses():
            number = (response.response or {}).get("operationId")
            if (
                not response.id
                or pending.pop(response.id, None) != response.name
                or response.name == "ask_human"
                or type(number) is not int
                or number in numbers
            ):
                raise ValueError("Invalid tool response")
            numbers.add(number)
    if (
        events[0].author != "user"
        or not events[0].content
        or events[0].content.parts != [types.Part(text=_task_prompt(request))]
        or list(pending.values()) != ["ask_human"]
        or len(calls) != s.tool_calls
        or numbers != set(range(1, s.tool_calls + 1))
        or s.model_calls != sum(e.content is not None and e.content.role == "model" for e in events)
    ):
        raise ValueError("Invalid conversation")
    return events, next(iter(pending))


def _encode(
    c: WorkerBuildContext,
    session: Session,
    request: StageContentRequest,
    budget: _InvocationBudget,
    invocation: str,
    operation: int,
) -> bytes:
    if (
        len(session.events) > 512
        or budget.token_usage_unavailable
        or c.model_policy is None
        or c.template_ref is None
    ):
        raise ValueError("Cannot export checkpoint")
    items = []
    size = 0
    asks = []
    for event in session.events:
        item = _project(event)
        if item is not None:
            size += len(
                json.dumps(
                    item, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode()
            )
            if size > LIMIT:
                raise ValueError("Checkpoint exceeds limit")
            items.append(item)
        asks.extend(
            (call.args or {}).get("question")
            for call in event.get_function_calls()
            if call.name == "ask_human"
        )
    if len(asks) != 1:
        raise ValueError("Expected one question")
    snapshot = Snapshot(
        version=1,
        runId=c.run_id,
        source=c.stage_execution_id,
        templateDigest=c.template_ref.digest,
        modelDigest=c.model_policy.ref.digest,
        invocationId=invocation,
        sdkInvocationId=invocation,
        sessionId=session.id,
        question=asks[0],
        operationId=operation,
        modelCalls=budget.model_calls,
        toolCalls=budget.tool_calls,
        totalTokens=budget.total_tokens,
        events=items,
    )
    _validate(snapshot, c, request)
    return snapshot.model_dump_json(by_alias=True).encode()


def _decode(
    data: bytes, c: WorkerBuildContext, request: StageContentRequest
) -> tuple[Snapshot, list[Event]]:
    if len(data) > LIMIT + 4096:
        raise ValueError("Oversized checkpoint")
    value = Delivery.model_validate_json(data)
    if c.ask_human is None or value.answer not in c.ask_human.options:
        raise ValueError("Invalid answer")
    s = value.snapshot
    events, call_id = _validate(s, c, request)
    identity = "answer-" + value.request_id
    if any(e.id == identity for e in events):
        raise ValueError("Duplicate answer")
    events.append(
        Event(
            id=identity,
            author="user",
            invocation_id=s.sdk_invocation_id,
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name="ask_human",
                            id=call_id,
                            response={"choice": value.answer, "operationId": s.operation_id},
                        )
                    )
                ],
            ),
        )
    )
    return s, events


class Conversation:
    def __init__(self, context: WorkerBuildContext, client: ArtifactClient):
        self.context = context
        self.client = client
        self.pause: ArtifactRef | None = None
        self.loaded: tuple[Snapshot, list[Event]] | None = None

    async def upload(
        self,
        session: Session,
        request: StageContentRequest,
        budget: _InvocationBudget,
        invocation: str,
        operation: int,
    ) -> None:
        c = self.context
        if c.ask_human is None or c.checkpoint is not None or self.pause is not None:
            raise ValueError("Unauthorized pause")
        data = await to_thread_until_done(
            _encode,
            c,
            session,
            request,
            budget,
            invocation,
            operation,
            name="worker-export-conversation",
        )
        receipt = await self.client.write_artifact(
            c.ask_human.binding(c.run_id),
            data=data,
            media_type=MEDIA_TYPE,
            expected_revision=None,
            checkpoint=True,
        )
        self.pause = receipt.artifact.require_exact()

    async def load(self, request: StageContentRequest) -> Snapshot:
        target = self.context.checkpoint
        if target is None or self.loaded is not None:
            raise ValueError("Unauthorized restore")
        response = await self.client.read_artifact(
            target.artifact, checkpoint=True, max_bytes=LIMIT + 4096
        )
        if response.media_type != MEDIA_TYPE or response.artifact != target.artifact:
            raise ValueError("Wrong revision")
        self.loaded = await to_thread_until_done(
            _decode, response.data, self.context, request, name="worker-restore-conversation"
        )
        return self.loaded[0]

    async def install(self, lifecycle: WorkerSessionLifecycle, budget: _InvocationBudget) -> None:
        if self.loaded is None:
            raise ValueError("Missing checkpoint")
        s, events = self.loaded
        self.loaded = None
        active = await lifecycle.active_session()
        if active.events or active.id != s.session_id:
            raise ValueError("Expected fresh isolated session")
        budget.model_calls, budget.tool_calls, budget.total_tokens = (
            s.model_calls,
            s.tool_calls,
            s.total_tokens,
        )
        self.context.resources.operation_sources.resume_after(s.tool_calls)
        for event in events:
            await lifecycle.service.append_event(session=active, event=event)
