from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from contractor_runtime.llm.client import GatewayRequestError, new_gateway_client
from contractor_runtime.llm.cost import CostCollector, model_cost_phase
from contractor_runtime.llm.openai import GatewayModelError, OpenAICompatibleGatewayLlm


@pytest.mark.parametrize("gateway_estimate", [False, True])
def test_physical_retries_and_auxiliary_phases_keep_cost_once(
    monkeypatch: pytest.MonkeyPatch, gateway_estimate: bool
):
    async def scenario():
        calls = 0
        closed = []

        async def send(request):
            nonlocal calls
            calls += 1
            response = httpx.Response(
                503 if calls == 1 else 200,
                headers=(
                    {"x-litellm-response-cost": "0.00019779999999999998"}
                    if gateway_estimate
                    else {"llm_provider-x-litellm-response-cost": "0.00000625"}
                ),
                json={"usage": {} if gateway_estimate else {"cost": 0.00000625}, "choices": []},
            )
            closed.append(response)
            return response

        async def no_delay(_):
            return None

        monkeypatch.setattr("contractor_runtime.llm.client.sleep", no_delay)
        collector = CostCollector()
        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            handle = new_gateway_client(
                base_url="http://gateway.test/v1",
                api_key="secret-canary",
                timeout_seconds=10,
                http_client=client,
            )
            handle.cost_observer = collector.observe
            payload = {"model": "openrouter/test", "messages": [{"role": "user", "content": "x"}]}
            await handle.complete(payload)
            for phase in ("compaction", "finalization", "summarization"):
                with model_cost_phase(phase):
                    await handle.complete(payload)
            await handle.close()
        cost = collector.snapshot(0)
        assert cost.calls == 5
        assert sum(g.calls for g in cost.groups) == 5
        assert {g.phase for g in cost.groups} == {
            "main",
            "compaction",
            "finalization",
            "summarization",
        }
        assert next(g for g in cost.groups if g.phase == "main").amount == (
            "0.0003956" if gateway_estimate else "0.0000125"
        )
        assert {g.source for g in cost.groups} == {"gateway" if gateway_estimate else "provider"}
        assert all(response.is_closed for response in closed)
        assert "secret-canary" not in cost.model_dump_json()

    asyncio.run(scenario())


def test_gateway_float_tail_run_keeps_all_seven_observed_costs():
    async def scenario():
        observations = iter(
            (
                "0.00016399999999999997",
                "0.000187",
                "0.00020609999999999997",
                "0.00019779999999999998",
                "0.0002181",
                "0.0002109",
                "5.92e-05",
            )
        )

        async def send(request):
            return httpx.Response(
                200, headers={"x-litellm-response-cost": next(observations)}, json={}
            )

        collector = CostCollector()
        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            handle = new_gateway_client(
                base_url="http://gateway.test/v1",
                api_key=None,
                timeout_seconds=10,
                http_client=client,
            )
            handle.cost_observer = collector.observe
            for phase in ("main", "main", "main", "compaction", "main", "main", "finalization"):
                with model_cost_phase(phase):
                    await handle.complete({"model": "worker-model"})
            await handle.close()
        cost = collector.snapshot(7)
        assert cost.calls == 7
        assert sum(g.calls for g in cost.groups) == 7
        assert {(g.phase, g.calls, g.amount) for g in cost.groups} == {
            ("main", 5, "0.0009861"),
            ("compaction", 1, "0.0001978"),
            ("finalization", 1, "0.0000592"),
        }
        assert {g.source for g in cost.groups} == {"gateway"}

    asyncio.run(scenario())


def test_rejected_adk_response_keeps_cost_without_inventing_output():
    async def scenario():
        collector = CostCollector()

        async def send(request):
            return httpx.Response(200, json={"usage": {"cost": 0.1}, "choices": []})

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            handle = new_gateway_client(
                base_url="http://gateway.test/v1",
                api_key=None,
                timeout_seconds=10,
                http_client=client,
            )
            handle.cost_observer = collector.observe
            model = OpenAICompatibleGatewayLlm(model="openrouter/test", client_handle=handle)
            request = LlmRequest(
                contents=[types.Content(role="user", parts=[types.Part(text="x")])]
            )
            with pytest.raises(GatewayModelError):
                async for _ in model.generate_content_async(request):
                    pytest.fail("invalid model output accepted")
            await model.close()
        assert collector.snapshot(0).groups[0].amount == "0.1"
        assert collector.snapshot(0).calls == 1

    asyncio.run(scenario())


def test_cost_bounds_missing_and_snapshot_isolation():
    collector = CostCollector()
    for i in range(65):
        collector.observe(f"model-{i}", {"x-litellm-response-cost": "1e-18"}, b"{}")
    snapshot = collector.snapshot(0)
    assert snapshot.calls == 65
    assert len(snapshot.groups) == 64
    assert sum(g.calls for g in snapshot.groups) == 64
    snapshot.groups[0].amount = "99"
    assert collector.snapshot(0).groups[0].amount == "0.000000000000000001"
    collector.observe("model-0", {"x-litellm-response-cost": "Infinity"}, b"{}")
    assert collector.snapshot(0).calls == 66
    assert sum(g.calls for g in collector.snapshot(0).groups) == 64
    assert "body" not in json.loads(collector.snapshot(0).model_dump_json())


@pytest.mark.parametrize(
    ("header", "raw", "expected"),
    [
        ("llm_provider-x-litellm-response-cost", "0.1", "0.1"),
        ("x-litellm-response-cost", "7.499999999999999e-06", "0.0000075"),
    ],
)
def test_cancelled_response_keeps_observed_header_and_closes_stream(header, raw, expected):
    async def scenario():
        entered = asyncio.Event()
        closed = asyncio.Event()

        class PausedStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                entered.set()
                await asyncio.Event().wait()
                yield b"{}"

            async def aclose(self):
                closed.set()

        async def send(request):
            return httpx.Response(
                200,
                headers={header: raw},
                stream=PausedStream(),
            )

        collector = CostCollector()
        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            handle = new_gateway_client(
                base_url="http://gateway.test/v1",
                api_key=None,
                timeout_seconds=10,
                http_client=client,
            )
            handle.cost_observer = collector.observe
            task = asyncio.create_task(handle.complete({"model": "selected-model"}))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert closed.is_set()
            assert collector.snapshot(0).calls == 1
            assert collector.snapshot(0).groups[0].amount == expected
            await handle.close()

    asyncio.run(scenario())


def test_openrouter_single_decode_keeps_exact_money_and_adapter_types(monkeypatch):
    body = (
        b'{"choices":[{"message":{"content":"'
        + b"x" * (512 * 1024)
        + b'"}}],"usage":{"cost":0.123456789012345678},"extra":[0.123456789012345679,2.0]}'
    )
    loads = json.loads
    decodes = 0

    def counted(data, *args, **kwargs):
        nonlocal decodes
        if data == body:
            decodes += 1
        return loads(data, *args, **kwargs)

    async def scenario():
        collector = CostCollector()
        sent = 0

        async def send(request):
            nonlocal sent
            sent += 1
            if sent == 1:
                return httpx.Response(503, content=b'{"usage":{"cost":1e9999999999999999999}}')
            return httpx.Response(200, content=body)

        async def no_wait(_):
            pass

        monkeypatch.setattr(json, "loads", counted)
        monkeypatch.setattr("contractor_runtime.llm.client.sleep", no_wait)
        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            handle = new_gateway_client(
                base_url="http://gateway.test/v1",
                api_key=None,
                timeout_seconds=10,
                http_client=client,
            )
            handle.cost_observer = collector.observe
            result = await handle.complete({"model": "openrouter/test"})
            await handle.close()
        assert decodes == 1
        assert type(result["usage"]["cost"]) is float
        assert all(type(value) is float for value in result["extra"])
        assert result["usage"]["cost"] == result["extra"][0]
        cost = collector.snapshot(1)
        assert sent == cost.calls == 2
        assert [(g.calls, g.amount) for g in cost.groups] == [(1, "0.123456789012345678")]

    asyncio.run(scenario())


@pytest.mark.parametrize("body", [b'{"usage":{"cost":1,"cost":2}}', b'{"x":NaN}', b"{} {}"])
def test_openrouter_invalid_envelope_keeps_header_observation(body):
    async def scenario():
        collector = CostCollector()

        async def send(request):
            return httpx.Response(
                200, content=body, headers={"llm_provider-x-litellm-response-cost": "0.02"}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            handle = new_gateway_client(
                base_url="http://gateway.test/v1",
                api_key=None,
                timeout_seconds=10,
                http_client=client,
            )
            handle.cost_observer = collector.observe
            with pytest.raises(GatewayRequestError) as caught:
                await handle.complete({"model": "openrouter/test"})
            assert caught.value.provider_error_type == "InvalidGatewayResponse"
            await handle.close()
        cost = collector.snapshot(0)
        assert cost.calls == 1 and cost.groups[0].amount == "0.02"

    asyncio.run(scenario())


def test_single_charge_interval_excludes_prior_prices_unpriced_attempts_and_retries():
    c = CostCollector()
    c.observe("test", {"x-litellm-response-cost": "1.0"}, b"")
    start = c.attempt_count()
    assert c.single_charge_since(start, "main") is None
    c.observe("test", {"x-litellm-response-cost": "0.0300"}, b"")
    assert c.single_charge_since(start, "main") == ("gateway", "0.03")
    assert c.single_charge_since(start, "compaction") is None
    c.observe("test", {"llm_provider-x-litellm-response-cost": "0"}, b"")
    assert c.single_charge_since(start, "main") is None
    assert c.single_charge_since(start + 1, "main") == ("provider", "0")
    c.observe("test", {}, b"")
    assert c.single_charge_since(start + 2, "main") is None
    assert c.snapshot(0).calls == 4
    assert sorted(g.amount for g in c.snapshot(0).groups) == ["0", "1.03"]


def test_saturated_counter_never_attributes_a_price(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("contractor_runtime.llm.cost.MAX_EXACT_INTEGER", 2)
    collector = CostCollector()
    collector.observe("test", {"x-litellm-response-cost": "0.12"}, b"")
    start = collector.attempt_count()
    collector.observe("test", {"x-litellm-response-cost": "0.23"}, b"")
    assert collector.single_charge_since(start, "main") is None
