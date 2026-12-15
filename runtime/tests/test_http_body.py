"""Bounded response reads decode incrementally and limit received bytes."""

from __future__ import annotations

import asyncio
import gzip
import tracemalloc
import zlib
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from httpx._decoders import SUPPORTED_DECODERS
from test_caido_read_tools import FakeArtifactClient as CaidoArtifactClient
from test_caido_read_tools import create_tools as create_caido_tools
from test_http_toolset import FakeArtifactClient, close_tools, create_tools

import contractor_runtime.adapters.caido_graphql as caido_graphql
from contractor_runtime import shared_config
from contractor_runtime.http_body import (
    DECODED_CONTENT_CODINGS,
    BodyTooLarge,
    read_limited_body,
)
from contractor_runtime.toolsets.caido.tools import CaidoToolError
from contractor_runtime.toolsets.http.tools import HTTPToolError

BOMB = gzip.compress(b"\0" * (32 * 1024 * 1024))


async def chunks(content: bytes, size: int):
    for index in range(0, len(content), size):
        yield content[index : index + size]


def streamed(content: bytes, encoding: str | None, *, chunk: int = 64 * 1024) -> httpx.Response:
    headers = {} if encoding is None else {"content-encoding": encoding}
    return httpx.Response(200, headers=headers, content=chunks(content, chunk))


def read(response: httpx.Response, limit: int) -> bytes:
    return asyncio.run(read_limited_body(response, limit))


def test_optional_httpx_codecs_do_not_widen_bounded_decoding() -> None:
    # mitmproxy installs Brotli; aiter_raw must still bypass HTTPX decoders.
    assert set(SUPPORTED_DECODERS) == DECODED_CONTENT_CODINGS | {"br"}
    import brotli

    encoded = brotli.compress(b"x" * (32 * 1024 * 1024))
    assert read(streamed(encoded, "br"), len(encoded)) == encoded
    with pytest.raises(BodyTooLarge):
        read(streamed(encoded, "br"), len(encoded) - 1)


def test_a_compression_bomb_never_inflates_past_the_limit() -> None:
    assert len(BOMB) < 64 * 1024
    tracemalloc.start()
    try:
        with pytest.raises(BodyTooLarge):
            read(streamed(BOMB, "gzip"), 1024 * 1024)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # httpx alone decodes the single received chunk to 32 MiB at once.
    assert peak < 8 * 1024 * 1024


@pytest.mark.parametrize(
    ("encoding", "encode"),
    [
        (None, lambda data: data),
        ("identity", lambda data: data),
        ("gzip", gzip.compress),
        ("deflate", zlib.compress),
        # Raw deflate without the zlib wrapper, as httpx also accepts.
        ("deflate", lambda data: zlib.compress(data, wbits=-zlib.MAX_WBITS)),
        ("deflate, gzip", lambda data: gzip.compress(zlib.compress(data))),
        ("GZip", gzip.compress),
        # Unsupported codings are kept exactly as received.
        ("br", lambda data: data),
    ],
)
def test_decoding_matches_httpx_for_supported_codings(encoding, encode) -> None:
    data = bytes(range(256)) * 400
    assert read(streamed(encode(data), encoding, chunk=1000), len(data)) == data
    with pytest.raises(BodyTooLarge):
        read(streamed(encode(data), encoding, chunk=1000), len(data) - 1)


def test_received_bytes_are_limited_even_when_decoding_ignores_them() -> None:
    # Trailing data after a gzip member decodes to nothing but still arrives.
    padded = gzip.compress(b"ok") + b"\0" * 4096
    with pytest.raises(BodyTooLarge):
        read(streamed(padded, "gzip", chunk=512), 1024)


def test_malformed_compressed_content_is_a_decoding_error() -> None:
    with pytest.raises(httpx.DecodingError):
        read(streamed(b"not gzip at all", "gzip"), 1024)


@pytest.mark.parametrize(
    ("coding", "encode"),
    [
        ("gzip", gzip.compress),
        ("deflate", zlib.compress),
        ("deflate", lambda body: zlib.compress(body, wbits=-zlib.MAX_WBITS)),
        ("deflate, gzip", lambda body: gzip.compress(zlib.compress(body))),
    ],
)
def test_incomplete_compressed_streams_are_rejected(coding, encode) -> None:
    wire = encode(b'{"ok":true}')
    for end in range(len(wire)):
        with pytest.raises(httpx.DecodingError):
            read(streamed(wire[:end], coding, chunk=3), 1024)


def test_complete_outer_layer_does_not_hide_incomplete_inner_stream() -> None:
    wire = gzip.compress(zlib.compress(b'{"ok":true}')[:-1])
    with pytest.raises(httpx.DecodingError):
        read(streamed(wire, "deflate, gzip", chunk=3), 1024)


@pytest.mark.parametrize(
    ("coding", "encode"), [("gzip", gzip.compress), ("deflate", zlib.compress)]
)
def test_complete_compressed_empty_payload_is_valid(coding, encode) -> None:
    assert read(streamed(encode(b""), coding, chunk=3), 1024) == b""


@pytest.mark.parametrize(
    ("coding", "encode"),
    [
        ("deflate", zlib.compress),
        ("deflate", lambda body: zlib.compress(body, wbits=-zlib.MAX_WBITS)),
        ("deflate, gzip", lambda body: gzip.compress(zlib.compress(body, wbits=-zlib.MAX_WBITS))),
        ("gzip, deflate", lambda body: zlib.compress(gzip.compress(body), wbits=-zlib.MAX_WBITS)),
    ],
)
@pytest.mark.parametrize("body", [b"", b"hello from a raw stream", bytes(range(256))])
def test_deflate_decoding_is_independent_of_transport_splits(coding, encode, body) -> None:
    wire = encode(body)
    assert read(streamed(wire, coding, chunk=1), 1024) == body
    for split in range(1, len(wire)):

        async def split_body(boundary=split):
            yield wire[:boundary]
            yield wire[boundary:]

        response = httpx.Response(200, headers={"content-encoding": coding}, content=split_body())
        assert read(response, 1024) == body


@pytest.mark.parametrize("wbits", [zlib.MAX_WBITS, -zlib.MAX_WBITS])
@pytest.mark.parametrize("suffix", ["junk", "stream"])
@pytest.mark.parametrize("partition", ["same", "boundary", "bytes"])
def test_deflate_rejects_trailing_data(wbits, suffix, partition):
    first = zlib.compress(b"One", wbits=wbits)
    tail = b"oops" if suffix == "junk" else zlib.compress(b"Two", wbits=wbits)
    wire = first + tail
    size = {"same": len(wire), "boundary": len(first), "bytes": 1}[partition]
    with pytest.raises(httpx.DecodingError):
        read(streamed(wire, "deflate", chunk=size), 1024)
    with pytest.raises(httpx.DecodingError):
        read(streamed(gzip.compress(wire), "deflate, gzip", chunk=size), 1024)


def test_corrupt_wrapped_deflate_is_not_reinterpreted_as_raw() -> None:
    wire = zlib.compress(b"hello from a wrapped stream")
    wire = wire[:-1] + bytes([wire[-1] ^ 1])
    for chunk in (1, 2, len(wire)):
        with pytest.raises(httpx.DecodingError):
            read(streamed(wire, "deflate", chunk=chunk), 1024)


def test_content_already_read_by_httpx_is_only_size_checked() -> None:
    assert read(httpx.Response(200, content=b"x" * 10), 10) == b"x" * 10
    with pytest.raises(BodyTooLarge):
        read(httpx.Response(200, content=b"x" * 11), 10)


@pytest.mark.parametrize("consumer", ["http", "caido"])
@pytest.mark.parametrize(
    ("coding", "wire"),
    [
        pytest.param("gzip", gzip.compress(b'{"data":{}}')[:-4], id="first"),
        pytest.param(
            "gzip", gzip.compress(b'{"data":{}}') + gzip.compress(b'{"data":{}}')[:-4], id="second"
        ),
        pytest.param("deflate", zlib.compress(b'{"data":{}}') + b"extra", id="trailing-data"),
    ],
)
def test_tools_reject_incomplete_compressed_response(
    tmp_path: Path, consumer: str, coding: str, wire: bytes
) -> None:
    async def handler(request):
        return httpx.Response(
            200,
            content=chunks(wire, 13),
            headers={"content-encoding": coding, "content-type": "application/json"},
            request=request,
        )

    async def scenario():
        if consumer == "http":
            artifacts = FakeArtifactClient()
            tools, _state = await create_tools(tmp_path, handler, artifacts=artifacts)
            try:
                with pytest.raises(HTTPToolError) as caught:
                    await tools["http_request"]("https://target.example/truncated")
                assert caught.value.code == "http_request_failed"
                assert artifacts.writes == 0
            finally:
                await close_tools(tools)
        else:
            tools, _state, handle = await create_caido_tools(
                tmp_path, handler, CaidoArtifactClient(), selected={"caido_scope"}
            )
            try:
                with pytest.raises(CaidoToolError) as caught:
                    await tools["caido_scope"]()
                assert caught.value.code == "caido_request_failed"
            finally:
                await handle.close()

    asyncio.run(scenario())


def test_http_request_rejects_a_compression_bomb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        shared_config,
        "_snapshot",
        replace(shared_config.get_shared_config(), http_response_body_max_bytes=1024 * 1024),
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=chunks(BOMB, 64 * 1024),
            headers={"content-encoding": "gzip", "content-type": "text/plain"},
            request=request,
        )

    async def scenario() -> None:
        artifacts = FakeArtifactClient()
        tools, _state = await create_tools(tmp_path, handler, artifacts=artifacts)
        with pytest.raises(HTTPToolError) as failure:
            await tools["http_request"]("https://target.example/bomb")
        assert failure.value.code == "http_response_too_large"
        assert artifacts.writes == 0
        await close_tools(tools)

    asyncio.run(scenario())


def test_caido_rejects_a_compressed_response_beyond_its_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(caido_graphql, "MAX_CAIDO_RESPONSE_BYTES", 1024 * 1024)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=chunks(BOMB, 64 * 1024),
            headers={"content-encoding": "gzip", "content-type": "application/json"},
            request=request,
        )

    async def scenario() -> None:
        tools, _state, handle = await create_caido_tools(
            tmp_path, handler, CaidoArtifactClient(), selected={"caido_scope"}
        )
        with pytest.raises(CaidoToolError) as failure:
            await tools["caido_scope"]()
        assert failure.value.code == "caido_response_too_large"
        await handle.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("method", "status"), [("HEAD", 200), ("GET", 204), ("GET", 304)])
def test_bodyless_coding_describes_representation(tmp_path, method, status):
    async def handler(request):
        return httpx.Response(
            status, content=chunks(b"", 1), headers={"content-encoding": "gzip"}, request=request
        )

    async def scenario():
        tools, _ = await create_tools(tmp_path, handler)
        try:
            response = await tools["http_request"]("https://target.example/sample", method=method)
            assert response["status"] == status
            assert response["body_kind"] == "empty"
            assert response["content_length"] == 0
        finally:
            await close_tools(tools)

    asyncio.run(scenario())


@pytest.mark.parametrize("partition", ["one", "members", "individual"])
def test_http_retains_every_gzip_member(tmp_path, partition):
    first, second = gzip.compress(b"One"), gzip.compress(b"Two")

    async def handler(request):
        size = {"one": 1024, "members": len(first), "individual": 1}[partition]
        return httpx.Response(
            200,
            content=chunks(first + second, size),
            headers={"content-encoding": "gzip", "content-type": "text/plain"},
            request=request,
        )

    async def scenario():
        tools, _ = await create_tools(tmp_path, handler)
        try:
            response = await tools["http_request"]("https://target.example/sample")
            body = await tools["http_read_body"](response["request_id"], offset=0, length=10)
            assert body["data"] == "OneTwo" and body["eof"] and not body["body_truncated"]
        finally:
            await close_tools(tools)

    asyncio.run(scenario())


def test_gzip_members_share_decoded_limit_and_validate_each_trailer():
    first = gzip.compress(b"a" * 512)
    second = gzip.compress(b"b" * 512)
    for size in (1, len(first), 1024):
        assert read(streamed(first + second, "gzip", chunk=size), 1024) == b"a" * 512 + b"b" * 512
        with pytest.raises(BodyTooLarge):
            read(streamed(first + second, "gzip", chunk=size), 1023)
        for tail in (second[:-1], second[:-2] + b"xx", b"bad"):
            with pytest.raises(httpx.DecodingError):
                read(streamed(first + tail, "gzip", chunk=size), 1024)
        assert (
            read(streamed(zlib.compress(first + second), "gzip, deflate", chunk=size), 1024)
            == b"a" * 512 + b"b" * 512
        )
    assert read(streamed(gzip.compress(b"x") * 2048, "gzip"), 65536) == b"x" * 2048


def test_unknown_coding_preserves_entire_chain():
    import brotli

    for coding, data in (
        ("br, gzip", gzip.compress(brotli.compress(b"ok"))),
        ("gzip, br", brotli.compress(gzip.compress(b"ok"))),
    ):
        assert read(streamed(data, coding), len(data)) == data
        with pytest.raises(BodyTooLarge):
            read(streamed(data, coding), len(data) - 1)
