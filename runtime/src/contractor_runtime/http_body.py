"""Bounded reads of streamed httpx response bodies, and the httpx transport failure family.

httpx decodes a whole received chunk at once, so a single 64 KiB gzip chunk can
inflate to tens of MiB before a caller sees it and checks its limit. This reader
limits the bytes received and decodes incrementally, never producing more than
one byte beyond the limit before it stops.
"""

from __future__ import annotations

import zlib

import httpx

# The content codings this reader decodes. They match httpx's decoders for the
# supported bounded algorithms; optional HTTPX codecs do not widen this contract.
DECODED_CONTENT_CODINGS = frozenset({"identity", "gzip", "deflate"})
BOUNDED_ACCEPT_ENCODING = ", ".join(sorted(DECODED_CONTENT_CODINGS - {"identity"}))

# The transport failure family of one httpx exchange, sending or reading:
# httpx's own errors, and OSError, which httpcore's network backends let
# escape unmapped (for example ssl.SSLError for a corrupt TLS record). The
# HTTP toolset, the Caido and Interactsh adapters and the proxy handle classify
# exactly this family as a transport failure; any other exception is an
# implementation failure. The OTLP exporter retries this family too, except
# the terminal members adapters.otlp_http.OTLP_TERMINAL_TRANSPORT_ERRORS names,
# under its own budget, backoff and Retry-After rules (OBS-R74). The Gateway
# client keeps its own, broader rule: any exception of a send other than a
# timeout is a retryable gateway_unavailable.
HTTP_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (httpx.HTTPError, OSError)


class BodyTooLarge(Exception):
    """The body exceeded its limit as received or after decoding."""


class _ZlibStage:
    """One bounded gzip/deflate layer, including unwrapped deflate."""

    def __init__(self, coding: str) -> None:
        self._gzip = coding == "gzip"
        self._detect_deflate = coding == "deflate"
        self._prefix = b""
        self._decompressor = zlib.decompressobj(
            zlib.MAX_WBITS | 16 if coding == "gzip" else zlib.MAX_WBITS
        )
        self._produced = 0

    def decode(self, data: bytes, limit: int) -> bytes:
        if self._detect_deflate:
            # A zlib header needs two bytes. Keep at most one byte between
            # calls, including when an outer decoder has not produced output.
            data = self._prefix + data
            if len(data) < 2:
                self._prefix = data
                return b""
            cmf, flg = data[:2]
            wrapped = cmf & 15 == 8 and cmf >> 4 <= 7 and (cmf * 256 + flg) % 31 == 0
            if not wrapped:
                self._decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
            self._prefix = b""
            self._detect_deflate = False
        if not self._gzip:
            # One deflate stream must account for the whole representation.
            # The first trailing byte can arrive with EOF or on a later read.
            if data and self._decompressor.eof:
                raise httpx.DecodingError("unexpected data after deflate stream")
            output = self._inflate(data, limit)
            if self._decompressor.unused_data:
                raise httpx.DecodingError("unexpected data after deflate stream")
            return output

        # zlib copies the input after the current member into unused_data.
        # Limit the size of that tail even for many tiny members in one read.
        window = 8192
        output = bytearray()
        for start in range(0, len(data), window):
            block = data[start : start + window]
            while block:
                if self._decompressor.eof:
                    block = block.lstrip(b"\0")  # gzip zero padding between members
                    if not block:
                        break
                    self._decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
                decoded = self._inflate(block, limit)
                block = self._decompressor.unused_data
                if len(data) <= window and not output and not block:
                    return decoded
                output.extend(decoded)
        return bytes(output)

    def _inflate(self, data: bytes, limit: int) -> bytes:
        try:
            # One byte beyond the limit is enough to know the body is too large.
            output = self._decompressor.decompress(data, limit - self._produced + 1)
        except zlib.error:
            raise httpx.DecodingError("response content could not be decoded") from None
        return self._count(output, limit)

    def flush(self, limit: int) -> bytes:
        if not self._decompressor.eof:
            raise httpx.DecodingError("response content could not be decoded")
        try:
            output = self._decompressor.flush()
        except zlib.error:
            raise httpx.DecodingError("response content could not be decoded") from None
        return self._count(output, limit)

    def _count(self, output: bytes, limit: int) -> bytes:
        self._produced += len(output)
        if self._produced > limit:
            raise BodyTooLarge
        return output


def _stages(headers: httpx.Headers) -> list[_ZlibStage]:
    codings = [
        value.strip().lower() for value in headers.get_list("content-encoding", split_commas=True)
    ]
    if not DECODED_CONTENT_CODINGS.issuperset(codings):
        return []  # Preserve the entire representation for an unknown chain.
    # Codings are listed in the order they were applied; decode in reverse.
    return [_ZlibStage(coding) for coding in reversed(codings) if coding in {"gzip", "deflate"}]


async def read_limited_body(response: httpx.Response, limit: int) -> bytes:
    """Return the decoded body of a streamed response, at most ``limit`` bytes.

    ``limit`` applies to the bytes received and, separately, to the decoded
    body. Raises BodyTooLarge when either is exceeded and httpx.DecodingError
    for malformed compressed content; transport errors propagate from httpx.
    """

    if response.is_stream_consumed:
        # httpx reads and decodes content handed to Response() up front, as
        # mock transports do; only its size remains to be checked.
        content = response.content
        if len(content) > limit:
            raise BodyTooLarge
        return content
    # HEAD can carry the Content-Encoding of the corresponding GET. Synthetic
    # responses used directly by callers can lack an associated request.
    try:
        head = response.request.method == "HEAD"
    except RuntimeError:
        head = False
    bodyless = head or response.is_informational or response.status_code in {204, 304}
    stages = [] if bodyless else _stages(response.headers)
    body = bytearray()
    received = 0

    def append(data: bytes) -> None:
        if len(body) + len(data) > limit:
            raise BodyTooLarge
        body.extend(data)

    async for chunk in response.aiter_raw():
        if bodyless and chunk:
            raise httpx.DecodingError("unexpected response content")
        received += len(chunk)
        if received > limit:
            raise BodyTooLarge
        for stage in stages:
            chunk = stage.decode(chunk, limit)
        append(chunk)
    remainder = b""
    for stage in stages:
        remainder = stage.decode(remainder, limit) + stage.flush(limit)
    append(remainder)
    return bytes(body)
