"""Bounded pull of one pinned Linux OCI manifest into the local rootless store."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import shutil
import stat
import time
from contextlib import suppress
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Event

import httpx

from contractor_runtime.contracts.base import DIGEST_PATTERN
from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.sandbox.podman.engine import has_supervisor
from contractor_runtime.sandbox.podman.io import local_engine_environment, remaining
from contractor_runtime.sandbox.podman.settings import Image
from contractor_runtime.strict_json import strict_json_loads
from contractor_runtime.threads import to_thread_until_done

MANIFEST = "application/vnd.oci.image.manifest.v1+json"
LAYER = "application/vnd.oci.image.layer.v1.tar"
BLOCK = 256 << 10


class ImageFailure(Exception):
    def __init__(self, state: str):
        self.state = state
        super().__init__(state)


class Transient(Exception):
    def __init__(self, value: str | None):
        self.delay = 1.0
        if value:
            with suppress(TypeError, ValueError, OverflowError):
                self.delay = max(
                    0,
                    int(value)
                    if value.isascii() and value.isdigit()
                    else parsedate_to_datetime(value).timestamp() - time.time(),
                )


@dataclass
class Transfer:
    received: int = 0
    cold: bool = False

    async def download(self, client, url, digest, maximum, path=None):
        value = bytearray()
        h = hashlib.sha256()
        size = 0
        async with client.stream(
            "GET",
            url,
            headers={
                "Accept": MANIFEST if path is None else "application/octet-stream",
                "Accept-Encoding": "identity",
            },
        ) as response:
            if response.status_code in {408, 429, 500, 502, 503, 504}:
                raise Transient(response.headers.get("retry-after"))
            if response.status_code != 200:
                raise ImageFailure("registry")
            async for chunk in response.aiter_raw(BLOCK):
                size += len(chunk)
                self.received += len(chunk)
                if size > maximum:
                    raise ImageFailure("storage")
                h.update(chunk)
                if path is None:
                    value.extend(chunk)
                else:
                    await to_thread_until_done(_append, path, chunk, name="sandbox-layer-write")
        if "sha256:" + h.hexdigest() != digest or (path is not None and size != maximum):
            raise ImageFailure("incompatible")
        return value


def _append(path, data):
    with path.open("ab") as f:
        f.write(data)


def _remove_layout(root):
    with suppress(FileNotFoundError):
        shutil.rmtree(root)


def staging_directory(store: Path) -> Path:
    """Only reclaim our own interrupted transfer under the exclusive store lock."""
    directory = store / ".contractor-sandbox-v1"
    marker = directory / "owner"
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        info = directory.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700
            or not stat.S_ISREG(marker.lstat().st_mode)
            or marker.stat().st_size != len(b"contractor-oci-v1")
            or marker.read_bytes() != b"contractor-oci-v1"
        ):
            raise ImageFailure("storage") from None
    else:
        marker.write_bytes(b"contractor-oci-v1")
    partial = directory / "partial"
    _remove_layout(partial)
    return partial


def _check_layers(root, manifest, digest, maximum, arch, deadline, cancelled):
    """Count decompressed bytes without extracting a single member on the host."""
    data = strict_json_loads(manifest)
    config = strict_json_loads(
        (root / "blobs" / "sha256" / data["config"]["digest"][7:]).read_bytes()
    )
    if (
        config.get("os") != "linux"
        or config.get("architecture") != arch
        or not has_supervisor(config.get("config", {}))
    ):
        raise ImageFailure("incompatible")
    for layer in data["layers"]:
        kind = layer["mediaType"]
        if kind not in {LAYER, LAYER + "+gzip"}:
            raise ImageFailure("incompatible")
        reader = gzip.open if kind.endswith("+gzip") else open
        with reader(root / "blobs" / "sha256" / layer["digest"][7:], "rb") as f:
            while chunk := f.read(BLOCK):
                if cancelled.is_set():
                    return
                if time.monotonic() >= deadline:
                    raise ImageFailure("timeout")
                maximum -= len(chunk)
                if maximum < 0:
                    raise ImageFailure("storage")
    (root / "blobs" / "sha256" / digest[7:]).write_bytes(manifest)
    (root / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    (root / "index.json").write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "manifests": [{"digest": digest, "mediaType": MANIFEST, "size": len(manifest)}],
            }
        )
    )


async def _stage(client, image: Image, root: Path, transfer: Transfer, deadline):
    repo, digest = image.image.split("@")
    host, path = repo.split("/", 1)
    url = f"https://{host}/v2/{path}"
    manifest = await transfer.download(
        client, url + "/manifests/" + digest, digest, min(1 << 20, image.compressed_bytes)
    )
    doc = await to_thread_until_done(strict_json_loads, manifest, name="sandbox-manifest")
    if (
        doc.get("schemaVersion") != 2
        or doc.get("mediaType") != MANIFEST
        or doc["config"]["mediaType"] != "application/vnd.oci.image.config.v1+json"
        or doc["config"]["size"] > 1 << 20
        or not isinstance(doc.get("layers"), list)
        or not 1 <= len(doc["layers"]) <= 128
    ):
        raise ImageFailure("incompatible")
    blobs = root / "blobs" / "sha256"
    await to_thread_until_done(lambda: blobs.mkdir(parents=True), name="sandbox-layout")
    budget = image.compressed_bytes - len(manifest)
    seen = set()
    for item in [doc["config"], *doc["layers"]]:
        key, size = item["digest"], item["size"]
        if (
            type(size) is not int
            or size <= 0
            or not DIGEST_PATTERN.fullmatch(key)
            or "urls" in item
            or "data" in item
        ):
            raise ImageFailure("incompatible")
        if key in seen:
            continue
        seen.add(key)
        budget -= size
        if budget < 0:
            raise ImageFailure("storage")
        await transfer.download(client, url + "/blobs/" + key, key, size, blobs / key[7:])
    cancelled = Event()
    check = asyncio.create_task(
        to_thread_until_done(
            _check_layers,
            root,
            manifest,
            digest,
            image.expanded_bytes,
            image.pin.split("@")[0],
            deadline,
            cancelled,
            name="sandbox-layer-bounds",
        )
    )
    try:
        await asyncio.shield(check)
    except asyncio.CancelledError:
        cancelled.set()
        await join_owned_task(check)
        if not check.cancelled():
            check.exception()
        raise


async def _install(root, image, deadline):
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            "/usr/bin/skopeo",
            "copy",
            "--preserve-digests",
            "oci:" + str(root),
            "containers-storage:" + image.image,
            env=dict(local_engine_environment()),
            cwd="/",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    )
    cancelled = await join_owned_task(spawn)
    proc = spawn.result()
    try:
        if cancelled:
            raise asyncio.CancelledError
        if await asyncio.wait_for(proc.wait(), remaining(deadline)):
            raise ImageFailure("storage")
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await join_owned_task(asyncio.create_task(proc.wait()))


async def fetch(image, root, deadline, transfer, present, *, transport=None):
    """The owner holds the store lock. Never retry an ambiguous import blindly."""
    async with httpx.AsyncClient(trust_env=False, transport=transport, timeout=30) as client:
        for attempt in range(2):
            try:
                await _stage(client, image, root, transfer, deadline)
                await _install(root, image, deadline)
                return
            except (httpx.TransportError, Transient) as exc:
                delay = exc.delay if isinstance(exc, Transient) else 1
                if attempt:
                    raise ImageFailure(
                        "timeout" if isinstance(exc, httpx.TimeoutException) else "registry"
                    ) from None
                if delay >= remaining(deadline):
                    raise ImageFailure("timeout") from None
                await asyncio.sleep(delay)
                if await present(image, deadline):
                    return
            finally:
                await to_thread_until_done(_remove_layout, root, name="sandbox-layout-remove")
