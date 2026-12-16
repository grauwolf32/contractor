"""Platform-independent tests of the host-side environment policy and OCI bounds."""

import asyncio
import gzip
import hashlib
import json
import time

import httpx
import pytest

from contractor_runtime.sandbox.contracts import SandboxContractError
from contractor_runtime.sandbox.podman import image_fetch
from contractor_runtime.sandbox.podman.image_fetch import (
    LAYER,
    MANIFEST,
    ImageFailure,
    Transfer,
    fetch,
    staging_directory,
)
from contractor_runtime.sandbox.podman.settings import Image, PodmanSettings, parse_policy


def digest(blob):
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def policy():
    return dict(
        quota_bytes=1 << 30,
        reserve_bytes=1 << 20,
        images=[
            dict(
                image="registry.example:5000/test/math@" + digest(bytes([n])),
                compressed_bytes=256 << 20,
                expanded_bytes=512 << 20,
                preload=n == 0,
            )
            for n in range(8)
        ],
    )


def test_podman_image_policy_limits_and_local_authority():
    obj = policy()
    raw = json.dumps(obj)
    images = parse_policy(raw).images
    settings = PodmanSettings(enabled=True, owner="test", image=images[0].image, image_policy=raw)
    assert settings.image_for(None) == settings.image
    assert settings.image_for(images[-1].pin) == images[-1].image
    with pytest.raises(SandboxContractError):
        settings.image_for("arm64@" + digest(b"absent"))
    assert "registry.example" not in repr(settings)
    for invalid in [
        dict(obj, images=[]),
        dict(obj, images=obj["images"] + obj["images"][:1]),
        dict(obj, images=[obj["images"][0]] * 2),
        dict(obj, reserve_bytes=1 << 29),
        dict(obj, quota_bytes=True),
        dict(obj, auth="bad"),
    ]:
        with pytest.raises(ValueError):
            parse_policy(json.dumps(invalid))


@pytest.mark.parametrize(
    "bad",
    [
        dict(image="registry.example/math:latest"),
        dict(image="user@registry.example/math@" + digest(b"x")),
        dict(image="registry.example/math:tag@" + digest(b"x")),
        dict(image="math@" + digest(b"x")),
        dict(image="company/math@" + digest(b"x")),
        dict(image="registry.example:99999/math@" + digest(b"x")),
        dict(preload=1),
        dict(compressed_bytes=-1),
        dict(expanded_bytes=65 << 30),
    ],
)
def test_bad_policy_is_rejected_without_registry_details(bad):
    obj = policy()
    obj["images"][0].update(bad)
    with pytest.raises(ValueError, match=r"^invalid Podman image policy$"):
        parse_policy(json.dumps(obj))


def test_staging_cleanup_is_scoped(tmp_path):
    staging = staging_directory(tmp_path)
    staging.mkdir()
    (staging / "lost").touch()
    (tmp_path / "other").touch()
    assert staging_directory(tmp_path) == staging
    assert not staging.exists() and (tmp_path / "other").exists()
    (staging.parent / "owner").write_bytes(b"other")
    staging.mkdir()
    with pytest.raises(ImageFailure, match="storage"):
        staging_directory(tmp_path)
    assert staging.exists()


@pytest.mark.parametrize(
    "case",
    [
        "expanded",
        "compressed",
        "digest",
        "supervisor",
        "retry",
        "unavailable",
        "redirect",
        "ambiguous",
    ],
)
def test_fetch_checks_every_blob_before_local_import(tmp_path, case, monkeypatch):
    async def scenario():
        blobs = {}

        def add(kind, data):
            key = digest(data)
            blobs[key] = data
            return dict(mediaType=kind, size=len(data), digest=key)

        arch = Image(policy()["images"][0]["image"], 1, 1, False).pin.split("@")[0]
        labels = (
            {}
            if case == "supervisor"
            else {"io.contractor.sandbox.supervisor": "cgroup-guardian-v1"}
        )
        config = add(
            "application/vnd.oci.image.config.v1+json",
            json.dumps(dict(os="linux", architecture=arch, config=dict(Labels=labels))).encode(),
        )
        layer = add(LAYER + "+gzip", gzip.compress(b"a" * 4096))
        manifest = add(
            MANIFEST,
            json.dumps(
                dict(schemaVersion=2, mediaType=MANIFEST, config=config, layers=[layer])
            ).encode(),
        )
        key = manifest["digest"]
        image = Image(
            "registry.example/test@" + key,
            len(blobs[key]) if case == "compressed" else 65536,
            100 if case == "expanded" else 8192,
            False,
        )
        if case == "digest":
            blobs[layer["digest"]] = b"b" * layer["size"]
        reads = []

        async def handler(request):
            assert request.url.host == "registry.example"
            assert "authorization" not in request.headers
            reads.append(request.url.path)
            if case == "redirect":
                return httpx.Response(307, headers={"Location": "https://elsewhere.test/blob"})
            if case == "unavailable" or (case in {"retry", "ambiguous"} and len(reads) == 1):
                return httpx.Response(503, headers={"Retry-After": "0"})
            return httpx.Response(200, stream=httpx.ByteStream(blobs[reads[-1].split("/")[-1]]))

        installed = []

        async def install(root, img, deadline):
            assert (root / "blobs" / "sha256" / key[7:]).read_bytes() == blobs[key]
            installed.append(img)

        async def present(img, deadline):
            return case == "ambiguous"

        monkeypatch.setattr(image_fetch, "_install", install)
        staging = staging_directory(tmp_path)
        transfer = Transfer()
        operation = fetch(
            image,
            staging,
            time.monotonic() + 60,
            transfer,
            present,
            transport=httpx.MockTransport(handler),
        )
        if case in {"retry", "ambiguous"}:
            await operation
            assert installed == ([image] if case == "retry" else [])
            assert len(reads) == (4 if case == "retry" else 1)
        else:
            state = {
                "compressed": "storage",
                "expanded": "storage",
                "unavailable": "registry",
                "redirect": "registry",
            }.get(case, "incompatible")
            with pytest.raises(ImageFailure, match=state):
                await operation
            assert not installed
            if case == "unavailable":
                assert len(reads) == 2
        assert not staging.exists()

    asyncio.run(scenario())
