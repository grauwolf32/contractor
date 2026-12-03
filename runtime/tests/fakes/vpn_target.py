"""Disposable TLS target observer inside the owned VPN server namespace."""

import argparse
import asyncio
import json
import ssl
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fakes import engagement_socket
from fakes.native_http import NativeTarget


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--protocol", choices=("http11", "http2"), required=True)
    args = p.parse_args()
    engagement_socket.private_interface = lambda: args.target
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(args.root / "server.crt", args.root / "server.key")
    ctx.set_alpn_protocols(["h2"] if args.protocol == "http2" else ["http/1.1"])
    peers, sni = [], []
    ctx.set_servername_callback(lambda _ssl, name, _ctx: sni.append(name))
    target = NativeTarget(ssl_context=ctx)
    original = target._connected

    def connected(reader, writer):
        peers.append(writer.get_extra_info("peername")[0])
        original(reader, writer)

    target._connected = connected
    async with target:
        (args.root / "native-ready.json").write_text(json.dumps({"port": target.port}))

        async def held():
            await target.held.wait()
            (args.root / "native-held").touch()

        waiter = asyncio.create_task(held())
        try:
            while True:
                command = await asyncio.to_thread(sys.stdin.readline)
                if command.strip() == "release":
                    target.release.set()
                else:
                    target.release.set()
                    for writer in tuple(target.writers):
                        writer.transport.abort()
                    break
        finally:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
    trace = []
    for method, path, protocol, headers in target.trace:
        if isinstance(headers, dict):
            host = headers.get(b":authority", b"").decode()
        else:
            host = next(
                line.split(b":", 1)[1].strip().decode()
                for line in headers.split(b"\r\n")
                if line.lower().startswith(b"host:")
            )
        trace.append(
            {
                "method": method.decode(),
                "path": path.decode(),
                "protocol": protocol.decode(),
                "host": host,
            }
        )
    (args.root / "native-summary.json").write_text(
        json.dumps(
            {"peers": peers, "sni": sni, "connections": len(target.connections), "trace": trace}
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
