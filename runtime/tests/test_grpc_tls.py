"""Real TLS admission and cleanup of the production native-gRPC boundary."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import tempfile
from pathlib import Path

import grpc
import pytest
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import a2a_pb2_grpc
from google.protobuf.wrappers_pb2 import BytesValue
from test_grpc_interop import AllocationHandler, ProbeWorker, principal, runtime_context
from test_grpc_interop import go_client as go_client
from test_grpc_interop import pki as pki

from contractor_runtime._grpc_tls import BUFFER_BYTES, CONNECTION_LIMIT, TLSForwarder, _close_writer
from contractor_runtime.a2a_server import ContractorAgentExecutor, build_agent_card


@pytest.mark.parametrize("negative", [None, "wrong_role", "wrong_principal"])
def test_incoming_native_a2a_authenticates_actual_connection(pki, go_client, negative):
    async def scenario():
        with tempfile.TemporaryDirectory(prefix="ct-grpc-", dir="/tmp") as local:
            path = Path(local) / "a2a.sock"
            worker = ProbeWorker()
            card = build_agent_card(
                allocation_id=worker.allocation_id,
                endpoint="localhost:1",
                logical_agent_name="probe",
                description="test",
                version="1",
            )
            card.supported_interfaces[0].protocol_binding = "GRPC"
            handler = AllocationHandler(
                DefaultRequestHandler(
                    agent_executor=ContractorAgentExecutor(worker),
                    task_store=InMemoryTaskStore(owner_resolver=lambda _: worker.allocation_id),
                    agent_card=card,
                )
            )
            server = grpc.aio.server()
            a2a_pb2_grpc.add_A2AServiceServicer_to_server(handler, server)
            server.add_insecure_port(f"unix:{path}")
            await server.start()
            os.chmod(path, 0o600)
            forwarder = TLSForwarder()
            process = None
            try:
                port = await forwarder.listen(
                    "127.0.0.1", 0, runtime_context(pki, incoming=True), {"h2": path}
                )
                config = {
                    "Address": f"localhost:{port}",
                    "CA": str(pki.ca),
                    "Certificate": str(pki.control_plane_certificate),
                    "Key": str(pki.control_plane_key),
                    "Principal": principal(pki),
                    "Mode": "reject" if negative else "accept",
                }
                if negative == "wrong_role":
                    config.update(Certificate=str(pki.agent_certificate), Key=str(pki.agent_key))
                if negative == "wrong_principal":
                    config["Principal"] = "0" * 64
                process = await asyncio.create_subprocess_exec(
                    str(go_client),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                async with asyncio.timeout(20):
                    out, error = await process.communicate(json.dumps(config).encode())
                assert process.returncode == 0, error.decode()
                if negative:
                    assert json.loads(out) == {"rejected": True}
                    assert worker.invocations == 0
                else:
                    assert json.loads(out)["completed"]
                    assert worker.invocations == 2 and worker.cancelled
            finally:
                if process is not None and process.returncode is None:
                    process.kill()
                    await process.wait()
                await forwarder.close()
                await server.stop(0)
                await server.wait_for_termination()
            assert not forwarder._connections
            assert worker.active is None

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["success", "wrong_role", "lose_reply"])
def test_outgoing_native_grpc_authenticates_actual_connection(pki, go_client, mode):
    async def scenario():
        config = {
            "CA": str(pki.ca),
            "Certificate": str(pki.control_plane_certificate),
            "Key": str(pki.control_plane_key),
            "Principal": principal(pki),
            "Mode": "serve",
        }
        if mode == "wrong_role":
            config.update(Certificate=str(pki.agent_certificate), Key=str(pki.agent_key))
        process = await asyncio.create_subprocess_exec(
            str(go_client),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        forwarder = TLSForwarder()
        try:
            process.stdin.write(json.dumps(config).encode() + b"\n")
            await process.stdin.drain()
            async with asyncio.timeout(10):
                port = json.loads(await process.stdout.readline())["port"]
            with tempfile.TemporaryDirectory(prefix="ct-grpc-", dir="/tmp") as local:
                path = Path(local) / "control.sock"
                await forwarder.connect(path, f"https://localhost:{port}", runtime_context(pki))
                async with grpc.aio.insecure_channel(
                    f"unix:{path}", options=(("grpc.enable_retries", 0),)
                ) as channel:
                    rpc = channel.unary_unary(
                        "/probe.Control/Register",
                        request_serializer=BytesValue.SerializeToString,
                        response_deserializer=BytesValue.FromString,
                    )
                    value = b"lose-reply" if mode == "lose_reply" else b"protected-probe"
                    if mode == "success":
                        assert (await rpc(BytesValue(value=value), timeout=3)).value == b"accepted"
                    else:
                        with pytest.raises(grpc.aio.AioRpcError) as failure:
                            await rpc(BytesValue(value=value), timeout=3)
                        assert failure.value.code() == grpc.StatusCode.UNAVAILABLE
                await forwarder.close()
            process.stdin.close()
            async with asyncio.timeout(10):
                out, error = await process.communicate()
            assert process.returncode == 0, error.decode()
            assert json.loads(out)["calls"] == (0 if mode == "wrong_role" else 1)
        finally:
            await forwarder.close()
            if process.returncode is None:
                process.kill()
                await process.wait()
        assert not forwarder._connections

    asyncio.run(scenario())


def test_admission_precedes_tls_and_shutdown_joins_stalled_handshakes(pki):
    async def scenario():
        with tempfile.TemporaryDirectory(prefix="ct-grpc-", dir="/tmp") as local:
            forwarder = TLSForwarder()
            port = await forwarder.listen(
                "127.0.0.1", 0, runtime_context(pki, incoming=True), {"h2": Path(local) / "absent"}
            )
            clients = []
            try:
                for _ in range(CONNECTION_LIMIT):
                    clients.append(await asyncio.open_connection("127.0.0.1", port))
                async with asyncio.timeout(3):
                    while len(forwarder._connections) != CONNECTION_LIMIT:
                        await asyncio.sleep(0)
                extra = await asyncio.open_connection("127.0.0.1", port)
                clients.append(extra)
                assert await asyncio.wait_for(extra[0].read(1), 3) == b""
                assert len(forwarder._connections) == CONNECTION_LIMIT
                await asyncio.wait_for(forwarder.close(), 3)
                assert not forwarder._connections
                for reader, _ in clients:
                    assert await asyncio.wait_for(reader.read(1), 3) == b""
            finally:
                for _, writer in clients:
                    writer.close()
                await asyncio.gather(*(writer.wait_closed() for _, writer in clients))
                await forwarder.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("outgoing", [False, True])
def test_close_settles_peers_cancelled_before_forwarding_starts(pki, monkeypatch, outgoing):
    """Cancellation before a coroutine's first step cannot run its finally."""

    async def scenario():
        forwarder = TLSForwarder()
        accepted = asyncio.Event()
        tasks, peers, writers = [], [], []
        own = forwarder._own

        def cancel_before_first_step(coroutine):
            own(coroutine)
            task = next(iter(forwarder._connections))
            tasks.append(task)
            task.cancel()
            accepted.set()
            return task

        monkeypatch.setattr(forwarder, "_own", cancel_before_first_step)
        incoming, outgoing_call = forwarder._incoming, forwarder._outgoing

        def retain_peer(peer, *args):
            peers.append(peer)
            return incoming(peer, *args)

        def retain_writer(reader, writer, *args):
            writers.append(writer)
            return outgoing_call(reader, writer, *args)

        monkeypatch.setattr(forwarder, "_incoming", retain_peer)
        monkeypatch.setattr(forwarder, "_outgoing", retain_writer)
        with tempfile.TemporaryDirectory(prefix="ct-grpc-", dir="/tmp") as local:
            path = Path(local) / "unstarted.sock"
            if outgoing:
                await forwarder.connect(path, "https://localhost:1", runtime_context(pki))
                reader, client = await asyncio.open_unix_connection(str(path))
            else:
                port = await forwarder.listen(
                    "127.0.0.1", 0, runtime_context(pki, incoming=True), {"h2": path}
                )
                reader, client = await asyncio.open_connection("127.0.0.1", port)
            closers = []
            try:
                await accepted.wait()
                await asyncio.gather(*tasks, return_exceptions=True)
                # Event-loop turns bound callback settlement without asserting
                # wall-clock latency or relying on garbage collection.
                closers = [asyncio.create_task(forwarder.close()) for _ in range(2)]
                for _ in range(32):
                    await asyncio.sleep(0)
                assert all(task.done() for task in closers)
                await asyncio.gather(*closers)
                assert not forwarder._connections
                assert all(peer.fileno() == -1 for peer in peers)
                assert await reader.read(1) == b""
            finally:
                # Also settle resources on the deliberately unfixed red run.
                for peer in peers:
                    peer.close()
                for writer in writers:
                    writer.transport.abort()
                client.close()
                await client.wait_closed()
                await forwarder.close()
                await asyncio.gather(*closers, return_exceptions=True)

    asyncio.run(scenario())


def test_graceful_close_timeout_aborts_actual_backpressured_transport(monkeypatch):
    async def scenario():
        accepted = asyncio.get_running_loop().create_future()

        def accept(_, writer):
            accepted.set_result(writer)

        server = await asyncio.start_unix_server(accept, path=str(Path(local) / "blocked.sock"))
        _, client = await asyncio.open_unix_connection(str(Path(local) / "blocked.sock"))
        writer = await accepted
        closing = None
        try:
            client.transport.pause_reading()
            writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
            writer.write(b"x" * BUFFER_BYTES)
            assert writer.transport.get_write_buffer_size() > 0
            # Expire at the first suspension, independent of wall-clock speed.
            monkeypatch.setattr("contractor_runtime._grpc_tls.CLOSE_SECONDS", 0)
            server.close()
            await _close_writer(writer)
            closing = asyncio.create_task(server.wait_closed())
            for _ in range(32):
                await asyncio.sleep(0)
            assert closing.done()
            await closing
        finally:
            writer.transport.abort()
            client.transport.resume_reading()
            client.close()
            await client.wait_closed()
            server.close()
            await server.wait_closed()
            if closing is not None:
                await closing

    with tempfile.TemporaryDirectory(prefix="ct-grpc-", dir="/tmp") as local:
        asyncio.run(scenario())
