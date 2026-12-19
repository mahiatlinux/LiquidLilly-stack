"""Loopback transport for one duplex conversation at a time."""

import asyncio
import logging
import struct
from functools import partial
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

WEB = Path(__file__).resolve().parent.parent / "web"
HEADER = struct.Struct("<6I")
FRAME_BYTES = HEADER.size + 2 * 3840 * 4


def parse_frame(payload, seq, played, generated, capacity=2):
    if len(payload) != FRAME_BYTES:
        raise ValueError("Invalid audio frame size")
    number, completed, buffered, backlog, samples, _ = HEADER.unpack_from(payload)
    if (
        number != seq
        or not played <= completed <= generated
        or buffered > capacity * 7680
        or backlog > 150
        or not 1 <= samples <= 3840
    ):
        raise ValueError("Invalid audio frame metadata")
    pair = np.frombuffer(payload, dtype="<f4", offset=HEADER.size).copy().reshape(2, 3840)
    if not np.isfinite(pair).all() or np.max(np.abs(pair)) > 8:
        raise ValueError("Invalid sample values")
    return pair, completed


async def run_call(ws, call, worker=None):
    seq = played = generated = 0
    capacity = getattr(call, "buffer_packets", 2)
    hello = {"mode": "duplex"}
    if capacity > 2:
        hello["bufferPackets"] = capacity
    await ws.send_json(hello)
    async for msg in ws:
        if msg.type == WSMsgType.TEXT and msg.data == "finish":
            await ws.send_json({"ended": True})
            break
        if msg.type != WSMsgType.BINARY:
            await ws.close(code=1003)
            break
        try:
            pair, played = parse_frame(msg.data, seq, played, generated, capacity)
        except ValueError:
            await ws.close(code=1007)
            break

        ready = generated - played < capacity
        step = partial(call.step, pair, output_ready=ready, playhead=(played, generated))
        active, out = await asyncio.get_running_loop().run_in_executor(worker, step)
        if call.cut:
            await ws.send_json({"cancel": True})
        status = {"seq": seq, "active": active, "ms": round(call.elapsed_ms, 1)}
        if out is not None:
            if not ready or out.shape != (7680,) or not np.isfinite(out).all():
                raise RuntimeError("Invalid playback packet")
            await ws.send_bytes(out.astype("<f4").tobytes())
            generated += 1
            if call.caption:
                turn, text, final = call.caption
                status["caption"] = {"turn": turn, "text": text, "final": final}
        await ws.send_json(status)
        seq += 1


def app(call, port, worker=None):
    site = web.Application()
    lock = asyncio.Lock()
    host = f"127.0.0.1:{port}"

    async def stream(request):
        if request.host != host or request.headers.get("Origin") != f"http://{host}":
            raise web.HTTPForbidden()
        if lock.locked():
            raise web.HTTPConflict()
        async with lock:
            ws = web.WebSocketResponse(
                max_msg_size=FRAME_BYTES + 1, compress=False, heartbeat=10
            )
            await ws.prepare(request)
            try:
                await run_call(ws, call, worker)
            except ConnectionError:
                pass
            except Exception:
                logging.exception("Speech engine failed")
                await ws.close(code=1011)
            finally:
                await asyncio.get_running_loop().run_in_executor(worker, call.reset)
            return ws

    async def asset(request):
        name = request.match_info.get("name", "index.html")
        return web.FileResponse(
            WEB / name,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": f"default-src 'self'; connect-src 'self' ws://{host}; frame-ancestors 'none'",
            },
        )

    site.router.add_get("/", asset)
    site.router.add_get(r"/{name:audio\.js|call\.js|wave\.js|transport\.js|call\.css}", asset)
    site.router.add_get("/stream", stream)
    return site
