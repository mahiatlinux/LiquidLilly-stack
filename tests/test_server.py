import asyncio

import numpy as np
import pytest
from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

from liquidlilly.server import HEADER, app, parse_frame


def packet(seq=0, played=0, value=0.0):
    return (
        HEADER.pack(seq, played, 0, 0, 3840, 0)
        + np.full((2, 3840), value, dtype="<f4").tobytes()
    )


@pytest.mark.parametrize(
    "payload", [b"", packet(1), packet(played=1), packet(value=np.nan), packet(value=9)]
)
def test_bad_frame(payload):
    with pytest.raises(ValueError):
        parse_frame(payload, 0, 0, 0)


def test_playback_limit_matches_negotiated_buffer():
    frame = bytearray(packet())
    HEADER.pack_into(frame, 0, 0, 0, 16 * 7680, 0, 3840, 0)
    with pytest.raises(ValueError):
        parse_frame(frame, 0, 0, 16)
    parse_frame(frame, 0, 0, 16, capacity=16)
    HEADER.pack_into(frame, 0, 0, 0, 16 * 7680 + 1, 0, 3840, 0)
    with pytest.raises(ValueError):
        parse_frame(frame, 0, 0, 16, capacity=16)


class Echo:
    buffer_packets = 2
    caption = (1, "Hello!", False)
    cut = False
    elapsed_ms = 1
    resets = 0

    def step(self, pair, *, output_ready, playhead):
        assert pair.shape == (2, 3840)
        assert output_ready == (playhead[1] - playhead[0] < self.buffer_packets)
        return True, pair.flatten() if output_ready else None

    def reset(self):
        self.resets += 1


@pytest.mark.parametrize("capacity", [2, 16])
def test_loopback_session(capacity):
    async def test():
        call = Echo()
        call.buffer_packets = capacity
        async with TestClient(TestServer(app(call, 8765))) as client:
            headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}
            with pytest.raises(WSServerHandshakeError) as err:
                await client.ws_connect(
                    "/stream", headers=dict(headers, Origin="https://example.org")
                )
            assert err.value.status == 403
            async with client.ws_connect("/stream", headers=headers) as ws:
                hello = {"mode": "duplex"}
                if capacity > 2:
                    hello["bufferPackets"] = capacity
                assert await ws.receive_json() == hello
                with pytest.raises(WSServerHandshakeError) as err:
                    await client.ws_connect("/stream", headers=headers)
                assert err.value.status == 409
                for i, played in enumerate([0] * (capacity + 1) + [1]):
                    await ws.send_bytes(packet(i, played))
                    if i != capacity:
                        assert len(await ws.receive_bytes()) == 30720
                    status = await ws.receive_json()
                    assert status["seq"] == i
                    if i == capacity:
                        assert "caption" not in status
                    else:
                        assert status["caption"] == {
                            "turn": 1,
                            "text": "Hello!",
                            "final": False,
                        }
                await ws.send_str("finish")
                assert await ws.receive_json() == {"ended": True}
        assert call.resets == 1

    asyncio.run(test())
