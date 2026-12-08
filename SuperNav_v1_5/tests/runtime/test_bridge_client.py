from __future__ import annotations

import json

from supernav.backends.habitat.bridge_client import BridgeClient


def test_bridge_default_timeout_covers_two_phase_slam_wait(monkeypatch) -> None:
    client = BridgeClient()
    observed: dict[str, float] = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        @staticmethod
        def read() -> bytes:
            return json.dumps({"ok": True, "result": {"status": "ok"}}).encode()

    def fake_open(req, *, timeout, proxy_free):
        del req, proxy_free
        observed["timeout"] = timeout
        return Response()

    monkeypatch.setattr(client, "_open", fake_open)

    assert client.call("navigate_slam_occupancy") == {"status": "ok"}
    assert observed["timeout"] == 90
