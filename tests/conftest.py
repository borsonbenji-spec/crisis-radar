"""Shared test helpers: a fake HTTP getter that serves recorded fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from crisis_radar.store import RawStore

FIXTURES = Path(__file__).parent / "fixtures"


class FakeGet:
    """Serve fixture bytes by URL substring; records every call. Unknown URLs fail loudly."""

    def __init__(self, routes: dict[str, str | bytes]):
        self.routes = routes
        self.calls: list[tuple[str, dict | None]] = []

    def __call__(self, url: str, params: dict | None = None, timeout: float = 0) -> bytes:
        self.calls.append((url, params))
        key = url + "?" + "&".join(f"{k}={v}" for k, v in (params or {}).items())
        for needle, body in self.routes.items():
            if needle in key:
                return body if isinstance(body, bytes) else (FIXTURES / body).read_bytes()
        raise AssertionError(f"no recorded response for {key}")


@pytest.fixture
def store(tmp_path: Path) -> RawStore:
    return RawStore(tmp_path / "raw")


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()
