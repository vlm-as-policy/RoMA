"""Lightweight HTTP client for RoMA simulator servers (/health, /reset, /step, /close)."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


class SimulatorHTTPError(RuntimeError):
    """Raised when a simulator or model HTTP endpoint returns a non-2xx response."""

    def __init__(self, url: str, status: int, body: str) -> None:
        self.url = url
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status} from {url}: {body[:1000]}")


def _decode_response(response: Any) -> Any:
    raw = response.read().decode("utf-8")
    return json.loads(raw) if raw.strip() else {}


def get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0) -> Any:
    """Issue a JSON HTTP GET request."""
    request = Request(url, headers=headers or {}, method="GET")
    try:
        with _NO_PROXY_OPENER.open(request, timeout=timeout) as response:
            return _decode_response(response)
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SimulatorHTTPError(url, exc.code, body) from exc


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> Any:
    """Issue a JSON HTTP POST request and parse the JSON response."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=req_headers, method="POST")
    try:
        with _NO_PROXY_OPENER.open(request, timeout=timeout) as response:
            return _decode_response(response)
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SimulatorHTTPError(url, exc.code, body) from exc


class SimulatorClient:
    """Client for the RoMA HTTP simulator contract."""

    def __init__(self, base_url: str, *, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def health(self) -> dict[str, Any]:
        return get_json(f"{self.base_url}/health", timeout=min(self.timeout, 30.0))

    def reset(
        self,
        *,
        spec: str,
        seed: int,
        max_turns: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        payload: dict[str, Any] = dict(extra or {})
        payload.update({"spec": spec, "seed": int(seed), "max_turns": int(max_turns)})
        return post_json(
            f"{self.base_url}/reset",
            payload,
            timeout=self.timeout,
        )

    def keepalive(self, *, episode_id: str) -> dict[str, Any]:
        return post_json(
            f"{self.base_url}/keepalive",
            {"episode_id": episode_id},
            timeout=min(self.timeout, 15.0),
        )

    def step(self, *, episode_id: str, reply: str) -> dict[str, Any]:
        return post_json(
            f"{self.base_url}/step",
            {"episode_id": episode_id, "reply": reply},
            timeout=self.timeout,
        )

    def close(self, *, episode_id: str) -> dict[str, Any]:
        return post_json(
            f"{self.base_url}/close",
            {"episode_id": episode_id},
            timeout=min(self.timeout, 60.0),
        )
