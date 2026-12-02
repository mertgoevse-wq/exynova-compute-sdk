#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Watch official endpoints for an S5E8855 / Exynos 1580 NPU toolchain.

BLK-05 exists because Samsung has not published an NCP v26 compiler for the
Exynos 1580. This watcher is the honest early-warning system: every 15 minutes
it re-reads a small list of public, official HTTPS endpoints, stores
ETag/Last-Modified, hashes the body with SHA-256, and reports a *hit* only when a
keyword actually appears in the response body. It never downloads a compiler and
never turns a 404/timeout into a hit.

Tests drive the fetcher with fakes; no network is touched.

    python tools/samsung_sdk_watcher.py --once --json
    python tools/samsung_sdk_watcher.py --interval 900
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_INTERVAL_SECONDS = 900
DEFAULT_STATE_PATH = "local_artifacts/sdk_watch/state.json"
USER_AGENT = "ExyNova-SDK-Watcher/1.0 (+https://github.com/mertgoevse-wq/exynova-npu)"

DEFAULT_ENDPOINTS: list[dict[str, str]] = [
    {
        "id": "onnxruntime-pypi",
        "url": "https://pypi.org/simple/onnxruntime/",
        "what": "ONNX Runtime releases on the official PyPI index",
    },
    {
        "id": "onnx-tags",
        "url": "https://api.github.com/repos/onnx/onnx/tags?per_page=5",
        "what": "ONNX spec/opset tags (the bridge tracks opset 17)",
    },
    {
        "id": "samsung-one-releases",
        "url": "https://api.github.com/repos/Samsung/ONE/releases?per_page=5",
        "what": "Samsung ONE compiler releases (ENN/NCP tooling family)",
    },
    {
        # Narrow on purpose: the broad "S5E8855" search always matches kernel/driver
        # repos (including this project's own), which would make every poll a fake hit.
        # A hit here means a third-party NCP-v26 / nncontainer-gen repository appeared.
        "id": "github-ncp26-search",
        "url": (
            "https://api.github.com/search/repositories?q=%22nncontainer-gen%22"
            "+OR+%22ncp+v26%22+-user%3Amertgoevse-wq&sort=updated&per_page=10"
        ),
        "what": "Third-party NCP v26 / nncontainer-gen toolchains (own repo excluded)",
    },
]

#: A body only counts as a hit when one of these appears literally (case-insensitive).
KEYWORDS: list[str] = [
    "s5e8855",
    "exynos 1580",
    "exynos1580",
    "nncontainer",
    "litecore",
    "ncp v26",
]

FetchResult = dict[str, Any]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def http_fetch(url: str, headers: dict[str, str] | None = None, timeout: float = 20.0) -> FetchResult:
    """Default fetcher. Returns {status, body, headers}; never raises for HTTP errors."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return {
                "status": int(response.status),
                "body": body,
                "headers": {k.lower(): v for k, v in response.headers.items()},
            }
    except urllib.error.HTTPError as exc:
        body = exc.read() if hasattr(exc, "read") else b""
        return {
            "status": int(exc.code),
            "body": body or b"",
            "headers": {k.lower(): v for k, v in (exc.headers or {}).items()},
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"status": 0, "body": b"", "headers": {}, "error": str(exc)}


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "endpoints": {}, "hits": []}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": 1, "endpoints": {}, "hits": []}
    if not isinstance(state.get("endpoints"), dict):
        state["endpoints"] = {}
    state.setdefault("hits", [])
    state.setdefault("version", 1)
    return state


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def scan_body(body: bytes) -> list[str]:
    text = body.decode("utf-8", errors="replace").lower()
    return [keyword for keyword in KEYWORDS if keyword in text]


def run_once(
    endpoints: Sequence[dict[str, str]] | None = None,
    state_path: str | Path = DEFAULT_STATE_PATH,
    fetcher: Callable[..., FetchResult] = http_fetch,
    now: str | None = None,
) -> dict[str, Any]:
    """One polling pass. Returns a deterministic summary of what changed."""
    endpoints = list(endpoints or DEFAULT_ENDPOINTS)
    path = Path(state_path)
    state = _load_state(path)
    timestamp = now or _now()
    summary: dict[str, Any] = {
        "checked_at": timestamp,
        "endpoints": [],
        "new_hits": [],
    }
    for endpoint in endpoints:
        endpoint_id = endpoint["id"]
        url = endpoint["url"]
        previous = state["endpoints"].get(endpoint_id, {})
        request_headers: dict[str, str] = {}
        if previous.get("etag"):
            request_headers["If-None-Match"] = previous["etag"]
        if previous.get("last_modified"):
            request_headers["If-Modified-Since"] = previous["last_modified"]
        try:
            result = fetcher(url, headers=request_headers) if request_headers else fetcher(url)
        except TypeError:  # fetchers that only accept the URL
            result = fetcher(url)
        status = int(result.get("status", 0))
        entry = {
            "id": endpoint_id,
            "url": url,
            "status": status,
            "checked_at": timestamp,
            "etag": previous.get("etag", ""),
            "last_modified": previous.get("last_modified", ""),
            "sha256": previous.get("sha256", ""),
            "bytes": previous.get("bytes", 0),
            "changed": False,
            "hit": False,
            "hit_terms": [],
        }
        body = result.get("body") or b""
        if status == 304:
            entry["note"] = "not modified"
        elif status == 200:
            digest = hashlib.sha256(body).hexdigest()
            entry["sha256"] = digest
            entry["bytes"] = len(body)
            entry["changed"] = digest != previous.get("sha256")
            headers = result.get("headers") or {}
            entry["etag"] = headers.get("etag", entry["etag"])
            entry["last_modified"] = headers.get("last-modified", entry["last_modified"])
            terms = scan_body(body)
            entry["hit"] = bool(terms)
            entry["hit_terms"] = terms
            if terms:
                hit = {
                    "id": endpoint_id,
                    "url": url,
                    "terms": terms,
                    "sha256": digest,
                    "checked_at": timestamp,
                }
                if not any(
                    old.get("id") == endpoint_id and old.get("sha256") == digest
                    for old in state["hits"]
                ):
                    state["hits"].append(hit)
                    summary["new_hits"].append(hit)
        else:
            entry["note"] = result.get("error", f"http {status}")
        state["endpoints"][endpoint_id] = entry
        summary["endpoints"].append(entry)
    state["last_run"] = timestamp
    state["interval_seconds"] = DEFAULT_INTERVAL_SECONDS
    _write_state(path, state)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch official SDK endpoints for an S5E8855 compiler")
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument("--state", default=DEFAULT_STATE_PATH)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    while True:
        summary = run_once(state_path=args.state)
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            print(f"[{summary['checked_at']}] {len(summary['endpoints'])} endpoints")
            for entry in summary["endpoints"]:
                flag = "HIT " if entry["hit"] else ("CHG " if entry["changed"] else "    ")
                print(f"  {flag}{entry['id']:<26} status={entry['status']} bytes={entry['bytes']}")
            if summary["new_hits"]:
                print(f"  NEW HITS: {[hit['id'] for hit in summary['new_hits']]}")
            else:
                print("  no S5E8855 toolchain hit")
        if args.once:
            return 0
        try:
            time.sleep(max(1.0, args.interval))
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
