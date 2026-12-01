"""llama.cpp server bridge for Phase 4 local inference.

The adapter talks to a locally running ``llama-server`` over its HTTP API.  It
does not vendor or link llama.cpp (MIT); the user supplies the binary.  Nothing
is simulated: if the server is absent or unhealthy, calls raise
:class:`LlamaCppUnavailable` and the caller must report that honestly.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


class LlamaCppUnavailable(RuntimeError):
    """The llama.cpp server binary or endpoint is not available."""


class LlamaCppError(RuntimeError):
    """The server returned an error or an invalid response."""


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    threads: int
    gpu_layers: int
    context: int
    batch: int
    notes: str = ""


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "sm-a566b": HardwareProfile(
        name="sm-a566b",
        threads=5,
        gpu_layers=99,
        context=2048,
        batch=256,
        notes="Exynos 1580 + Xclipse 540; requires a Vulkan-enabled llama.cpp build",
    ),
    "host": HardwareProfile(
        name="host",
        threads=max(1, (os.cpu_count() or 8) - 2),
        gpu_layers=99,
        context=4096,
        batch=512,
        notes="desktop CPU/Vulkan",
    ),
    "cpu-only": HardwareProfile(name="cpu-only", threads=max(1, os.cpu_count() or 4), gpu_layers=0, context=2048, batch=256),
}


def find_llama_server(explicit: str | Path | None = None) -> Path | None:
    """Locate ``llama-server`` from an explicit path, env var, or PATH."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("EXYNOVA_LLAMA_SERVER")
    if env:
        candidates.append(Path(env))
    for name in ("llama-server", "llama-server.exe", "server"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class LlamaCppServerManager:
    """Owns one ``llama-server`` subprocess and its lifecycle."""

    model_path: Path
    profile: HardwareProfile = field(default_factory=lambda: HARDWARE_PROFILES["host"])
    binary: Path | None = None
    port: int = 0
    extra_args: tuple[str, ...] = ()
    startup_timeout_s: float = 90.0
    _proc: subprocess.Popen | None = None
    _log_path: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> str:
        if self._proc is not None and self._proc.poll() is None:
            return self.base_url
        binary = find_llama_server(self.binary)
        if binary is None:
            raise LlamaCppUnavailable(
                "llama-server not found. Set EXYNOVA_LLAMA_SERVER or pass binary=<path>."
            )
        if not Path(self.model_path).is_file():
            raise LlamaCppUnavailable(f"model not found: {self.model_path}")
        self.port = self.port or _free_port()
        cmd = [
            str(binary),
            "--model", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--threads", str(self.profile.threads),
            "--ctx-size", str(self.profile.context),
            "--batch-size", str(self.profile.batch),
            "--n-gpu-layers", str(self.profile.gpu_layers),
            *self.extra_args,
        ]
        log_dir = Path(os.environ.get("TEMP") or os.environ.get("TMPDIR") or ".")
        self._log_path = log_dir / f"exynova_llama_server_{self.port}.log"
        log = self._log_path.open("wb")
        try:
            self._proc = subprocess.Popen(  # noqa: S603 - explicit local binary
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        finally:
            log.close()
        deadline = time.time() + self.startup_timeout_s
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = self._log_tail()
                raise LlamaCppUnavailable(
                    f"llama-server exited with code {self._proc.returncode}: {tail}"
                )
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        body = resp.read().decode("utf-8", "replace")
                        if "ok" in body.lower() or body.strip() in ("{}", ""):
                            return self.base_url
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(0.4)
        self.stop()
        raise LlamaCppUnavailable(
            f"llama-server did not become healthy within {self.startup_timeout_s:.0f}s; log: {self._log_path}"
        )

    def _log_tail(self, limit: int = 1200) -> str:
        if not self._log_path or not self._log_path.is_file():
            return "(no log)"
        data = self._log_path.read_text(errors="replace")
        return data[-limit:]

    def stop(self) -> None:
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def __enter__(self) -> "LlamaCppServerManager":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()


class LlamaCppAdapter:
    """Minimal HTTP client for a running llama-server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_s: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def is_available(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=2.0) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return False

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise LlamaCppError(f"llama-server HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise LlamaCppUnavailable(f"llama-server unreachable at {self.base_url}: {exc}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LlamaCppError(f"llama-server returned non-JSON: {raw[:200]!r}") from exc

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: tuple[str, ...] = (),
    ) -> dict:
        if not self.is_available():
            raise LlamaCppUnavailable(f"llama-server not healthy at {self.base_url}")
        payload = {
            "prompt": prompt,
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if stop:
            payload["stop"] = list(stop)
        out = self._post("/completion", payload)
        text = str(out.get("content", ""))
        timings = out.get("timings") or {}
        return {
            "text": text,
            "tokens": int(out.get("tokens_predicted") or 0),
            "tokens_per_sec": float(timings.get("predicted_per_second") or 0.0),
            "prompt_ms": float(timings.get("prompt_ms") or 0.0),
            "raw": out,
        }

    def chat(self, messages: list[dict], *, max_tokens: int = 128, temperature: float = 0.0) -> dict:
        if not self.is_available():
            raise LlamaCppUnavailable(f"llama-server not healthy at {self.base_url}")
        out = self._post(
            "/v1/chat/completions",
            {
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "stream": False,
            },
        )
        try:
            text = out["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlamaCppError(f"unexpected chat response: {json.dumps(out)[:300]}") from exc
        usage = out.get("usage") or {}
        return {"text": str(text), "completion_tokens": int(usage.get("completion_tokens") or 0), "raw": out}


_GBNF_LITERAL = {
    "string": 'string ::= "\\"" ( [^"\\\\] | "\\\\" . )* "\\""\n',
    "integer": "integer ::= \"-\"? (\"0\" | [1-9] [0-9]*)\n",
    "number": "number ::= \"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)?\n",
    "boolean": 'boolean ::= "true" | "false"\n',
    "null": 'null ::= "null"\n',
}


def json_schema_to_gbnf(schema: dict, root_name: str = "root") -> str:
    """Convert a JSON Schema subset to a llama.cpp GBNF grammar.

    Supports objects (properties/required/additionalProperties=false), arrays,
    strings, integers, numbers, booleans and null.  Unsupported keywords raise
    ``ValueError`` rather than producing a grammar that accepts wrong output.
    """
    rules: dict[str, str] = {}
    emitted: set[str] = set()

    def rule_name(name: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
        if not safe or safe[0].isdigit():
            safe = f"r_{safe}"
        return safe

    def emit_primitive(kind: str) -> str:
        if kind not in _GBNF_LITERAL:
            raise ValueError(f"unsupported JSON schema type {kind!r}")
        base = rule_name(kind)
        if base not in emitted:
            rules[base] = _GBNF_LITERAL[kind]
            emitted.add(base)
        return base

    def build(node: dict, hint: str) -> str:
        if not isinstance(node, dict):
            raise ValueError("schema node must be an object")
        if "enum" in node:
            values = node["enum"]
            if not values:
                raise ValueError("empty enum")
            parts = []
            for v in values:
                if isinstance(v, str):
                    parts.append(json.dumps(v))
                elif isinstance(v, bool):
                    parts.append("true" if v else "false")
                elif v is None:
                    parts.append("null")
                else:
                    parts.append(json.dumps(v))
            name = rule_name(hint + "_enum")
            rules[name] = " | ".join(parts)
            return name
        if "oneOf" in node or "anyOf" in node:
            options = node.get("oneOf") or node.get("anyOf")
            names = [build(o, f"{hint}_{i}") for i, o in enumerate(options)]
            name = rule_name(hint + "_alt")
            rules[name] = " | ".join(names)
            return name
        kind = node.get("type")
        if isinstance(kind, list):
            names = [build({**node, "type": k}, f"{hint}_{k}") for k in kind]
            name = rule_name(hint + "_union")
            rules[name] = " | ".join(names)
            return name
        if kind == "object" or "properties" in node:
            props: dict = node.get("properties") or {}
            required = set(node.get("required") or [])
            if node.get("additionalProperties", False):
                raise ValueError("additionalProperties=true is not supported by this GBNF converter")
            members = []
            for key, sub in props.items():
                ref = build(sub, f"{hint}_{key}")
                members.append((key, ref, key in required))
            name = rule_name(hint + "_obj")
            seq = ["\"{\""]
            optional_rules = []
            for idx, (key, ref, is_req) in enumerate(members):
                pair_rule = rule_name(f"{hint}_{key}_pair")
                rules[pair_rule] = f"{json.dumps(key)} \":\" {ref}"
                if is_req:
                    seq.append(("" if idx == 0 else " \",\" ") + f" {pair_rule}")
                else:
                    opt = rule_name(f"{hint}_{key}_opt")
                    optional_rules.append((opt, pair_rule, idx))
            if optional_rules:
                # Optional members are appended as a comma-joined sequence after required ones.
                rest_name = rule_name(hint + "_rest")
                rest_parts = [f"(\" , \" {p})?" for _o, p, _i in optional_rules]
                rules[rest_name] = " ".join(rest_parts)
                # Replace the literal ", " with a comma token compatible with GBNF.
                rules[rest_name] = " ".join(f"(\",\" {p})?" for _o, p, _i in optional_rules)
                seq.append(f" {rest_name}")
            seq.append(" \"}\"")
            rules[name] = " ".join(seq)
            return name
        if kind == "array":
            items = node.get("items")
            if not isinstance(items, dict):
                raise ValueError("array schema requires 'items'")
            item_ref = build(items, f"{hint}_item")
            name = rule_name(hint + "_arr")
            rules[name] = f"\"[\" ( {item_ref} (\",\" {item_ref})* )? \"]\""
            return name
        if kind in _GBNF_LITERAL:
            return emit_primitive(kind)
        raise ValueError(f"unsupported JSON schema node: {json.dumps(node)[:200]}")

    root = build(schema, root_name)
    lines = [f"root ::= {root}"]
    for name in sorted(rules):
        lines.append(f"{name} ::= {rules[name]}")
    return "\n".join(lines) + "\n"
