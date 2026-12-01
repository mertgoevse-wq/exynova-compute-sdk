"""Windows DPAPI credential store, env var overrides, and OpenRouter OAuth PKCE (S256)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import warnings

ENV_VAR_MAP: dict[str, str] = {
    "omniroute": "OMNIROUTE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "nvidia-nim": "NVIDIA_API_KEY",
    "groq": "GROQ_API_KEY",
    "kilo": "KILO_API_KEY",
    "gemini-api": "GEMINI_API_KEY",
    "huggingface": "HF_TOKEN",
    "llm7": "LLM7_API_KEY",
    "orcarouter": "ORCAROUTER_API_KEY",
    "bazaarlink": "BAZAARLINK_API_KEY",
    "bynara": "BYNARA_API_KEY",
    "bluesminds": "BLUESMINDS_API_KEY",
    "agentrouter": "AGENTROUTER_API_KEY",
    "custom-http": "CUSTOM_HTTP_API_KEY",
}

DEFAULT_STORE_PATH = Path(".exynova") / "secrets.dpapi.json"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01
_NON_WINDOWS_KEY = b"ExyNova-NonWindows-Obfuscation-Warning-Only"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dpapi_protect(plaintext: bytes) -> tuple[bytes, str]:
    """Protect bytes using Windows DPAPI, or warn and obfuscate on non-Windows hosts."""
    if os.name != "nt":
        warnings.warn(
            "Windows DPAPI unavailable on non-Windows platform; using obfuscated fallback.",
            UserWarning,
            stacklevel=2,
        )
        obfuscated = bytes(
            b ^ _NON_WINDOWS_KEY[i % len(_NON_WINDOWS_KEY)]
            for i, b in enumerate(plaintext)
        )
        return obfuscated, "non_windows_obfuscated"

    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
        ]

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32

    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(DATA_BLOB),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    buf = (ctypes.c_ubyte * len(plaintext)).from_buffer_copy(plaintext)
    blob_in = DATA_BLOB(len(plaintext), buf)
    blob_out = DATA_BLOB()

    ok = crypt32.CryptProtectData(
        ctypes.byref(blob_in),
        "ExyNova Credential",
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(blob_out),
    )
    if not ok:
        raise ctypes.WinError()

    try:
        protected = ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)
    return protected, "windows_dpapi"


def _dpapi_unprotect(ciphertext: bytes, protection: str) -> bytes:
    """Unprotect bytes encrypted via Windows DPAPI or non-Windows fallback."""
    if protection == "non_windows_obfuscated":
        if os.name == "nt":
            warnings.warn(
                "Reading non_windows_obfuscated secret on Windows.",
                UserWarning,
                stacklevel=2,
            )
        return bytes(
            b ^ _NON_WINDOWS_KEY[i % len(_NON_WINDOWS_KEY)]
            for i, b in enumerate(ciphertext)
        )

    if os.name != "nt":
        raise RuntimeError("Cannot decrypt Windows DPAPI secret on a non-Windows platform.")

    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
        ]

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32

    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(DATA_BLOB),
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(DATA_BLOB),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    buf = (ctypes.c_ubyte * len(ciphertext)).from_buffer_copy(ciphertext)
    blob_in = DATA_BLOB(len(ciphertext), buf)
    blob_out = DATA_BLOB()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(blob_in),
        None,
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(blob_out),
    )
    if not ok:
        raise ctypes.WinError()

    try:
        plaintext = ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)
    return plaintext


class CredentialStore:
    """Manages provider credentials via env var overrides and DPAPI-encrypted storage."""

    def __init__(self, store_path: str | os.PathLike[str] | None = None) -> None:
        self.store_path = Path(store_path) if store_path is not None else DEFAULT_STORE_PATH

    def _read_store(self) -> dict[str, Any]:
        if not self.store_path.exists():
            return {"schema_version": "1.0.0", "entries": {}}
        with self.store_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return {"schema_version": "1.0.0", "entries": {}}
        entries = data.get("entries")
        if not isinstance(entries, dict):
            data["entries"] = {}
        return data

    def _write_store(self, data: dict[str, Any]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        os.replace(tmp_path, self.store_path)

    def set_key(self, provider_id: str, secret: str) -> None:
        """Encrypt and persist an API key/token for provider_id."""
        if not provider_id or not provider_id.strip():
            raise ValueError("provider_id must not be empty")
        if not secret:
            raise ValueError("secret must not be empty")

        protected, protection = _dpapi_protect(secret.encode("utf-8"))
        data = self._read_store()
        data["entries"][provider_id] = {
            "protection": protection,
            "ciphertext_b64": base64.b64encode(protected).decode("ascii"),
            "updated_at": _now_iso(),
        }
        self._write_store(data)

    def get_key(self, provider_id: str, prefer_env: bool = True) -> str | None:
        """Return secret from environment override or DPAPI store, or None if unconfigured."""
        env_name = ENV_VAR_MAP.get(provider_id)
        if prefer_env and env_name:
            env_val = os.environ.get(env_name, "").strip()
            if env_val:
                return env_val

        data = self._read_store()
        entry = data.get("entries", {}).get(provider_id)
        if isinstance(entry, dict) and entry.get("ciphertext_b64"):
            raw_cipher = base64.b64decode(entry["ciphertext_b64"])
            protection = str(entry.get("protection", "windows_dpapi"))
            return _dpapi_unprotect(raw_cipher, protection).decode("utf-8")

        if not prefer_env and env_name:
            env_val = os.environ.get(env_name, "").strip()
            if env_val:
                return env_val
        return None

    def delete_key(self, provider_id: str) -> bool:
        """Remove a stored credential from the DPAPI file."""
        data = self._read_store()
        entries = data.get("entries", {})
        if provider_id not in entries:
            return False
        del entries[provider_id]
        self._write_store(data)
        return True

    def list_configured(self) -> list[dict[str, Any]]:
        """List configured providers and storage metadata without ever exposing raw secrets."""
        data = self._read_store()
        entries = data.get("entries", {})
        seen = set(entries.keys()) | set(ENV_VAR_MAP.keys())
        configured: list[dict[str, Any]] = []

        for provider_id in sorted(seen):
            env_name = ENV_VAR_MAP.get(provider_id)
            env_present = bool(env_name and os.environ.get(env_name, "").strip())
            entry = entries.get(provider_id)
            store_present = isinstance(entry, dict) and bool(entry.get("ciphertext_b64"))

            if not env_present and not store_present:
                continue

            if env_present:
                source = "env"
                protection = "process_env"
                updated_at = entry.get("updated_at") if isinstance(entry, dict) else None
            else:
                source = "dpapi_store"
                protection = str(entry.get("protection", "windows_dpapi"))
                updated_at = entry.get("updated_at")

            configured.append(
                {
                    "provider_id": provider_id,
                    "configured": True,
                    "source": source,
                    "protection": protection,
                    "env_var": env_name,
                    "updated_at": updated_at,
                }
            )
        return configured


@dataclass(frozen=True)
class PKCEAuthRequest:
    """OpenRouter OAuth PKCE S256 authorization request parameters."""

    auth_url: str
    code_verifier: str
    code_challenge: str
    code_challenge_method: str
    callback_url: str
    state: str


def generate_pkce_s256(code_verifier: str | None = None) -> tuple[str, str]:
    """Generate a PKCE (code_verifier, S256 code_challenge) pair."""
    verifier = code_verifier or secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_openrouter_auth_url(
    callback_url: str,
    code_verifier: str | None = None,
    state: str | None = None,
    auth_base_url: str = "https://openrouter.ai/auth",
) -> PKCEAuthRequest:
    """Build an OpenRouter OAuth PKCE (S256) authorization URL."""
    if not callback_url or not callback_url.strip():
        raise ValueError("callback_url must not be empty")
    verifier, challenge = generate_pkce_s256(code_verifier)
    csrf_state = state or secrets.token_urlsafe(24)
    query = urllib.parse.urlencode(
        {
            "callback_url": callback_url,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": csrf_state,
        }
    )
    sep = "&" if "?" in auth_base_url else "?"
    return PKCEAuthRequest(
        auth_url=f"{auth_base_url}{sep}{query}",
        code_verifier=verifier,
        code_challenge=challenge,
        code_challenge_method="S256",
        callback_url=callback_url,
        state=csrf_state,
    )


def exchange_openrouter_code(
    code: str,
    code_verifier: str,
    code_challenge_method: str = "S256",
    endpoint: str = "https://openrouter.ai/api/v1/auth/keys",
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Exchange an OpenRouter PKCE authorization code for an API key."""
    if not code or not code_verifier:
        raise ValueError("code and code_verifier are required")

    payload = json.dumps(
        {
            "code": code,
            "code_verifier": code_verifier,
            "code_challenge_method": code_challenge_method,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "ExyNova/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RuntimeError("Unexpected non-object JSON from OpenRouter OAuth exchange")
            return parsed
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        exc.close()
        raise RuntimeError(f"OpenRouter OAuth exchange failed ({exc.code}): {body}") from exc
