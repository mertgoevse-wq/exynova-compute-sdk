"""ExyNova Phase 10 Cross-Device Pairing: HMAC-SHA256 tokens, monotonic TTL & replay protection."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from harness.core.types import utc_now_iso

DEFAULT_PAIRING_TTL_SEC = 300.0


class PairingError(ValueError):
    """Base error for cross-device pairing and authentication failures."""


class MalformedTokenError(PairingError):
    """Raised when a serialized pairing token cannot be decoded."""


class UnknownDeviceError(PairingError):
    """Raised when a token references an unregistered device_id."""


class InvalidSignatureError(PairingError):
    """Raised when HMAC-SHA256 verification fails."""


class TokenExpiredError(PairingError):
    """Raised when a token falls outside the allowed monotonic timestamp window."""


class TokenReplayError(PairingError):
    """Raised when a token nonce has already been observed within its TTL."""


@dataclass
class DeviceIdentity:
    """Paired device identity backed by a high-entropy shared HMAC secret."""

    device_id: str
    shared_secret: bytes
    device_name: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not isinstance(self.device_id, str) or not self.device_id.strip():
            raise ValueError("device_id must be a non-empty string")
        if not isinstance(self.shared_secret, (bytes, bytearray)) or len(self.shared_secret) == 0:
            raise ValueError("shared_secret must be non-empty bytes")
        if isinstance(self.shared_secret, bytearray):
            self.shared_secret = bytes(self.shared_secret)

    @classmethod
    def generate(
        cls,
        device_id: str,
        *,
        device_name: str = "",
        secret_bytes: int = 32,
    ) -> DeviceIdentity:
        if secret_bytes < 16:
            raise ValueError("secret_bytes must be >= 16")
        return cls(
            device_id=device_id,
            shared_secret=secrets.token_bytes(secret_bytes),
            device_name=device_name,
        )


class SeenNonceCache:
    """Thread-safe replay cache storing seen (device_id, nonce) pairs until expiry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[tuple[str, str], float] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [key for key, exp in self._seen.items() if exp <= now]
        for key in expired:
            del self._seen[key]

    def check_and_mark(
        self,
        device_id: str,
        nonce: str,
        *,
        now: float,
        ttl_sec: float,
    ) -> None:
        if not nonce:
            raise MalformedTokenError("Token nonce must be non-empty")
        key = (device_id, nonce)
        with self._lock:
            self._prune_locked(now)
            if key in self._seen:
                raise TokenReplayError(f"Replay detected for device={device_id!r} nonce={nonce!r}")
            self._seen[key] = now + max(0.0, float(ttl_sec))

    def __len__(self) -> int:
        with self._lock:
            return len(self._seen)


def _compute_hmac(secret: bytes, payload: bytes) -> str:
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


@dataclass
class PairingToken:
    """HMAC-SHA256 signed pairing token with monotonic timestamp window & nonce."""

    device_id: str
    issued_at: float
    ttl_sec: float
    nonce: str
    signature: str

    def canonical_payload(self) -> bytes:
        data = {
            "device_id": self.device_id,
            "issued_at": float(self.issued_at),
            "ttl_sec": float(self.ttl_sec),
            "nonce": self.nonce,
        }
        return json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")

    @classmethod
    def issue(
        cls,
        identity: DeviceIdentity,
        *,
        ttl_sec: float = DEFAULT_PAIRING_TTL_SEC,
        clock: Callable[[], float] = time.monotonic,
        nonce_bytes: int = 16,
    ) -> PairingToken:
        if ttl_sec <= 0:
            raise ValueError("ttl_sec must be > 0")
        if nonce_bytes < 8:
            raise ValueError("nonce_bytes must be >= 8")
        issued_at = float(clock())
        nonce = secrets.token_bytes(nonce_bytes).hex()
        unsigned = cls(
            device_id=identity.device_id,
            issued_at=issued_at,
            ttl_sec=float(ttl_sec),
            nonce=nonce,
            signature="",
        )
        sig = _compute_hmac(identity.shared_secret, unsigned.canonical_payload())
        unsigned.signature = sig
        return unsigned

    def encode(self) -> str:
        envelope = {
            "device_id": self.device_id,
            "issued_at": float(self.issued_at),
            "ttl_sec": float(self.ttl_sec),
            "nonce": self.nonce,
            "signature": self.signature,
        }
        raw = json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii")

    @classmethod
    def decode(cls, raw_token: str) -> PairingToken:
        if not isinstance(raw_token, str) or not raw_token.strip():
            raise MalformedTokenError("Pairing token must be a non-empty string")
        try:
            padded = raw_token.strip()
            rem = len(padded) % 4
            if rem:
                padded += "=" * (4 - rem)
            raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
            data = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise MalformedTokenError(f"Invalid pairing token encoding: {exc}") from exc

        if not isinstance(data, dict):
            raise MalformedTokenError("Decoded pairing token must be a JSON object")

        for req in ("device_id", "issued_at", "ttl_sec", "nonce", "signature"):
            if req not in data:
                raise MalformedTokenError(f"Pairing token missing field {req!r}")

        try:
            device_id = str(data["device_id"])
            issued_at = float(data["issued_at"])
            ttl_sec = float(data["ttl_sec"])
            nonce = str(data["nonce"])
            signature = str(data["signature"])
        except (TypeError, ValueError) as exc:
            raise MalformedTokenError(f"Malformed pairing token field: {exc}") from exc

        if not device_id or not nonce or not signature:
            raise MalformedTokenError("Pairing token contains empty required fields")

        return cls(
            device_id=device_id,
            issued_at=issued_at,
            ttl_sec=ttl_sec,
            nonce=nonce,
            signature=signature,
        )

    def verify(
        self,
        secret_or_identity: bytes | DeviceIdentity,
        *,
        replay_cache: SeenNonceCache | None = None,
        ttl_sec: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        now: float | None = None,
        max_clock_skew_sec: float = 1.0,
    ) -> PairingToken:
        if isinstance(secret_or_identity, DeviceIdentity):
            if not hmac.compare_digest(self.device_id, secret_or_identity.device_id):
                raise UnknownDeviceError(f"Token device_id {self.device_id!r} mismatch")
            secret = secret_or_identity.shared_secret
        else:
            secret = bytes(secret_or_identity)

        expected_sig = _compute_hmac(secret, self.canonical_payload())
        if not hmac.compare_digest(expected_sig, self.signature):
            raise InvalidSignatureError("Pairing token HMAC-SHA256 signature mismatch")

        current = float(clock()) if now is None else float(now)
        effective_ttl = (
            float(self.ttl_sec)
            if ttl_sec is None
            else min(float(self.ttl_sec), float(ttl_sec))
        )
        if effective_ttl <= 0.0:
            raise TokenExpiredError("Pairing token TTL is non-positive")

        age = current - float(self.issued_at)
        if age < -float(max_clock_skew_sec):
            raise TokenExpiredError(
                f"Pairing token timestamp is in the future (age={age:.3f}s)"
            )
        if age > effective_ttl:
            raise TokenExpiredError(
                f"Pairing token expired (age={age:.3f}s > ttl={effective_ttl:.3f}s)"
            )

        if replay_cache is not None:
            replay_cache.check_and_mark(
                self.device_id,
                self.nonce,
                now=current,
                ttl_sec=effective_ttl,
            )

        return self


class PairingVerifier:
    """Stateful verifier managing paired DeviceIdentities, monotonic TTL & replay cache."""

    def __init__(
        self,
        identities: list[DeviceIdentity] | tuple[DeviceIdentity, ...] = (),
        *,
        ttl_sec: float = DEFAULT_PAIRING_TTL_SEC,
        clock: Callable[[], float] = time.monotonic,
        max_clock_skew_sec: float = 1.0,
    ) -> None:
        self.ttl_sec = float(ttl_sec)
        self.clock = clock
        self.max_clock_skew_sec = float(max_clock_skew_sec)
        self.replay_cache = SeenNonceCache()
        self._lock = threading.RLock()
        self._devices: dict[str, DeviceIdentity] = {}
        for ident in identities:
            self.register_device(ident)

    def register_device(self, identity: DeviceIdentity) -> None:
        with self._lock:
            self._devices[identity.device_id] = identity

    def get_device(self, device_id: str) -> DeviceIdentity | None:
        with self._lock:
            return self._devices.get(device_id)

    def verify_token(
        self,
        token: str | PairingToken,
        *,
        now: float | None = None,
    ) -> tuple[PairingToken, DeviceIdentity]:
        parsed = PairingToken.decode(token) if isinstance(token, str) else token
        with self._lock:
            identity = self._devices.get(parsed.device_id)
        if identity is None:
            raise UnknownDeviceError(f"Unknown paired device: {parsed.device_id!r}")
        parsed.verify(
            identity,
            replay_cache=self.replay_cache,
            ttl_sec=self.ttl_sec,
            clock=self.clock,
            now=now,
            max_clock_skew_sec=self.max_clock_skew_sec,
        )
        return parsed, identity


def sign_request_hmac(
    secret: bytes,
    *,
    method: str,
    path: str,
    body: bytes,
    nonce: str,
) -> str:
    """Compute HMAC-SHA256 request binding signature over method, path, body hash & nonce."""
    body_sha = hashlib.sha256(body).hexdigest()
    canonical = f"{method.upper()}\n{path}\n{body_sha}\n{nonce}".encode("utf-8")
    return _compute_hmac(secret, canonical)


def verify_request_hmac(
    secret: bytes,
    signature: str,
    *,
    method: str,
    path: str,
    body: bytes,
    nonce: str,
) -> bool:
    """Constant-time verification of X-ExyNova-Signature request binding."""
    expected = sign_request_hmac(secret, method=method, path=path, body=body, nonce=nonce)
    return hmac.compare_digest(expected, signature.strip())
