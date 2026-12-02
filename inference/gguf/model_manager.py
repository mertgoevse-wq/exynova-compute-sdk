"""Curated GGUF model catalogue and download manager for Phase 4.

Downloads are streamed to a temporary file, optionally verified against a known
SHA-256, then atomically renamed.  Models without a published checksum are
marked ``sha256=None`` and the download result says ``verified=False`` instead
of pretending the file was authenticated.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class ModelManagerError(RuntimeError):
    pass


class InsufficientDiskSpaceError(ModelManagerError):
    pass


class ChecksumMismatchError(ModelManagerError):
    pass


@dataclass(frozen=True)
class CuratedModel:
    id: str
    display_name: str
    repo: str
    filename: str
    quant: str
    approx_bytes: int
    sha256: str | None = None
    license: str = "unknown"
    notes: str = ""

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.filename}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "repo": self.repo,
            "filename": self.filename,
            "quant": self.quant,
            "approx_bytes": self.approx_bytes,
            "sha256": self.sha256,
            "license": self.license,
            "notes": self.notes,
            "url": self.url,
        }


CURATED_MODELS: tuple[CuratedModel, ...] = (
    CuratedModel(
        id="qwen25-05b-instruct-q4_k_m",
        display_name="Qwen2.5 0.5B Instruct (Q4_K_M)",
        repo="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        quant="Q4_K_M",
        approx_bytes=398_000_000,
        license="Apache-2.0",
        notes="Small chat model; K-quant is for llama.cpp, the ExyNova compiler needs F16/BF16/Q8_0/Q4_0.",
    ),
    CuratedModel(
        id="smollm2-135m-instruct-q4_k_m",
        display_name="SmolLM2 135M Instruct (Q4_K_M)",
        repo="HuggingFaceTB/SmolLM2-135M-Instruct-GGUF",
        filename="smollm2-135m-instruct-q4_k_m.gguf",
        quant="Q4_K_M",
        approx_bytes=105_000_000,
        license="Apache-2.0",
        notes="Fast smoke-test model for the llama.cpp bridge.",
    ),
    CuratedModel(
        id="qwen25-15b-instruct-q4_k_m",
        display_name="Qwen2.5 1.5B Instruct (Q4_K_M)",
        repo="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        quant="Q4_K_M",
        approx_bytes=1_120_000_000,
        license="Apache-2.0",
        notes="Needs ~2 GiB free RAM/VRAM for 2K context.",
    ),
)


@dataclass
class DownloadResult:
    model: CuratedModel
    path: Path
    bytes: int
    sha256: str
    verified: bool
    elapsed_s: float
    notes: list[str] = field(default_factory=list)
    resumed_from_bytes: int = 0

    def to_dict(self) -> dict:
        return {
            "model": self.model.id,
            "path": str(self.path),
            "bytes": self.bytes,
            "sha256": self.sha256,
            "verified": self.verified,
            "elapsed_s": round(self.elapsed_s, 2),
            "notes": self.notes,
            "resumed_from_bytes": self.resumed_from_bytes,
        }


_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(?:(\d+)-(\d+)|\*)/(\d+|\*)$", re.IGNORECASE)


def _parse_content_range(header_val: str | None) -> tuple[int | None, int | None, int | None]:
    """Parse an HTTP Content-Range header into ``(start, end, total)``."""
    if not header_val:
        return None, None, None
    m = _CONTENT_RANGE_RE.match(header_val.strip())
    if not m:
        return None, None, None
    start = int(m.group(1)) if m.group(1) is not None else None
    end = int(m.group(2)) if m.group(2) is not None else None
    total = int(m.group(3)) if m.group(3) != "*" else None
    return start, end, total


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelManager:
    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def free_gb(self) -> float:
        return shutil.disk_usage(self.models_dir).free / (1024**3)

    def local_models(self) -> list[Path]:
        return sorted(self.models_dir.glob("*.gguf"))

    def find(self, model_id: str) -> CuratedModel:
        for m in CURATED_MODELS:
            if m.id == model_id:
                return m
        raise ModelManagerError(f"unknown model id {model_id!r}; known: {', '.join(m.id for m in CURATED_MODELS)}")

    def disk_check(self, model: CuratedModel, headroom: float = 0.25) -> None:
        needed = model.approx_bytes * (1.0 + headroom)
        free = shutil.disk_usage(self.models_dir).free
        if free < needed:
            raise InsufficientDiskSpaceError(
                f"{model.id} needs about {needed / 1024**3:.2f} GiB free, only {free / 1024**3:.2f} GiB available"
            )

    def download(
        self,
        model: CuratedModel | str,
        *,
        progress: Callable[[int, int], None] | None = None,
        timeout_s: float = 60.0,
        force: bool = False,
    ) -> DownloadResult:
        if isinstance(model, str):
            model = self.find(model)
        dest = self.models_dir / model.filename
        notes: list[str] = []
        if dest.is_file() and not force:
            digest = _sha256_file(dest)
            verified = model.sha256 is not None and digest == model.sha256.lower()
            if model.sha256 is None:
                notes.append("no published SHA-256 in catalogue; file re-hashed locally")
            return DownloadResult(model, dest, dest.stat().st_size, digest, verified, 0.0, notes, resumed_from_bytes=0)

        self.disk_check(model)
        tmp = dest.with_suffix(dest.suffix + ".part")
        if force:
            tmp.unlink(missing_ok=True)

        start = time.time()
        existing_bytes = tmp.stat().st_size if tmp.is_file() else 0
        resumed_from_bytes = 0
        downloaded = 0
        digest = ""

        def _stream_download(use_range: bool) -> tuple[int, int, str]:
            nonlocal existing_bytes
            req_headers = {"User-Agent": "ExyNova/1.0"}
            cur_existing = existing_bytes if (use_range and existing_bytes > 0) else 0
            if cur_existing > 0:
                req_headers["Range"] = f"bytes={cur_existing}-"
            req = urllib.request.Request(model.url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", None) or resp.getcode() or 200
                cr_start, _cr_end, cr_total = _parse_content_range(resp.headers.get("Content-Range"))
                cl_raw = resp.headers.get("Content-Length")
                expected_resp_len: int | None = None
                if cl_raw is not None:
                    try:
                        expected_resp_len = int(cl_raw)
                    except ValueError:
                        expected_resp_len = None

                if cur_existing > 0 and status == 206 and (cr_start is None or cr_start == cur_existing):
                    resumed = cur_existing
                    mode = "ab"
                    h = hashlib.sha256()
                    with tmp.open("rb") as prev:
                        for chunk in iter(lambda: prev.read(4 * 1024 * 1024), b""):
                            h.update(chunk)
                else:
                    # 200 OK (server ignored Range or fresh download) or non-matching start -> rewind cleanly
                    resumed = 0
                    mode = "wb"
                    h = hashlib.sha256()

                if cr_total is not None:
                    total_size = cr_total
                elif expected_resp_len is not None:
                    total_size = resumed + expected_resp_len
                else:
                    total_size = model.approx_bytes

                cur_total = resumed
                bytes_this_req = 0
                with tmp.open(mode) as out:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        cur_total += len(chunk)
                        bytes_this_req += len(chunk)
                        if progress:
                            progress(cur_total, total_size)

                if expected_resp_len is not None and bytes_this_req < expected_resp_len:
                    raise ModelManagerError(
                        f"download interrupted for {model.id}: received {bytes_this_req} of {expected_resp_len} bytes"
                    )
                return resumed, cur_total, h.hexdigest()

        try:
            resumed_from_bytes, downloaded, digest = _stream_download(use_range=True)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing_bytes > 0:
                _s, _e, cr_total = _parse_content_range(exc.headers.get("Content-Range") if exc.headers else None)
                exc.close()
                if cr_total is not None and existing_bytes > cr_total:
                    # Stale oversized .part file: rewind and fetch cleanly without Range
                    tmp.unlink(missing_ok=True)
                    existing_bytes = 0
                    try:
                        resumed_from_bytes, downloaded, digest = _stream_download(use_range=False)
                    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as retry_exc:
                        raise ModelManagerError(f"download failed for {model.id}: {retry_exc}") from retry_exc
                else:
                    resumed_from_bytes = existing_bytes
                    downloaded = existing_bytes
                    digest = _sha256_file(tmp)
                    notes.append("server returned 416 Range Not Satisfiable; verified existing .part file")
            else:
                exc.close()
                raise ModelManagerError(f"download failed for {model.id}: HTTP {exc.code} {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            # Keep .part intact on network/stream interruptions so the next call can resume via Range
            raise ModelManagerError(f"download failed for {model.id}: {exc}") from exc

        if model.sha256 is not None and digest != model.sha256.lower():
            tmp.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"{model.id}: SHA-256 {digest} does not match catalogue {model.sha256}"
            )
        if model.sha256 is None:
            notes.append("catalogue has no SHA-256; integrity limited to a local hash")
        tmp.replace(dest)
        return DownloadResult(
            model,
            dest,
            downloaded,
            digest,
            model.sha256 is not None,
            time.time() - start,
            notes,
            resumed_from_bytes=resumed_from_bytes,
        )

    def manifest(self) -> dict:
        return {
            "models_dir": str(self.models_dir),
            "free_gb": round(self.free_gb(), 2),
            "available": [m.to_dict() for m in CURATED_MODELS],
            "local": [
                {"path": str(p), "bytes": p.stat().st_size, "sha256": _sha256_file(p)}
                for p in self.local_models()
            ],
        }


def download_model(
    model: CuratedModel | str,
    models_dir: str | Path = ".",
    *,
    progress: Callable[[int, int], None] | None = None,
    timeout_s: float = 60.0,
    force: bool = False,
) -> DownloadResult:
    """Download or resume a curated/custom model into ``models_dir`` with SHA-256 verification."""
    return ModelManager(models_dir).download(
        model,
        progress=progress,
        timeout_s=timeout_s,
        force=force,
    )


def write_manifest(path: str | Path, manager: ModelManager) -> None:
    Path(path).write_text(json.dumps(manager.manifest(), indent=2), encoding="utf-8")
