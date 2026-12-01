"""Curated GGUF model catalogue and download manager for Phase 4.

Downloads are streamed to a temporary file, optionally verified against a known
SHA-256, then atomically renamed.  Models without a published checksum are
marked ``sha256=None`` and the download result says ``verified=False`` instead
of pretending the file was authenticated.
"""

from __future__ import annotations

import hashlib
import json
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

    def to_dict(self) -> dict:
        return {
            "model": self.model.id,
            "path": str(self.path),
            "bytes": self.bytes,
            "sha256": self.sha256,
            "verified": self.verified,
            "elapsed_s": round(self.elapsed_s, 2),
            "notes": self.notes,
        }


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
            verified = model.sha256 is not None and digest == model.sha256
            if model.sha256 is None:
                notes.append("no published SHA-256 in catalogue; file re-hashed locally")
            return DownloadResult(model, dest, dest.stat().st_size, digest, verified, 0.0, notes)

        self.disk_check(model)
        tmp = dest.with_suffix(dest.suffix + ".part")
        start = time.time()
        h = hashlib.sha256()
        downloaded = 0
        req = urllib.request.Request(model.url, headers={"User-Agent": "ExyNova/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or model.approx_bytes)
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
                    downloaded += len(chunk)
                    if progress:
                        progress(downloaded, total)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            raise ModelManagerError(f"download failed for {model.id}: {exc}") from exc

        digest = h.hexdigest()
        if model.sha256 is not None and digest != model.sha256:
            tmp.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"{model.id}: SHA-256 {digest} does not match catalogue {model.sha256}"
            )
        if model.sha256 is None:
            notes.append("catalogue has no SHA-256; integrity limited to a local hash")
        tmp.replace(dest)
        return DownloadResult(model, dest, downloaded, digest, model.sha256 is not None, time.time() - start, notes)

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


def write_manifest(path: str | Path, manager: ModelManager) -> None:
    Path(path).write_text(json.dumps(manager.manifest(), indent=2), encoding="utf-8")
