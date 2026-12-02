"""CivitAI REST v1 Catalog, Search & Verified Download Adapter (P1-1).

Honesty boundary:
    CivitAI serves Stable Diffusion / SDXL / Flux image checkpoints
    (``.safetensors`` / ``.ckpt``). ExyNova does NOT claim CivitAI checkpoints run
    on Exynos 1580 ENN NPU or Vulkan GPU without an explicit compiled/supported
    image backend; every catalog entry reports ``execution_status="download_and_inspect_only"``.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import os
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from contracts.v1 import check_workspace_path_safe

CIVITAI_API_BASE = "https://civitai.com/api/v1"
DEFAULT_MAX_DOWNLOAD_BYTES = 12 * 1024 * 1024 * 1024  # 12 GiB safety cap
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(?:(\d+)-(\d+)|\*)/(\d+|\*)$", re.IGNORECASE)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class CivitAIError(RuntimeError):
    """Raised when a CivitAI API request, validation, or download fails."""


@dataclass(frozen=True)
class CivitAIFileInfo:
    file_id: int
    name: str
    size_kb: float
    format: str
    sha256: str | None
    download_url: str
    primary: bool = False


@dataclass(frozen=True)
class CivitAIModelSummary:
    model_id: int
    name: str
    model_type: str
    nsfw: bool
    base_model: str
    version_id: int
    version_name: str
    downloads: int
    thumbs_up: int
    execution_status: str = "download_and_inspect_only"
    files: list[CivitAIFileInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitize_filename(name: str) -> str:
    clean = _SAFE_FILENAME_RE.sub("_", Path(name).name).strip("._")
    return clean or "civitai_model.safetensors"


def parse_civitai_items(payload: dict[str, Any], *, sfw_only: bool = True) -> list[CivitAIModelSummary]:
    """Parse CivitAI ``/api/v1/models`` JSON payload (live or cached) into normalized entries."""
    items = payload.get("items") or []
    results: list[CivitAIModelSummary] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        is_nsfw = bool(item.get("nsfw", False))
        if sfw_only and is_nsfw:
            continue
        versions = item.get("modelVersions") or []
        if not versions:
            continue
        ver = versions[0]
        parsed_files: list[CivitAIFileInfo] = []
        for f in ver.get("files") or []:
            if not isinstance(f, dict):
                continue
            dl_url = str(f.get("downloadUrl") or "").strip()
            if not dl_url.startswith("https://"):
                continue
            hashes = f.get("hashes") or {}
            meta = f.get("metadata") or {}
            sha = hashes.get("SHA256")
            parsed_files.append(
                CivitAIFileInfo(
                    file_id=int(f.get("id") or 0),
                    name=str(f.get("name") or f"model_{item.get('id')}.safetensors"),
                    size_kb=float(f.get("sizeKB") or 0.0),
                    format=str(meta.get("format") or "SafeTensor"),
                    sha256=str(sha).lower() if sha else None,
                    download_url=dl_url,
                    primary=bool(f.get("primary", False)),
                )
            )
        stats = item.get("stats") or {}
        results.append(
            CivitAIModelSummary(
                model_id=int(item.get("id") or 0),
                name=str(item.get("name") or ""),
                model_type=str(item.get("type") or "Checkpoint"),
                nsfw=is_nsfw,
                base_model=str(ver.get("baseModel") or ""),
                version_id=int(ver.get("id") or 0),
                version_name=str(ver.get("name") or ""),
                downloads=int(stats.get("downloadCount") or 0),
                thumbs_up=int(stats.get("thumbsUpCount") or 0),
                execution_status="download_and_inspect_only",
                files=parsed_files,
            )
        )
    return results


def _parse_content_range(header_val: str | None) -> tuple[int | None, int | None, int | None]:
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
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def probe_local_image_backend() -> dict[str, Any]:
    """Honestly report whether a local SDXL/Flux image runtime is installed."""
    has_diffusers = importlib.util.find_spec("diffusers") is not None
    sd_bin = shutil.which("sd-cli") or shutil.which("sd") or shutil.which("stable-diffusion")
    if sd_bin:
        return {
            "available": True,
            "backend": "sd.cpp",
            "binary": sd_bin,
            "execution_mode": "local_sd_cli",
            "execution_status": "local_sd_cli",
            "supported_formats": ["safetensors", "ckpt", "gguf"],
        }
    if has_diffusers:
        return {
            "available": True,
            "backend": "diffusers",
            "execution_mode": "local_diffusers",
            "execution_status": "local_diffusers",
            "supported_formats": ["safetensors", "ckpt"],
        }
    return {
        "available": False,
        "backend": None,
        "execution_mode": "download_and_inspect_only",
        "execution_status": "download_and_inspect_only",
        "supported_formats": ["safetensors", "ckpt"],
        "reason": "No local SDXL/Flux image generation runtime (diffusers/sd.cpp) detected; CivitAI checkpoints are download-and-inspect only.",
    }


class CivitAIAdapter:
    """Legal, bounded, SHA-256 verified CivitAI catalog & checkpoint downloader."""

    probe_local_image_backend = staticmethod(probe_local_image_backend)

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = CIVITAI_API_BASE,
        timeout_s: float = 20.0,
        allow_loopback: bool = False,
    ) -> None:
        self.api_key = api_key or os.environ.get("CIVITAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.allow_loopback = bool(allow_loopback)

    def _is_allowed_download_url(self, download_url: str) -> bool:
        parsed = urllib.parse.urlsplit(download_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "https" and (host == "civitai.com" or host.endswith(".civitai.com")):
            return True
        if parsed.scheme in ("http", "https") and host in _LOOPBACK_HOSTS:
            base_parsed = urllib.parse.urlsplit(self.base_url)
            if self.allow_loopback or (
                (base_parsed.hostname or "").lower() in _LOOPBACK_HOSTS
                and base_parsed.netloc == parsed.netloc
            ):
                return True
        return False

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": "ExyNova/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def search_models(
        self,
        query: str = "",
        *,
        types: str = "Checkpoint",
        limit: int = 10,
        nsfw: bool = False,
        sort: str = "Highest Rated",
    ) -> list[CivitAIModelSummary]:
        params: dict[str, Any] = {
            "limit": max(1, min(int(limit), 50)),
            "nsfw": "true" if nsfw else "false",
            "sort": sort,
        }
        if query.strip():
            params["query"] = query.strip()
        if types.strip():
            params["types"] = types.strip()
        url = f"{self.base_url}/models?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise CivitAIError(f"CivitAI HTTP {exc.code}: {exc.reason}") from exc
        except Exception as exc:
            raise CivitAIError(f"CivitAI request failed: {exc}") from exc
        return parse_civitai_items(data, sfw_only=not nsfw)

    @staticmethod
    def load_cached_catalog(path: str | Path, *, sfw_only: bool = True) -> list[CivitAIModelSummary]:
        """Parse an offline cached CivitAI catalog JSON without touching network."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return parse_civitai_items(data, sfw_only=sfw_only)

    def download_model_asset(
        self,
        download_url: str,
        dest_dir: str | Path,
        *,
        filename: str | None = None,
        expected_sha256: str | None = None,
        max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
        workspace_root: str | Path | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Stream a model asset to disk with HTTP Range resume, byte-cap, and SHA-256 verification."""
        if not self._is_allowed_download_url(download_url):
            raise CivitAIError(f"Refusing non-CivitAI HTTPS URL: {download_url!r}")

        parsed = urllib.parse.urlsplit(download_url)
        target_dir = Path(dest_dir).resolve()
        if workspace_root is not None:
            safe, resolved = check_workspace_path_safe(workspace_root, target_dir)
            if not safe:
                raise CivitAIError(f"Unsafe destination directory: {resolved}")
            target_dir = Path(resolved)
        target_dir.mkdir(parents=True, exist_ok=True)
        out_name = _sanitize_filename(filename or Path(parsed.path).name or "model.safetensors")
        out_path = target_dir / out_name
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")
        if force:
            tmp_path.unlink(missing_ok=True)

        notes: list[str] = []
        existing_bytes = tmp_path.stat().st_size if tmp_path.is_file() else 0
        if existing_bytes > max_bytes:
            tmp_path.unlink(missing_ok=True)
            raise CivitAIError(f"Existing partial download exceeds byte limit ({existing_bytes} > {max_bytes})")

        def _fetch(use_range: bool) -> tuple[int, int, str]:
            nonlocal existing_bytes
            headers = self._headers()
            cur_existing = existing_bytes if (use_range and existing_bytes > 0) else 0
            if cur_existing > 0:
                headers["Range"] = f"bytes={cur_existing}-"
            req = urllib.request.Request(download_url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=max(self.timeout_s, 60.0)) as resp:
                status = getattr(resp, "status", None) or resp.getcode() or 200
                cr_start, _cr_end, cr_total = _parse_content_range(resp.headers.get("Content-Range"))
                if cr_total is not None and cr_total > max_bytes:
                    raise CivitAIError(f"Content-Range total {cr_total} exceeds limit {max_bytes}")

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
                    hasher = hashlib.sha256()
                    with tmp_path.open("rb") as prev:
                        for chunk in iter(lambda: prev.read(4 * 1024 * 1024), b""):
                            hasher.update(chunk)
                else:
                    resumed = 0
                    mode = "wb"
                    hasher = hashlib.sha256()

                if expected_resp_len is not None and (resumed + expected_resp_len) > max_bytes:
                    raise CivitAIError(
                        f"Content-Length {resumed + expected_resp_len} exceeds limit {max_bytes}"
                    )

                total = resumed
                bytes_this_req = 0
                with tmp_path.open(mode) as handle:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        bytes_this_req += len(chunk)
                        if total > max_bytes:
                            raise CivitAIError(f"Download exceeded byte limit ({total} > {max_bytes})")
                        handle.write(chunk)
                        hasher.update(chunk)

                if expected_resp_len is not None and bytes_this_req < expected_resp_len:
                    raise CivitAIError(
                        f"Download interrupted for {out_name}: received {bytes_this_req} of {expected_resp_len} bytes"
                    )
                return resumed, total, hasher.hexdigest().lower()

        resumed_from_bytes = 0
        total = 0
        actual_sha = ""
        try:
            resumed_from_bytes, total, actual_sha = _fetch(use_range=True)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing_bytes > 0:
                _s, _e, cr_total = _parse_content_range(exc.headers.get("Content-Range") if exc.headers else None)
                exc.close()
                if cr_total is not None and existing_bytes > cr_total:
                    tmp_path.unlink(missing_ok=True)
                    existing_bytes = 0
                    try:
                        resumed_from_bytes, total, actual_sha = _fetch(use_range=False)
                    except Exception as retry_exc:
                        raise CivitAIError(f"CivitAI download failed: {retry_exc}") from retry_exc
                else:
                    resumed_from_bytes = existing_bytes
                    total = existing_bytes
                    actual_sha = _sha256_file(tmp_path)
                    notes.append("server returned 416 Range Not Satisfiable; verified existing .part file")
            else:
                exc.close()
                raise CivitAIError(f"CivitAI HTTP {exc.code}: {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            # Keep .part intact so subsequent download_model_asset calls can resume via Range
            raise CivitAIError(f"CivitAI download interrupted: {exc}") from exc

        if expected_sha256 and actual_sha != expected_sha256.strip().lower():
            tmp_path.unlink(missing_ok=True)
            raise CivitAIError(
                f"SHA-256 mismatch for {out_name}: expected {expected_sha256}, got {actual_sha}"
            )
        tmp_path.replace(out_path)

        backend = probe_local_image_backend()
        return {
            "ok": True,
            "path": str(out_path),
            "bytes": total,
            "resumed_from_bytes": resumed_from_bytes,
            "sha256": actual_sha,
            "sha256_verified": bool(expected_sha256),
            "execution_status": backend["execution_status"],
            "execution_mode": backend["execution_mode"],
            "notes": notes,
        }

    def download_verified(
        self,
        download_url: str,
        dest_dir: str | Path,
        *,
        filename: str | None = None,
        expected_sha256: str | None = None,
        max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
        workspace_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Backwards-compatible alias for :meth:`download_model_asset`."""
        return self.download_model_asset(
            download_url,
            dest_dir,
            filename=filename,
            expected_sha256=expected_sha256,
            max_bytes=max_bytes,
            workspace_root=workspace_root,
        )


def download_model_asset(
    download_url: str,
    dest_dir: str | Path,
    *,
    filename: str | None = None,
    expected_sha256: str | None = None,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    workspace_root: str | Path | None = None,
    api_key: str | None = None,
    allow_loopback: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download or resume a CivitAI model asset with Range resume and SHA-256 verification."""
    return CivitAIAdapter(api_key=api_key, allow_loopback=allow_loopback).download_model_asset(
        download_url,
        dest_dir,
        filename=filename,
        expected_sha256=expected_sha256,
        max_bytes=max_bytes,
        workspace_root=workspace_root,
        force=force,
    )
