"""CivitAI REST v1 Catalog, Search & Verified Download Adapter (P1-1).

Honesty boundary:
    CivitAI serves Stable Diffusion / SDXL / Flux image checkpoints
    (``.safetensors`` / ``.ckpt``). ExyNova does NOT claim CivitAI checkpoints run
    on Exynos 1580 ENN NPU or Vulkan GPU without an explicit compiled/supported
    image backend; every catalog entry reports ``execution_status="download_and_inspect_only"``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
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


class CivitAIAdapter:
    """Legal, bounded, SHA-256 verified CivitAI catalog & checkpoint downloader."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = CIVITAI_API_BASE,
        timeout_s: float = 20.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("CIVITAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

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
        """Stream a model file safely to disk with byte-cap and SHA-256 verification."""
        parsed = urllib.parse.urlsplit(download_url)
        if parsed.scheme != "https" or not parsed.netloc.endswith("civitai.com"):
            raise CivitAIError(f"Refusing non-CivitAI HTTPS URL: {download_url!r}")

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

        req = urllib.request.Request(download_url, headers=self._headers(), method="GET")
        hasher = hashlib.sha256()
        total = 0
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout_s, 60.0)) as resp:
                cl_raw = resp.headers.get("Content-Length")
                if cl_raw:
                    try:
                        if int(cl_raw) > max_bytes:
                            raise CivitAIError(f"Content-Length {cl_raw} exceeds limit {max_bytes}")
                    except ValueError:
                        pass
                with tmp_path.open("wb") as handle:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise CivitAIError(f"Download exceeded byte limit ({total} > {max_bytes})")
                        handle.write(chunk)
                        hasher.update(chunk)
            actual_sha = hasher.hexdigest().lower()
            if expected_sha256 and actual_sha != expected_sha256.strip().lower():
                raise CivitAIError(
                    f"SHA-256 mismatch for {out_name}: expected {expected_sha256}, got {actual_sha}"
                )
            tmp_path.replace(out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        return {
            "ok": True,
            "path": str(out_path),
            "bytes": total,
            "sha256": actual_sha,
            "sha256_verified": bool(expected_sha256),
            "execution_status": "download_and_inspect_only",
        }
