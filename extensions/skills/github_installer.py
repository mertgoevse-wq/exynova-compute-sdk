"""Safe HTTPS GitHub SKILL.md importer with strict path containment and size bounds."""

from __future__ import annotations

import hashlib
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from contracts.v1 import check_workspace_path_safe

from .loader import DEFAULT_WORKSPACE_ROOT, SkillParseError, parse_skill_markdown

DEFAULT_MAX_SKILL_BYTES = 262_144
_SLUG_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})
_ALLOWED_RAW_HOSTS = frozenset({"raw.githubusercontent.com"})


class SkillInstallError(ValueError):
    """Raised when a GitHub skill import fails validation, safety checks, or download bounds."""


class _SafeRawRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow redirects only across HTTPS raw.githubusercontent.com / github.com."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urllib.parse.urlparse(newurl)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host not in (_ALLOWED_RAW_HOSTS | _ALLOWED_GITHUB_HOSTS):
            raise SkillInstallError(f"Blocked unsafe redirect target: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_segment(segment: str, label: str) -> str:
    clean = segment.strip()
    if not clean or clean in (".", ".."):
        raise SkillInstallError(f"Invalid {label}: {segment!r}")
    if "\x00" in clean or "/" in clean or "\\" in clean:
        raise SkillInstallError(f"Unsafe characters in {label}: {segment!r}")
    if not _SLUG_SEGMENT_RE.fullmatch(clean):
        raise SkillInstallError(f"Disallowed characters in {label}: {segment!r}")
    return clean


def _validate_subpath(skill_subpath: str) -> list[str]:
    if not skill_subpath:
        return []
    raw = str(skill_subpath)
    if "\x00" in raw or "\\" in raw or ":" in raw:
        raise SkillInstallError(f"Unsafe skill_subpath blocked: {skill_subpath!r}")
    if raw.startswith("/") or "%" in raw:
        raise SkillInstallError(f"Leading slash or percent-encoding blocked in skill_subpath: {skill_subpath!r}")

    segments = [seg for seg in raw.split("/") if seg != ""]
    if any(seg in (".", "..") for seg in segments):
        raise SkillInstallError(f"Path traversal segment blocked in skill_subpath: {skill_subpath!r}")

    validated = [_validate_segment(seg, "skill_subpath segment") for seg in segments]
    if validated and validated[-1].lower() == "skill.md":
        validated.pop()
    return validated


def _parse_github_source(
    repo_url_or_slug: str,
    skill_subpath: str,
    ref: str | None,
) -> tuple[str, str, str | None, list[str]]:
    raw = (repo_url_or_slug or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise SkillInstallError(f"Invalid GitHub repository reference: {repo_url_or_slug!r}")

    extra_subpath = _validate_subpath(skill_subpath)

    if "://" in raw:
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme != "https":
            raise SkillInstallError(f"Only HTTPS GitHub URLs are allowed, got {parsed.scheme!r}")
        if parsed.username or parsed.password or parsed.port is not None:
            raise SkillInstallError("Credentials or custom ports in GitHub URL are not allowed")
        if parsed.query or parsed.fragment:
            raise SkillInstallError("Query parameters or fragments in GitHub URL are not allowed")

        host = (parsed.hostname or "").lower()
        if host not in (_ALLOWED_GITHUB_HOSTS | _ALLOWED_RAW_HOSTS):
            raise SkillInstallError(f"Unsupported GitHub host: {host!r}")

        parts = [p for p in parsed.path.split("/") if p != ""]
        if any(p in (".", "..") or "%" in p for p in parts):
            raise SkillInstallError(f"Path traversal blocked in GitHub URL: {raw!r}")
        if len(parts) < 2:
            raise SkillInstallError(f"GitHub URL must include owner/repo: {raw!r}")

        owner = _validate_segment(parts[0], "owner")
        repo_name = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
        repo = _validate_segment(repo_name, "repo")
        url_ref: str | None = _validate_segment(ref, "ref") if ref else None
        url_subpath: list[str] = []

        if host in _ALLOWED_RAW_HOSTS:
            if len(parts) < 4:
                raise SkillInstallError(f"Raw GitHub URL must include branch and file path: {raw!r}")
            url_ref = _validate_segment(parts[2], "ref")
            url_subpath = [_validate_segment(seg, "url subpath") for seg in parts[3:]]
            if url_subpath and url_subpath[-1].lower() == "skill.md":
                url_subpath.pop()
        elif len(parts) > 2:
            if parts[2] not in ("tree", "blob") or len(parts) < 4:
                raise SkillInstallError(f"Unsupported GitHub URL path structure: {raw!r}")
            url_ref = _validate_segment(parts[3], "ref")
            url_subpath = [_validate_segment(seg, "url subpath") for seg in parts[4:]]
            if url_subpath and url_subpath[-1].lower() == "skill.md":
                url_subpath.pop()

        combined_subpath = url_subpath + extra_subpath
        return owner, repo, url_ref, combined_subpath

    if ":" in raw or raw.startswith("/") or "%" in raw:
        raise SkillInstallError(f"Invalid repository slug: {repo_url_or_slug!r}")

    parts = raw.split("/")
    if len(parts) != 2:
        raise SkillInstallError(f"Repository slug must be 'owner/repo', got {repo_url_or_slug!r}")
    owner = _validate_segment(parts[0], "owner")
    repo_name = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
    repo = _validate_segment(repo_name, "repo")
    clean_ref = _validate_segment(ref, "ref") if ref else None
    return owner, repo, clean_ref, extra_subpath


def _default_https_fetch(url: str, max_bytes: int, timeout_s: float = 15.0) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _ALLOWED_RAW_HOSTS:
        raise SkillInstallError(f"Refusing non-raw-GitHub URL: {url!r}")

    opener = urllib.request.build_opener(_SafeRawRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ExyNova-Skill-Installer/1.0",
            "Accept": "text/markdown, text/plain;q=0.9",
        },
        method="GET",
    )
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            final_url = resp.geturl()
            final_parsed = urllib.parse.urlparse(final_url)
            if final_parsed.scheme != "https" or (final_parsed.hostname or "").lower() not in _ALLOWED_RAW_HOSTS:
                raise SkillInstallError(f"Blocked unexpected final URL: {final_url!r}")

            content_length = resp.headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        raise SkillInstallError(
                            f"Remote SKILL.md exceeds max_bytes ({content_length} > {max_bytes})"
                        )
                except ValueError:
                    pass

            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise SkillInstallError(f"Downloaded SKILL.md exceeds max_bytes ({max_bytes})")
            return data
    except urllib.error.HTTPError as exc:
        raise SkillInstallError(f"GitHub HTTP {exc.code} fetching {url}") from exc
    except urllib.error.URLError as exc:
        raise SkillInstallError(f"Network error fetching {url}: {exc.reason}") from exc


def install_skill_from_github(
    repo_url_or_slug: str,
    skill_subpath: str = "",
    dest_root: str | Path | None = None,
    max_bytes: int = DEFAULT_MAX_SKILL_BYTES,
    ref: str | None = None,
    fetcher: Callable[[str, int], bytes] | None = None,
) -> dict[str, Any]:
    """Safely fetch and install a SKILL.md file from GitHub without executing any scripts."""
    if max_bytes <= 0:
        raise SkillInstallError(f"max_bytes must be positive, got {max_bytes}")

    owner, repo, resolved_ref, subpath_segments = _parse_github_source(
        repo_url_or_slug=repo_url_or_slug,
        skill_subpath=skill_subpath,
        ref=ref,
    )

    skill_slug = _validate_segment(subpath_segments[-1] if subpath_segments else repo, "skill slug")
    root_path = (
        Path(dest_root)
        if dest_root is not None
        else DEFAULT_WORKSPACE_ROOT / ".exynova" / "skills"
    )
    root_path.mkdir(parents=True, exist_ok=True)

    target_dir_rel = Path(skill_slug)
    target_file_rel = target_dir_rel / "SKILL.md"

    dir_safe, resolved_dir = check_workspace_path_safe(root_path, target_dir_rel)
    if not dir_safe:
        raise SkillInstallError(f"Unsafe destination directory blocked: {resolved_dir}")
    file_safe, resolved_file = check_workspace_path_safe(root_path, target_file_rel)
    if not file_safe:
        raise SkillInstallError(f"Unsafe destination file blocked: {resolved_file}")

    target_dir = Path(resolved_dir)
    target_file = Path(resolved_file)
    if target_dir.is_symlink() or target_file.is_symlink():
        raise SkillInstallError("Refusing to write into symlinked skill destination")

    subpath_prefix = "/".join(subpath_segments) + "/" if subpath_segments else ""
    candidate_refs = [resolved_ref] if resolved_ref else ["main", "master"]
    fetch_fn = fetcher or _default_https_fetch

    raw_bytes: bytes | None = None
    source_url = ""
    last_error: Exception | None = None

    for candidate_ref in candidate_refs:
        source_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{candidate_ref}/{subpath_prefix}SKILL.md"
        try:
            raw_bytes = fetch_fn(source_url, max_bytes)
            break
        except SkillInstallError as exc:
            last_error = exc
            if resolved_ref is not None:
                raise

    if raw_bytes is None:
        raise SkillInstallError(str(last_error or "Failed to fetch SKILL.md from GitHub"))

    if len(raw_bytes) > max_bytes:
        raise SkillInstallError(f"SKILL.md size {len(raw_bytes)} exceeds max_bytes={max_bytes}")

    try:
        markdown_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillInstallError("Downloaded SKILL.md is not valid UTF-8") from exc

    try:
        parsed_skill = parse_skill_markdown(
            markdown_text,
            path=target_file,
            source="github",
            slug=skill_slug,
        )
    except SkillParseError as exc:
        raise SkillInstallError(f"Invalid SKILL.md frontmatter: {exc}") from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    with open(target_file, "wb") as handle:
        handle.write(raw_bytes)
        handle.flush()
        os.fsync(handle.fileno())

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "slug": parsed_skill.slug,
        "name": parsed_skill.name,
        "description": parsed_skill.description,
        "triggers": list(parsed_skill.triggers),
        "source_url": source_url,
        "installed_path": str(target_file),
        "bytes_written": len(raw_bytes),
        "sha256": digest,
        "scripts_executed": False,
    }
