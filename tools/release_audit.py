"""ExyNova Phase 13 automated Release Engineering audit (zero-GPL, hygiene & SSOT)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_SSOT_FILES: tuple[str, ...] = (
    "AGENTS.md",
    "PROJECT_STATE.md",
    "BENCHMARKS.md",
    "benchmarks/ssot_metrics.json",
    "ROADMAP.md",
    "LICENSE",
)

BANNED_TRACKED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\.(exyllm|nnc|apk|gguf|safetensors|keystore|dpapi)$", re.IGNORECASE),
    re.compile(r"(^|/)\.env(\.|$)", re.IGNORECASE),
    re.compile(r"secrets", re.IGNORECASE),
    re.compile(r"^local_artifacts/", re.IGNORECASE),
)

GPL_LICENSE_RE = re.compile(r"\b(A?GPL(?:-[0-9.]+)?|GNU GENERAL PUBLIC|GNU AFFERO)\b", re.IGNORECASE)
KNOWN_GPL_PKGS = {
    "gpl",
    "pygpl",
    "pyqt5",
    "pyqt6",
    "pyside2",
    "ffmpeg-python-gpl",
    "libx264",
    "libx265",
}


def _scan_manifest_licenses(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    manifest_candidates = [
        root / "pyproject.toml",
        root / "requirements.txt",
        root / "requirements-dev.txt",
        root / "harness" / "rust" / "Cargo.toml",
        root / "apps" / "node_bridge" / "package.json",
    ]
    for path in manifest_candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = str(path.relative_to(root)).replace("\\", "/")
        if path.name == "package.json":
            try:
                pkg = json.loads(text)
            except json.JSONDecodeError:
                pkg = {}
            lic = str(pkg.get("license", ""))
            if GPL_LICENSE_RE.search(lic):
                violations.append({"file": rel, "issue": f"GPL license declaration: {lic}"})
            for sec in ("dependencies", "devDependencies", "optionalDependencies"):
                for dep in (pkg.get(sec) or {}).keys():
                    if dep.lower() in KNOWN_GPL_PKGS or "gpl" in dep.lower():
                        violations.append({"file": rel, "issue": f"Forbidden GPL dependency: {dep}"})
        else:
            for lineno, line in enumerate(text.splitlines(), start=1):
                stripped = line.split("#", 1)[0].strip()
                if not stripped:
                    continue
                if GPL_LICENSE_RE.search(stripped):
                    violations.append({"file": f"{rel}:{lineno}", "issue": f"GPL reference in manifest: {stripped}"})
                pkg_token = re.split(r"[=<>!~\s;\"'\[]+", stripped)[0].lower()
                if pkg_token in KNOWN_GPL_PKGS:
                    violations.append({"file": f"{rel}:{lineno}", "issue": f"Forbidden GPL package: {pkg_token}"})
    return violations


def _scan_tracked_files(root: Path) -> tuple[list[str], str]:
    banned: list[str] = []
    mode = "filesystem"
    git_dir = root / ".git"
    if git_dir.exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            mode = "git_ls_files"
            files = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        else:
            files = [str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file()]
    else:
        files = [str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file()]

    for rel in files:
        norm = rel.replace("\\", "/")
        if norm.startswith(".git/") or "/__pycache__/" in norm:
            continue
        if any(pat.search(norm) for pat in BANNED_TRACKED_PATTERNS):
            banned.append(norm)
    return banned, mode


def run_audit(root: Path | str = ROOT) -> dict[str, Any]:
    """Audit license compliance, SSOT file presence, and tracked secret/binary hygiene."""
    root_path = Path(root).resolve()
    missing_ssot = [rel for rel in REQUIRED_SSOT_FILES if not (root_path / rel).is_file()]
    gpl_violations = _scan_manifest_licenses(root_path)
    banned_tracked, scan_mode = _scan_tracked_files(root_path)

    ok = (not missing_ssot) and (not gpl_violations) and (not banned_tracked)
    return {
        "ok": ok,
        "root": str(root_path),
        "scan_mode": scan_mode,
        "required_ssot_checked": len(REQUIRED_SSOT_FILES),
        "missing_ssot": missing_ssot,
        "gpl_violations": gpl_violations,
        "banned_tracked": banned_tracked,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ExyNova Phase 13 release audit")
    parser.add_argument("--root", default=str(ROOT), help="Workspace root to audit")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)

    report = run_audit(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"Release audit: {status} ({report['scan_mode']})")
        if report["missing_ssot"]:
            print("  Missing SSOT:", ", ".join(report["missing_ssot"]))
        if report["gpl_violations"]:
            print("  GPL violations:", report["gpl_violations"])
        if report["banned_tracked"]:
            print("  Banned files:", ", ".join(report["banned_tracked"]))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
