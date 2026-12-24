"""Repository-wide audit for the final handoff.

Checks:

1. every Python source under ``src``/``tests``/``scripts``/``baseline`` compiles;
2. every YAML and JSON file in the repository parses;
3. relative Markdown links resolve to existing files;
4. the dataset manifest's voxel paths resolve relative to the repository root;
5. tracked text files contain no machine-specific absolute paths;
6. ``git diff --check`` is clean, and the staging area is reported.

The script never stages, commits, or modifies anything. Exit status is 1 when
a hard check fails; the staging-area finding is reported as a warning because
staging is a user decision, not an automatic repair.

Usage:
    python baseline/scripts/repo_audit.py --out outputs/audit/repo_audit
"""
from __future__ import annotations

import argparse
import compileall
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import REPO_ROOT

SKIP_DIRS = {".git", ".mamba", "__pycache__", "node_modules", ".ruff_cache", ".pytest_cache"}
ABS_PATH_PATTERNS = (
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"/mnt/[a-z]/Users/"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
)
MD_LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _git(*args: str) -> tuple[int, str]:
    proc = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _iter_files(suffixes: tuple[str, ...], skip: set[str] | None = None) -> list[Path]:
    skip = skip if skip is not None else SKIP_DIRS
    found: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in suffixes:
            found.append(path)
    return sorted(found)


def check_compile() -> dict:
    roots = ["src", "tests", "scripts", "baseline"]
    failures = []
    for root in roots:
        target = REPO_ROOT / root
        if not target.is_dir():
            continue
        ok = compileall.compile_dir(str(target), quiet=2, force=True)
        if not ok:
            failures.append(root)
    return {"name": "compile_python", "ok": not failures, "failures": failures}


def check_configs() -> dict:
    import yaml

    failures = []
    checked = 0
    for path in _iter_files((".yaml", ".yml", ".json")):
        checked += 1
        try:
            text = path.read_text(encoding="utf-8")
            if path.suffix.lower() == ".json":
                json.loads(text)
            else:
                yaml.safe_load(text)
        except Exception as exc:  # report any parse failure
            failures.append({"file": str(path.relative_to(REPO_ROOT)), "error": str(exc)})
    return {"name": "parse_configs", "ok": not failures, "checked": checked,
            "failures": failures}


def check_markdown_links() -> dict:
    failures = []
    checked = 0
    for path in _iter_files((".md",)):
        text = path.read_text(encoding="utf-8")
        for match in MD_LINK.finditer(text):
            target = match.group(2).strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:", "<")):
                continue
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            target = target.split("#", 1)[0]
            if not target:
                continue
            checked += 1
            if target.startswith("/"):
                resolved = REPO_ROOT / target.lstrip("/")
            else:
                resolved = (path.parent / target).resolve()
                if not resolved.exists():
                    resolved = (REPO_ROOT / target).resolve()
            if not resolved.exists():
                failures.append({"file": str(path.relative_to(REPO_ROOT)), "link": target})
    return {"name": "markdown_links", "ok": not failures, "checked": checked,
            "failures": failures}


def check_manifest_paths() -> dict:
    import pandas as pd

    manifest_path = REPO_ROOT / "data/manifest.parquet"
    if not manifest_path.is_file():
        return {"name": "manifest_voxel_paths", "ok": False,
                "failures": [{"error": "data/manifest.parquet missing"}]}
    manifest = pd.read_parquet(manifest_path)
    failures = []
    for row in manifest.itertuples(index=False):
        candidate = Path(str(row.voxel_path))
        resolved = candidate if candidate.is_absolute() else REPO_ROOT / candidate
        if not resolved.exists():
            failures.append({"cell_id": int(row.cell_id), "voxel_path": str(row.voxel_path)})
    return {"name": "manifest_voxel_paths", "ok": not failures,
            "checked": len(manifest), "failures": failures}


def check_absolute_paths() -> dict:
    code, tracked = _git("ls-files")
    if code != 0:
        return {"name": "no_machine_absolute_paths", "ok": False,
                "failures": [{"error": "git ls-files failed", "detail": tracked}]}
    failures = []
    checked = 0
    for name in tracked.splitlines():
        path = REPO_ROOT / name
        if not path.is_file():
            continue
        if path.suffix.lower() in {".npy", ".npz", ".h5", ".hdf5", ".pt", ".pth",
                                   ".png", ".jpg", ".jpeg", ".pdf", ".parquet"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        checked += 1
        for number, line in enumerate(text.splitlines(), start=1):
            for pattern in ABS_PATH_PATTERNS:
                if pattern.search(line):
                    failures.append({"file": name, "line": number, "text": line.strip()[:160]})
                    break
    return {"name": "no_machine_absolute_paths", "ok": not failures, "checked": checked,
            "failures": failures}


def check_git_state() -> dict:
    diff_code, diff_out = _git("diff", "--check")
    _staged_code, staged_out = _git("diff", "--cached", "--name-only")
    status_code, status_out = _git("status", "--porcelain")
    staged = [line for line in staged_out.splitlines() if line.strip()]
    status_lines = status_out.splitlines()
    return {
        "name": "git_state",
        "ok": diff_code == 0 and status_code == 0,
        "diff_check_clean": diff_code == 0,
        "diff_check_output": diff_out[:2000],
        "staged_files": staged,
        "staged_warning": (None if not staged else
                            "files are staged; staging requires an explicit user instruction"),
        "status_entries": len(status_lines),
        "status_head": status_lines[:40],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/audit/repo_audit",
                        help="output prefix (.md/.json)")
    args = parser.parse_args()

    checks = [
        check_compile(),
        check_configs(),
        check_markdown_links(),
        check_manifest_paths(),
        check_absolute_paths(),
        check_git_state(),
    ]
    failed = [c["name"] for c in checks if not c["ok"]]
    payload = {"ok": not failed, "failed_checks": failed, "checks": checks}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2, default=str) + "\n",
                                             encoding="utf-8")

    lines = ["# Repository audit", "",
             f"Overall: **{'PASS' if payload['ok'] else 'FAIL'}**", ""]
    for check in checks:
        status = "PASS" if check["ok"] else "FAIL"
        detail = ""
        if check["name"] == "git_state":
            staged = check.get("staged_files") or []
            detail = (f" (staged: {len(staged)})" if staged else " (nothing staged)")
            if staged:
                detail += f" -- {check['staged_warning']}"
        lines.append(f"- `{check['name']}`: **{status}**{detail}")
        for failure in check.get("failures", [])[:20]:
            lines.append(f"  - {failure}")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
