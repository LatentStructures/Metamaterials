"""Create a checksummed inventory of the local baseline evidence pack."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _artifact_paths() -> list[Path]:
    fixed = [
        "README.md",
        "ROADMAP.md",
        "PROJECT.md",
        "docs/PROJECT_REFERENCE.md",
        "RUN-BASE.md",
        "REPRODUCIBILITY.md",
        "environment.yml",
        "environment-linux-64.lock",
        "configs/model_baseline.yaml",
        "configs/train_baseline.yaml",
        "configs/train_baseline_v1f.yaml",
        "configs/evaluate.yaml",
        "data/manifest.parquet",
        "data/v1f/manifest.parquet",
        "data/targets_test_50.csv",
        "data/targets_synthetic.csv",
        "outputs/README.md",
        "outputs/final_acceptance/summary.md",
        "outputs/final_acceptance/summary.json",
        "outputs/final_acceptance_v1f/summary.md",
        "outputs/final_acceptance_v1f/summary.json",
        "outputs/final_acceptance_v1f/errorbar_k5/summary.md",
        "outputs/final_acceptance_v1f/errorbar_k5/summary.json",
    ]
    paths = {ROOT / name for name in fixed}
    for pattern in (
        "data/dataset_*.h5",
        "data/v1f/dataset_*.h5",
        "runs/final_periodic_physics_on_gpu/*",
        "runs/final_periodic_physics_off/*",
        "runs/final_v1f_physics_on/*",
        "runs/final_v1f_physics_off/*",
        "runs/seed1_v1f_physics_on/*",
        "runs/seed1_v1f_physics_off/*",
        "outputs/final_acceptance/**/*",
        "outputs/final_acceptance_v1f/**/*",
        "outputs/ema_validation*/**/*",
    ):
        paths.update(ROOT.glob(pattern))
    return sorted(path for path in paths if path.is_file())


def _required_missing() -> list[str]:
    required = [
        "data/dataset_train.h5",
        "data/v1f/dataset_train.h5",
        "runs/final_periodic_physics_on_gpu/ckpt.pt",
        "runs/final_periodic_physics_off/ckpt.pt",
        "runs/final_v1f_physics_on/ckpt.pt",
        "runs/final_v1f_physics_off/ckpt.pt",
        "outputs/final_acceptance/summary.json",
        "outputs/final_acceptance_v1f/summary.json",
    ]
    return [name for name in required if not (ROOT / name).is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="baseline_artifact_manifest.json",
        help="output path relative to repository root (default: %(default)s)",
    )
    args = parser.parse_args()

    missing = _required_missing()
    if missing:
        parser.error("required evidence artifacts are missing: " + ", ".join(missing))

    artifacts = []
    for path in _artifact_paths():
        artifacts.append({
            "path": path.relative_to(ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        })

    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None

    status = _git("status", "--porcelain") or ""
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "repository_revision": _git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(status),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch_version,
        "artifacts": artifacts,
    }

    output = (ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"wrote {len(artifacts)} artifact entries to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
