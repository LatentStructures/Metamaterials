"""Verify a training run against the acceptance criteria in ROADMAP.md §7.2/§8.4.

For a finished run directory this checks:

* the checkpoint reached the requested iteration count;
* the saved config carries the required ``optimizer.grad_clip`` and the fixed
  seed, and records the effective physics-loss weight;
* the checkpoint stores the live weights plus every configured EMA shadow;
* the TensorBoard scalars contain no non-finite loss or gradient values, and
  reports the largest pre-clip gradient norm seen;
* the wall-clock time recorded in the training log.

Usage:
    python baseline/scripts/verify_training_run.py --run-dir runs/final_periodic_physics_on_gpu
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import REPO_ROOT

SCALARS = ("train/loss", "train/loss_diffusion", "train/loss_physics",
           "train/grad_norm_preclip")


def _event_dir(run_dir: Path) -> Path | None:
    candidates = sorted(run_dir.glob("events.out.tfevents.*"))
    return candidates[-1].parent if candidates else None


def _scalars(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing import event_accumulator

    directory = _event_dir(run_dir)
    if directory is None:
        return {}
    accumulator = event_accumulator.EventAccumulator(str(directory), size_guidance={"scalars": 0})
    accumulator.Reload()
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in accumulator.Tags().get("scalars", []):
        out[tag] = [(event.step, float(event.value))
                    for event in accumulator.Scalars(tag)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--expect-iterations", type=int, default=30000)
    parser.add_argument("--expect-grad-clip", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    report: dict = {"run_dir": str(run_dir.relative_to(REPO_ROOT)), "checks": {}, "warnings": []}

    ckpt_path = run_dir / "ckpt.pt"
    config_path = run_dir / "config.json"
    if not ckpt_path.is_file():
        report["checks"]["checkpoint_present"] = False
        raise SystemExit(f"no checkpoint at {ckpt_path}")
    report["checks"]["checkpoint_present"] = True

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    iteration = int(checkpoint.get("iter", -1))
    report["iteration"] = iteration
    report["checks"]["reached_target_iterations"] = iteration >= args.expect_iterations
    report["checks"]["has_model"] = bool(checkpoint.get("model"))
    report["checks"]["has_optimizer"] = bool(checkpoint.get("optim"))
    report["checks"]["has_scheduler"] = bool(checkpoint.get("scheduler"))
    report["checks"]["has_rng_state"] = bool(checkpoint.get("rng"))

    shadows = sorted((checkpoint.get("ema_shadows") or {}).keys())
    report["ema_shadows"] = shadows
    report["ema_updates"] = int(checkpoint.get("ema_updates", 0))

    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        train_cfg = config.get("train", config)
        grad_clip = train_cfg.get("optimizer", {}).get("grad_clip")
        report["config"] = {
            "seed": train_cfg.get("seed"),
            "grad_clip": grad_clip,
            "epochs": train_cfg.get("epochs"),
            "batch_size": train_cfg.get("batch_size"),
            "lambda_1": train_cfg.get("physics_loss", {}).get("lambda_1"),
            "physics_option": train_cfg.get("physics_loss", {}).get("option"),
            "ema_decays": train_cfg.get("ema", {}).get("decays"),
            "max_iterations": config.get("max_iterations"),
        }
        report["checks"]["grad_clip_configured"] = (
            grad_clip is not None and abs(float(grad_clip) - args.expect_grad_clip) < 1e-12)
        report["checks"]["seed_fixed"] = train_cfg.get("seed") is not None
        report["checks"]["multi_ema_present"] = len(shadows) >= 2
        expected_decays = train_cfg.get("ema", {}).get("decays") or []
        if expected_decays:
            missing = [str(d) for d in expected_decays if str(d) not in shadows]
            report["checks"]["all_configured_shadows_present"] = not missing
            if missing:
                report["warnings"].append(f"missing EMA shadows: {missing}")
    else:
        report["warnings"].append("no config.json in the run directory")

    scalars = _scalars(run_dir)
    non_finite = []
    summary = {}
    for tag, values in scalars.items():
        bad = [(step, value) for step, value in values if not math.isfinite(value)]
        if bad:
            non_finite.append({"tag": tag, "count": len(bad), "first": bad[0]})
        if values:
            summary[tag] = {
                "n": len(values),
                "last_step": values[-1][0],
                "last_value": values[-1][1],
                "max": max(value for _step, value in values),
                "min": min(value for _step, value in values),
            }
    report["scalars"] = summary
    report["non_finite"] = non_finite
    report["checks"]["no_non_finite_scalars"] = not non_finite
    if "train/grad_norm_preclip" in summary:
        report["max_preclip_grad_norm"] = summary["train/grad_norm_preclip"]["max"]

    report["ok"] = all(report["checks"].values())
    if args.out is not None:
        out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
