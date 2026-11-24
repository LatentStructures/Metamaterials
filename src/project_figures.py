"""Generate publication-style figures from the recorded baseline artifacts.

Run from the repository root with:
    .mamba/envs/metamaterials/bin/python -m src.project_figures

This script only reads existing datasets, TensorBoard logs, evaluation CSVs,
voxel grids, and STL exports. It does not train models or run FEA.
"""
# The scientific labels intentionally use Greek symbols and the multiplication
# sign; these are part of the domain notation in the rendered figures.
# ruff: noqa: RUF001
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "project_baseline"
SOURCE = OUT / "source_data"
LOG = logging.getLogger("project_figures")

COLORS = {
    "V1 · physics on": "#D55E00",
    "V1 · physics off": "#0072B2",
    "V1f · physics on": "#CC79A7",
    "V1f · physics off": "#009E73",
    "cubic_strut": "#0072B2",
    "octet_truss": "#D55E00",
    "gyroid": "#009E73",
    "physics on": "#D55E00",
    "physics off": "#0072B2",
}

EVALS = {
    ("V1", "physics on", "held-out"): "outputs/final_acceptance/evaluate_periodic_physics_on",
    ("V1", "physics off", "held-out"): "outputs/final_acceptance/evaluate_periodic_physics_off",
    ("V1", "physics on", "off-manifold"): "outputs/final_acceptance/evaluate_periodic_physics_on_synthetic",
    ("V1", "physics off", "off-manifold"): "outputs/final_acceptance/evaluate_periodic_physics_off_synthetic",
    ("V1f", "physics on", "held-out"): "outputs/final_acceptance_v1f/evaluate_v1f_physics_on",
    ("V1f", "physics off", "held-out"): "outputs/final_acceptance_v1f/evaluate_v1f_physics_off",
    ("V1f", "physics on", "off-manifold"): "outputs/final_acceptance_v1f/evaluate_v1f_physics_on_synthetic",
    ("V1f", "physics off", "off-manifold"): "outputs/final_acceptance_v1f/evaluate_v1f_physics_off_synthetic",
}

PROPERTIES = {
    "E": ("target_E", "E_eff", "Young's modulus E/Eₛ"),
    "ρ": ("target_rho", "achieved_rho", "Relative density ρ*"),
    "ν": ("target_nu", "nu_eff", "Poisson ratio ν"),
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "grid.linewidth": 0.6,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_plot(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def wilson(successes: int, total: int, z: float = 1.959963984540054
           ) -> tuple[float, float]:
    if total <= 0:
        return (np.nan, np.nan)
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / den
    half = z * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def load_eval(key: tuple[str, str, str]) -> tuple[pd.DataFrame, dict]:
    base = ROOT / EVALS[key]
    return pd.read_csv(base / "per_sample.csv"), json.loads((base / "report.json").read_text())


def summarize(df: pd.DataFrame) -> dict:
    valid_col = df["valid"].astype(str).str.lower().isin(("true", "1", "yes"))
    good = df.loc[valid_col]
    res: dict[str, float | int] = {"n": len(df), "n_valid": int(valid_col.sum())}
    res["validity"] = float(valid_col.mean()) if len(df) else np.nan
    for name, (target, achieved, _label) in PROPERTIES.items():
        truth = good[target].to_numpy(dtype=float)
        pred = good[achieved].to_numpy(dtype=float)
        err = np.abs(pred - truth)
        res[f"mare_{name}"] = float(np.mean(err / np.maximum(np.abs(truth), 1e-12)) * 100.0)
        denom = float(np.sum((truth - truth.mean()) ** 2))
        res[f"r2_{name}"] = float(1.0 - np.sum((pred - truth) ** 2) / denom) if denom else np.nan
    return res


def figure_workflow() -> None:
    fig, ax = plt.subplots(figsize=(13.0, 5.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str,
            color: str, fs: float = 8.2) -> tuple[float, float, float, float]:
        from matplotlib.patches import FancyBboxPatch
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                               facecolor=color, edgecolor="#425466", linewidth=1.0)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=9.2, weight="bold", color="#14212b")
        ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center",
                fontsize=fs, color="#263746", linespacing=1.25)
        return x, y, w, h

    def arrow(a: tuple[float, float, float, float], b: tuple[float, float, float, float],
              label: str | None = None, rad: float = 0.0) -> None:
        from matplotlib.patches import FancyArrowPatch
        start = (a[0] + a[2], a[1] + a[3] / 2)
        end = (b[0], b[1] + b[3] / 2)
        patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                connectionstyle=f"arc3,rad={rad}", linewidth=1.25,
                                color="#425466")
        ax.add_patch(patch)
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.15,
                    label, fontsize=7.3, ha="center", color="#425466")

    geometry = box(.25, 3.52, 1.72, 1.14, "Geometry design", "3 families\nparameters + density", "#E8F1F8")
    voxels = box(2.25, 3.52, 1.62, 1.14, "Voxelize", "periodic 32³\nbinary cell", "#E8F1F8")
    fea = box(4.14, 3.52, 1.72, 1.14, "Homogenize", "FEniCSx periodic\nlinear elasticity", "#E8F1F8")
    data = box(6.14, 3.52, 1.65, 1.14, "Labeled data", "HDF5 + manifest\nE, ρ*, ν, C", "#E8F1F8")
    train = box(8.12, 3.52, 1.82, 1.14, "Train model", "conditional 3D U-Net\nDDPM + Option B", "#FCEBDD")
    target = box(.25, .75, 1.72, 1.14, "Target", "requested E, ρ*, ν", "#F0EBF7")
    sample = box(4.14, .75, 1.72, 1.14, "Generate candidates", "conditional DDIM\n50–100 steps", "#F0EBF7")
    filter_box = box(6.14, .75, 1.65, 1.14, "Validity checks", "periodic connectivity\nwall + overhang", "#E8F5EE")
    verify = box(8.12, .75, 1.82, 1.14, "Verify with FEA", "re-homogenize\nmeasure target error", "#E8F5EE")
    result = box(10.25, .75, 2.30, 1.14, "Results + export", "metrics, plots, report\nvalid candidates → STL", "#E8F5EE")
    for a, b in ((geometry, voxels), (voxels, fea), (fea, data), (data, train)):
        arrow(a, b)
    arrow(train, sample, rad=.25)
    arrow(target, sample, "conditioning")
    arrow(sample, filter_box)
    arrow(filter_box, verify)
    arrow(verify, result)
    ax.text(.25, 5.02, "Dataset generation and inverse-design verification", fontsize=13,
            weight="bold", color="#14212b")
    ax.text(.25, .20,
            "Recorded baseline: V1/V1f corrected-proxy runs, physics-on and λ₁=0 control. "
            "All displayed properties are verified by FEA.", fontsize=8, color="#425466")
    fig.savefig(OUT / "fig01_pipeline.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig01_pipeline.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig01_pipeline.svg", bbox_inches="tight")
    plt.close(fig)


def figure_results() -> pd.DataFrame:
    labels = ["V1 · physics on", "V1 · physics off", "V1f · physics on", "V1f · physics off"]
    colors = [COLORS[x] for x in labels]
    splits = ["held-out", "off-manifold"]
    summary_rows = []
    for dataset in ("V1", "V1f"):
        for arm in ("physics on", "physics off"):
            for split in splits:
                df, _ = load_eval((dataset, arm, split))
                stats = summarize(df)
                summary_rows.append({"dataset": dataset, "arm": arm, "split": split, **stats})
    summary = pd.DataFrame(summary_rows)
    SOURCE.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SOURCE / "matched_run_metrics.csv", index=False)

    fig, axes = plt.subplots(3, 2, figsize=(13.2, 9.2))
    fig.suptitle("Corrected-proxy evaluation: matched physics-on and physics-off runs", y=.995,
                 weight="bold")
    offsets = np.linspace(-.27, .27, 4)
    for col, split in enumerate(splits):
        sdf = summary[summary["split"] == split].set_index(["dataset", "arm"])
        ax = axes[0, col]
        for i, ((dataset, arm), color, _dx) in enumerate(zip(
                [("V1", "physics on"), ("V1", "physics off"),
                 ("V1f", "physics on"), ("V1f", "physics off")], colors, offsets,
                strict=True)):
            r = sdf.loc[(dataset, arm)]
            n, k = int(r["n"]), int(r["n_valid"])
            low, high = wilson(k, n)
            ax.errorbar(i, r["validity"] * 100,
                        yerr=[[((r["validity"] - low) * 100)], [((high - r["validity"]) * 100)]],
                        fmt="o", color=color, capsize=3, markersize=6, linewidth=1.4)
            ax.annotate(f"{k}/{n}", (i, r["validity"] * 100), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=7, color=color)
        ax.axhline(90, color="#555555", linestyle="--", linewidth=1, label="90% target")
        ax.set_ylim(55, 108)
        ax.set_xticks(range(4), ["V1 on", "V1 off", "V1f on", "V1f off"])
        ax.set_ylabel("Valid candidates (%)")
        ax.set_title("Held-out targets (n=50)" if split == "held-out" else "Off-manifold targets (n=108)")
        ax.legend(frameon=False, loc="lower right")

        for row, metric, ylabel in ((1, "r2", "R² (valid samples)"),
                                    (2, "mare", "Mean absolute relative error (%)")):
            ax = axes[row, col]
            xx = np.arange(3)
            for (dataset, arm), label, color, dx in zip(
                    [("V1", "physics on"), ("V1", "physics off"),
                     ("V1f", "physics on"), ("V1f", "physics off")], labels,
                    colors, offsets, strict=True):
                r = sdf.loc[(dataset, arm)]
                values = [r[f"{metric}_{p}"] for p in ("E", "ρ", "ν")]
                ax.scatter(xx + dx, values, s=32, color=color, label=label,
                           edgecolor="white", linewidth=.45, zorder=3)
                ax.plot(xx + dx, values, color=color, alpha=.35, linewidth=.85)
            ax.set_xticks(xx, ["E", "ρ*", "ν"])
            ax.set_ylabel(ylabel)
            ax.set_title("Property reconstruction on valid samples")
            if metric == "r2":
                ax.axhline(.85, color="#555555", linestyle="--", linewidth=1, label="R² = 0.85 criterion")
                ax.set_ylim(-.05, 1.05)
            else:
                ax.axhline(15, color="#555555", linestyle="--", linewidth=1, label="15% criterion")
                ax.set_ylim(bottom=0)
    handles, legend_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncol=5, frameon=False, loc="lower center",
               bbox_to_anchor=(.5, -.005))
    fig.tight_layout(rect=(0, .035, 1, .975))
    save_plot(fig, "fig02_matched_results")
    return summary


def figure_parity() -> pd.DataFrame:
    arms = ("physics on", "physics off")
    splits = ("held-out", "off-manifold")
    loaded = {}
    source_rows = []
    for split in splits:
        for arm in arms:
            df, _ = load_eval(("V1f", arm, split))
            df["arm"] = arm
            df["split"] = split
            loaded[(split, arm)] = df
            source_rows.append(df)
    source = pd.concat(source_rows, ignore_index=True)
    keep = ["file", "target_E", "target_rho", "target_nu", "achieved_rho", "E_eff",
            "nu_eff", "valid", "reason", "arm", "split"]
    source[keep].to_csv(SOURCE / "parity_source_data_v1f.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.1))
    fig.suptitle("FEA-verified properties versus requested targets — corrected V1f", y=.995,
                 weight="bold")
    for r, split in enumerate(splits):
        allvals = []
        for arm in arms:
            df = loaded[(split, arm)]
            good = df["valid"].astype(str).str.lower().isin(("true", "1"))
            for _key, (target, achieved, _) in PROPERTIES.items():
                allvals.extend(df[target].to_numpy(dtype=float).tolist())
                allvals.extend(df[achieved].to_numpy(dtype=float).tolist())
        for c, (key, (target, achieved, label)) in enumerate(PROPERTIES.items()):
            ax = axes[r, c]
            values = []
            for arm in arms:
                df = loaded[(split, arm)]
                good = df["valid"].astype(str).str.lower().isin(("true", "1"))
                x = df[target].to_numpy(dtype=float)
                y = df[achieved].to_numpy(dtype=float)
                valid = good.to_numpy()
                color = COLORS[arm]
                ax.scatter(x[valid], y[valid], s=24, alpha=.78, color=color,
                           edgecolor="white", linewidth=.3, label=f"{arm} (valid)")
                if (~valid).any():
                    ax.scatter(x[~valid], y[~valid], s=48, marker="x", color=color,
                               linewidth=1.2, label=f"{arm} (invalid)")
                truth = x[valid]
                pred = y[valid]
                denom = np.sum((truth - truth.mean()) ** 2)
                r2 = 1.0 - np.sum((pred - truth) ** 2) / denom if denom else np.nan
                values.extend(x.tolist())
                values.extend(y.tolist())
                ax.text(.04, .96 if arm == arms[0] else .86,
                        f"{arm}: R²={r2:.3f}, n={int(valid.sum())}/{len(valid)}",
                        transform=ax.transAxes, va="top", fontsize=7, color=color)
            lo = min(values)
            hi = max(values)
            pad = .04 * max(hi - lo, 1e-6)
            lo, hi = lo - pad, hi + pad
            ax.plot([lo, hi], [lo, hi], color="#333333", linestyle="--", linewidth=1)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(f"Target {label}")
            ax.set_ylabel(f"FEA {label}")
            ax.set_title(f"{split.title()} — {key}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, -.005))
    fig.tight_layout(rect=(0, .045, 1, .96))
    save_plot(fig, "fig03_v1f_parity")
    return source


def figure_validity_density() -> pd.DataFrame:
    rows = []
    sets = (("held-out", "evaluate_v1f_physics_on", "evaluate_v1f_physics_off"),
            ("off-manifold", "evaluate_v1f_physics_on_synthetic",
             "evaluate_v1f_physics_off_synthetic"))
    for split, on_dir, off_dir in sets:
        for arm, dirname in (("physics on", on_dir), ("physics off", off_dir)):
            df = pd.read_csv(ROOT / "outputs/final_acceptance_v1f" / dirname / "per_sample.csv")
            valid = df["valid"].astype(str).str.lower().isin(("true", "1"))
            for band, mask in (("ρ* < 0.25", df["target_rho"] < .25),
                               ("ρ* ≥ 0.25", df["target_rho"] >= .25)):
                n = int(mask.sum())
                k = int((valid & mask).sum())
                low, high = wilson(k, n)
                rows.append({"split": split, "arm": arm, "density_band": band,
                             "n": n, "valid": k, "rate": k / n if n else np.nan,
                             "wilson_low": low, "wilson_high": high})
    table = pd.DataFrame(rows)
    table.to_csv(SOURCE / "validity_by_density_v1f.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    offsets = {"physics on": -.07, "physics off": .07}
    for ax, split in zip(axes, ("held-out", "off-manifold"), strict=True):
        sdf = table[table["split"] == split]
        for arm in ("physics on", "physics off"):
            color = COLORS[arm]
            for x, band in enumerate(("ρ* < 0.25", "ρ* ≥ 0.25")):
                row = sdf[(sdf["arm"] == arm) & (sdf["density_band"] == band)].iloc[0]
                if row["n"] == 0:
                    continue
                rate = row["rate"] * 100
                lo, hi = row["wilson_low"] * 100, row["wilson_high"] * 100
                xpos = x + offsets[arm]
                ax.errorbar(xpos, rate, yerr=[[rate - lo], [hi - rate]], fmt="o",
                            color=color, capsize=4, markersize=6, linewidth=1.4,
                            label=arm if x == 0 else None)
                ax.annotate(f"{int(row['valid'])}/{int(row['n'])}", (xpos, rate),
                            xytext=(0, 9), textcoords="offset points", ha="center",
                            fontsize=7, color=color)
        ax.axhline(90, color="#555555", linestyle="--", linewidth=1, label="90% target")
        ax.set_xticks([0, 1], ["ρ* < 0.25", "ρ* ≥ 0.25"])
        ax.set_xlim(-.4, 1.4)
        ax.set_ylim(0, 108)
        ax.set_title(f"{split.title()} targets")
        ax.set_ylabel("Validity (%)")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("V1f validity depends strongly on target density", weight="bold")
    fig.text(.5, .01, "Points show proportions; whiskers are 95% Wilson intervals; labels are valid/total.",
             ha="center", fontsize=8, color="#425466")
    fig.tight_layout(rect=(0, .055, 1, .93))
    save_plot(fig, "fig04_validity_by_density")
    return table


def manifest_coverage() -> pd.DataFrame:
    manifest = pd.read_parquet(ROOT / "data/v1f/manifest.parquet")
    train = manifest[manifest["split"] == "train"].copy()
    unique = train.drop_duplicates("grid_hash")
    keep = ["grid_hash", "family", "achieved_density", "E_eff", "nu_eff"]
    unique[keep].to_csv(SOURCE / "dataset_coverage_v1f_unique_train.csv", index=False)
    stats = train.groupby("family").agg(rows=("cell_id", "size"), unique_grids=("grid_hash", "nunique"))
    stats.to_csv(SOURCE / "dataset_unique_counts_v1f.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.15), gridspec_kw={"width_ratios": [1, 1, .9]})
    for family, group in unique.groupby("family"):
        color = COLORS.get(family, "#555555")
        axes[0].scatter(group["achieved_density"], group["E_eff"], s=15,
                        color=color, alpha=.72, label=family, edgecolor="none")
        axes[1].scatter(group["achieved_density"], group["nu_eff"], s=15,
                        color=color, alpha=.72, label=family, edgecolor="none")
    axes[0].set_xlabel("Achieved relative density ρ*")
    axes[0].set_ylabel("FEA effective modulus E/Eₛ")
    axes[0].set_title("Stiffness coverage")
    axes[1].set_xlabel("Achieved relative density ρ*")
    axes[1].set_ylabel("FEA Poisson ratio ν")
    axes[1].set_title("Poisson-ratio coverage")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=3,
               frameon=False)
    x = np.arange(len(stats))
    width = .34
    axes[2].bar(x - width / 2, stats["rows"], width, color="#AAB7C4", label="Rows")
    axes[2].bar(x + width / 2, stats["unique_grids"], width, color="#0072B2", label="Unique grids")
    for i, (_, row) in enumerate(stats.iterrows()):
        axes[2].text(i - width / 2, row["rows"] + 15, str(int(row["rows"])), ha="center", fontsize=7)
        axes[2].text(i + width / 2, row["unique_grids"] + 15,
                     str(int(row["unique_grids"])), ha="center", fontsize=7)
    axes[2].set_xticks(x, [n.replace("_", "\n") for n in stats.index])
    axes[2].set_ylabel("Training examples")
    axes[2].set_title("Rows vs. unique geometries")
    axes[2].legend(frameon=False, fontsize=7)
    fig.suptitle("V1f training-set coverage, counting each voxel geometry once", y=1.08,
                 weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .93))
    save_plot(fig, "fig05_dataset_coverage")
    return unique


def read_scalars(run_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    values: dict[str, list[tuple[int, float]]] = {}
    for path in sorted(run_dir.glob("events.out.tfevents.*")):
        acc = EventAccumulator(str(path), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            values.setdefault(tag, []).extend((int(e.step), float(e.value))
                                               for e in acc.Scalars(tag))
    result = {}
    for tag, pairs in values.items():
        df = pd.DataFrame(pairs, columns=["step", "value"]).groupby("step", as_index=False).mean()
        result[tag] = (df["step"].to_numpy(), df["value"].to_numpy())
    return result


def figure_training() -> None:
    runs = {
        "physics on": ROOT / "runs/final_v1f_physics_on",
        "physics off": ROOT / "runs/final_v1f_physics_off",
    }
    traces = {name: read_scalars(path) for name, path in runs.items()}
    for name, series in traces.items():
        if "train/loss_diffusion" not in series:
            raise FileNotFoundError(f"missing train/loss_diffusion TensorBoard scalar for {name}")
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1))
    for name, color in (("physics on", COLORS["physics on"]),
                        ("physics off", COLORS["physics off"])):
        for tag, label, style in (("train/loss_diffusion", "ε-MSE", "-"),
                                  ("train/loss", "Total loss", "--")):
            if tag not in traces[name]:
                continue
            x, y = traces[name][tag]
            smooth = pd.Series(y).rolling(15, center=True, min_periods=1).median().to_numpy()
            axes[0].plot(x, smooth, color=color, linestyle=style,
                         label=f"{name}, {label}", linewidth=1.35)
        if "train/loss_diffusion" in traces[name]:
            x, y = traces[name]["train/loss_diffusion"]
            axes[0].plot(x, y, color=color, alpha=.10, linewidth=.55)
    axes[0].set_title("Training losses")
    axes[0].set_xlabel("Training iteration")
    axes[0].set_ylabel("Logged loss")
    axes[0].legend(frameon=False, fontsize=7)

    on = traces["physics on"]
    if "train/loss_physics" in on:
        x, y = on["train/loss_physics"]
        smooth = pd.Series(y).rolling(15, center=True, min_periods=1).median().to_numpy()
        axes[1].plot(x, y, color=COLORS["physics on"], alpha=.12, linewidth=.55)
        axes[1].plot(x, smooth, color=COLORS["physics on"], linewidth=1.35)
    axes[1].set_title("Physics-loss contribution (λ weighted)")
    axes[1].set_xlabel("Training iteration")
    axes[1].set_ylabel("Contribution to total loss")

    for name, color in (("physics on", COLORS["physics on"]),
                        ("physics off", COLORS["physics off"])):
        if "train/grad_norm_preclip" not in traces[name]:
            continue
        x, y = traces[name]["train/grad_norm_preclip"]
        smooth = pd.Series(y).rolling(15, center=True, min_periods=1).median().to_numpy()
        axes[2].plot(x, y, color=color, alpha=.10, linewidth=.55)
        axes[2].plot(x, smooth, color=color, linewidth=1.25, label=name)
    axes[2].axhline(1.0, color="#555555", linestyle="--", linewidth=.9, label="clip threshold")
    axes[2].set_yscale("symlog", linthresh=.1)
    axes[2].set_title("Pre-clip gradient norm")
    axes[2].set_xlabel("Training iteration")
    axes[2].set_ylabel("Global gradient norm (symlog)")
    axes[2].legend(frameon=False, fontsize=7)
    fig.suptitle("V1f seed-0 training diagnostics (30,000 iterations)", y=1.02, weight="bold")
    fig.text(.5, .005, "Lines show 15-event rolling medians; faint traces show logged values.",
             ha="center", fontsize=8, color="#425466")
    fig.tight_layout(rect=(0, .04, 1, .94))
    save_plot(fig, "fig06_training_diagnostics")


def figure_family_density_validity() -> None:
    """Plot generated validity by requested family and target-density bin."""
    records = []
    for dataset, relpath in (("V1", "outputs/final_acceptance/family_density_validity.json"),
                             ("V1f", "outputs/final_acceptance_v1f/family_density_validity.json")):
        report = json.loads((ROOT / relpath).read_text())
        for target_set in ("50 held-out", "108 off-manifold"):
            for arm in ("physics-on", "physics-off"):
                group = report["generated"][f"{target_set} ({arm})"]
                for key, item in group.items():
                    if key == "__all__":
                        continue
                    family, density_bin = key.split("|")
                    records.append({"dataset": dataset, "target_set": target_set,
                                    "arm": arm, "family": family,
                                    "density_bin": density_bin, **item})
    frame = pd.DataFrame(records)
    frame.to_csv(SOURCE / "family_density_validity.csv", index=False)
    families = ("cubic_strut", "octet_truss", "gyroid", "unknown")
    bins = ("<0.15", "0.15-0.25", "0.25-0.40", "0.40-0.60", ">0.60")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), sharey=True)
    fig.suptitle("Generated validity by target-family stratum and density", weight="bold")
    colors = {"physics-on": COLORS["physics on"], "physics-off": COLORS["physics off"]}
    for ax, (dataset, target_set) in zip(axes.flat,
            [(d, t) for d in ("V1", "V1f") for t in ("50 held-out", "108 off-manifold")], strict=True):
        subset = frame[(frame.dataset == dataset) & (frame.target_set == target_set)]
        for row in subset.itertuples(index=False):
            x, y = bins.index(row.density_bin), families.index(row.family)
            lo, hi = row.wilson95
            y += -0.09 if row.arm == "physics-on" else 0.09
            ax.errorbar(x, y, yerr=[[max(0.0, row.validity_rate - lo)],
                                    [max(0.0, hi - row.validity_rate)]],
                        fmt="o", color=colors[row.arm], capsize=2, markersize=4, linewidth=1)
            ax.annotate(f"{row.valid}/{row.n}", (x, y), xytext=(5, 0),
                        textcoords="offset points", fontsize=6, va="center",
                        color=colors[row.arm])
        ax.set_title(f"{dataset} · {target_set}")
        ax.set_xticks(range(len(bins)), bins)
        ax.set_yticks(range(len(families)), families)
        ax.set_xlim(-0.4, len(bins) - 0.25)
        ax.set_ylim(len(families) - 0.5, -0.5)
        ax.set_xlabel("Target relative-density bin")
        ax.grid(axis="x", alpha=.18)
    axes[0, 0].set_ylabel("Target-family stratum (diagnostic)")
    axes[1, 0].set_ylabel("Target-family stratum (diagnostic)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], marker="o", color="w", label=k,
                               markerfacecolor=v, markersize=6) for k, v in colors.items()],
               loc="lower center", ncol=2, frameon=False)
    fig.text(.5, .025, "Family is target provenance / nearest-reference metadata, not a model input. "
             "Points show validity with 95% Wilson intervals; labels are valid/total.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .95))
    save_plot(fig, "fig10_family_density_validity")


def figure_satisfiable_targets() -> None:
    """Compare full target set and satisfiable-subset validity."""
    rows = []
    for dataset, folder, prefix in (("V1", "final_acceptance", "satisfiable_periodic"),
                                    ("V1f", "final_acceptance_v1f", "satisfiable_v1f")):
        for target_set, suffix in (("held-out", ""), ("off-manifold", "_synthetic")):
            for arm in ("physics_on", "physics_off"):
                path = ROOT / "outputs" / folder / f"{prefix}_{arm}{suffix}.json"
                report = json.loads(path.read_text())
                for subset_name, key in (("Full target set", "full_target_set"),
                                         ("Satisfiable subset", "satisfiable_subset")):
                    item = report[key]
                    rows.append({"dataset": dataset, "target_set": target_set, "arm": arm,
                                 "subset": subset_name, "n": item["total_samples"],
                                 "valid": item["valid_samples"], "excluded": report["n_unsatisfiable_targets"]})
    frame = pd.DataFrame(rows)
    frame["validity"] = frame.valid / frame.n
    frame.to_csv(SOURCE / "satisfiable_target_validity.csv", index=False)
    groups = [("V1", "held-out"), ("V1", "off-manifold"),
              ("V1f", "held-out"), ("V1f", "off-manifold")]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.4), sharey=True)
    fig.suptitle("Validity on full target sets and physically satisfiable subsets", weight="bold")
    colors = {"physics_on": COLORS["physics on"], "physics_off": COLORS["physics off"]}
    for ax, (dataset, target_set) in zip(axes, groups, strict=True):
        subset = frame[(frame.dataset == dataset) & (frame.target_set == target_set)]
        for row in subset.itertuples(index=False):
            lo, hi = wilson(row.valid, row.n)
            x = (0 if row.arm == "physics_on" else 1) + (-.12 if row.subset == "Full target set" else .12)
            ax.errorbar(x, row.validity * 100,
                        yerr=[[(row.validity - lo) * 100], [(hi - row.validity) * 100]],
                        fmt="o", color=colors[row.arm], capsize=3, markersize=5)
            ax.annotate(f"{row.valid}/{row.n}", (x, row.validity * 100),
                        xytext=(-8 if row.subset == "Full target set" else 8, 8),
                        textcoords="offset points",
                        ha="right" if row.subset == "Full target set" else "left", fontsize=6)
        excluded = int(subset.excluded.iloc[0])
        ax.set_title(f"{dataset} · {target_set}\n{excluded} unsatisfiable target(s)")
        ax.set_xticks([0, 1], ["Physics on", "Physics off"])
        ax.set_ylim(55, 108)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Valid generated candidates (%)")
    fig.text(.5, .04, "Whiskers are 95% Wilson intervals; labels show valid/total. Full-set validity is the headline.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .1, 1, .88))
    save_plot(fig, "fig11_satisfiable_targets")


def figure_fea_benchmarks() -> None:
    """Plot analytical homogenization benchmark errors."""
    frame = pd.read_parquet(ROOT / "data" / "validation_table.parquet")
    frame.to_csv(SOURCE / "fea_benchmark_validation.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    errors = frame["max_rel_err"].to_numpy(dtype=float) * 100
    bars = ax.bar(frame["benchmark"].astype(str), errors, color="#0072B2", width=.62)
    ax.axhline(5, color="#D55E00", linestyle="--", linewidth=1.2,
               label="5% acceptance tolerance")
    ax.set_yscale("log")
    ax.set_ylabel("Maximum relative error (%) · log scale")
    ax.set_title("FEA homogenization benchmark validation", weight="bold")
    ax.tick_params(axis="x", rotation=15)
    for bar, err, passed in zip(bars, errors, frame["within_tolerance"], strict=True):
        ax.annotate(f"{err:.2g}%\n{'PASS' if passed else 'FAIL'}",
                    (bar.get_x() + bar.get_width() / 2, err), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_plot(fig, "fig12_fea_benchmarks")


def to_pyvista_surface(voxels: np.ndarray, tiles: int = 2):
    import pyvista as pv

    from src.geometry.mesh_utils import voxels_to_surface
    mesh = voxels_to_surface(voxels, smooth=True, tiles=tiles)
    triangles = mesh.get_cells_type("triangle")
    faces = np.column_stack((np.full(len(triangles), 3), triangles)).astype(np.int64).ravel()
    return pv.PolyData(mesh.points, faces)


def candidate_rows(arm: str) -> list[tuple[str, pd.Series, Path]]:
    folder = ROOT / "outputs/final_acceptance_v1f" / f"v1f_{arm.replace(' ', '_')}"
    df = pd.read_csv(ROOT / "outputs/final_acceptance_v1f" /
                     f"evaluate_v1f_{arm.replace(' ', '_')}" / "per_sample.csv")
    df["is_valid"] = df["valid"].astype(str).str.lower().isin(("true", "1"))
    bins = (("Low density", 0.0, .25), ("Mid density", .25, .40), ("High density", .40, 1.0))
    chosen = []
    for label, low, high in bins:
        group = df[(df["target_rho"] >= low) & (df["target_rho"] < high) & df["is_valid"]]
        if group.empty:
            group = df[(df["target_rho"] >= low) & (df["target_rho"] < high)]
        if group.empty:
            raise RuntimeError(f"no {label.lower()} sample found for {arm}")
        center = .18 if high == .25 else (.325 if high == .40 else .50)
        row = group.iloc[(group["target_rho"] - center).abs().argmin()]
        grid_path = folder / str(row["file"])
        if not grid_path.exists():
            raise FileNotFoundError(grid_path)
        chosen.append((label, row, grid_path))
    return chosen


def render_gallery() -> list[dict]:
    import pyvista as pv
    pv.global_theme.allow_empty_mesh = True
    figdata = []
    selected = {arm: candidate_rows(arm) for arm in ("physics on", "physics off")}
    plotter = pv.Plotter(shape=(2, 3), off_screen=True, window_size=(1500, 960))
    plotter.set_background("white")
    for r, arm in enumerate(("physics on", "physics off")):
        color = COLORS[arm]
        for c, (band, row, path) in enumerate(selected[arm]):
            grid = np.load(path)
            mesh = to_pyvista_surface(grid, tiles=2)
            plotter.subplot(r, c)
            plotter.add_mesh(mesh, color=color, smooth_shading=True,
                             specular=.25, specular_power=18)
            plotter.view_isometric()
            plotter.camera.zoom(1.15)
            tid = int(re.search(r"sample_t(\d+)", str(row["file"])).group(1))
            plotter.add_text(f"{arm.title()} · {band}\nTarget {tid:02d} | ρ*={row['target_rho']:.3f} → {row['achieved_rho']:.3f}\n"
                             f"valid={bool(row['is_valid'])}", font_size=10, color="#17212b",
                             position="upper_left")
            figdata.append({"arm": arm, "band": band, "target_index": tid,
                            "file": str(path.relative_to(ROOT)), "target_E": row["target_E"],
                            "target_rho": row["target_rho"], "target_nu": row["target_nu"],
                            "E_eff": row["E_eff"], "achieved_rho": row["achieved_rho"],
                            "nu_eff": row["nu_eff"], "valid": bool(row["is_valid"])})
    plotter.screenshot(str(OUT / "fig07_generated_structures_v1f.png"), return_img=False)
    plotter.close()
    pd.DataFrame(figdata).to_csv(SOURCE / "selected_structure_examples_v1f.csv", index=False)
    return figdata


def render_stl_export() -> pd.DataFrame:
    import pyvista as pv
    import trimesh
    export_dir = ROOT / "outputs/final_acceptance_v1f/export_v1f_physics_off"
    eval_df = pd.read_csv(ROOT / "outputs/final_acceptance_v1f/evaluate_v1f_physics_off/per_sample.csv")
    stls = sorted(export_dir.glob("*.stl"))
    if len(stls) != 5:
        raise RuntimeError(f"expected the 5 recorded corrected V1f STL exports; found {len(stls)}")
    plotter = pv.Plotter(shape=(1, 5), off_screen=True, window_size=(1800, 470))
    plotter.set_background("white")
    rows = []
    for i, path in enumerate(stls):
        mesh = pv.read(str(path))
        # STL stores triangles without shared vertex indices. Merge coincident
        # vertices before asking trimesh whether the exported surface is closed.
        tri = trimesh.load(path, force="mesh", process=True)
        name = path.stem + ".npy"
        row = eval_df[eval_df["file"] == name].iloc[0]
        target_index = int(re.search(r"t(\d+)", path.stem).group(1))
        plotter.subplot(0, i)
        plotter.add_mesh(mesh, color="#A9B7C4", smooth_shading=True,
                         specular=.25, specular_power=18)
        plotter.view_isometric()
        plotter.camera.zoom(1.12)
        plotter.add_text(f"Target {target_index:02d}\n"
                         f"valid={bool(row['valid'])} · watertight={bool(tri.is_watertight)}",
                         font_size=10, color="#17212b", position="upper_left")
        rows.append({"stl": str(path.relative_to(ROOT)), "sample": path.stem,
                     "valid": bool(row["valid"]), "watertight": bool(tri.is_watertight),
                     "target_E": row["target_E"], "E_eff": row["E_eff"],
                     "target_rho": row["target_rho"], "achieved_rho": row["achieved_rho"],
                     "target_nu": row["target_nu"], "nu_eff": row["nu_eff"]})
    plotter.screenshot(str(OUT / "fig08_exported_stl_montage_v1f.png"), return_img=False)
    plotter.close()
    table = pd.DataFrame(rows)
    table.to_csv(SOURCE / "exported_stl_examples_v1f.csv", index=False)
    return table


def figure_target_diversity() -> None:
    import pyvista as pv
    target_file = pd.read_csv(ROOT / "data/targets_synthetic.csv")
    rho_col = "relative_density"
    target_idx = int((target_file[rho_col] - target_file[rho_col].median()).abs().argmin())
    sample_dir = ROOT / "outputs/final_acceptance_v1f/v1f_physics_off_synthetic_k5"
    eval_dir = ROOT / "outputs/final_acceptance_v1f/evaluate_v1f_physics_off_synthetic_k5"
    eval_df = pd.read_csv(eval_dir / "per_sample.csv")
    rows = eval_df[eval_df["file"].str.match(fr"sample_t{target_idx:02d}_s\d+\.npy")].sort_values("file")
    if len(rows) != 5:
        LOG.warning("Skipping diversity figure: expected five draws for target %d, found %d",
                    target_idx, len(rows))
        return
    plotter = pv.Plotter(shape=(1, 5), off_screen=True, window_size=(1800, 470))
    plotter.set_background("white")
    source_rows = []
    for i, (_, row) in enumerate(rows.iterrows()):
        path = sample_dir / str(row["file"])
        grid = np.load(path)
        mesh = to_pyvista_surface(grid, tiles=2)
        plotter.subplot(0, i)
        plotter.add_mesh(mesh, color="#0072B2", smooth_shading=True)
        plotter.view_isometric()
        plotter.camera.zoom(1.1)
        sid = int(re.search(r"_s(\d+)", str(row["file"])).group(1))
        plotter.add_text(f"Draw {sid} · valid={bool(row['valid'])}\n"
                         f"E={row['E_eff']:.3f}, ρ*={row['achieved_rho']:.3f}, ν={row['nu_eff']:.3f}",
                         font_size=9, color="#17212b", position="upper_left")
        source_rows.append({"file": str(path.relative_to(ROOT)), "target_index": target_idx,
                            "draw": sid, "valid": bool(row["valid"]),
                            "target_E": row["target_E"], "E_eff": row["E_eff"],
                            "target_rho": row["target_rho"], "achieved_rho": row["achieved_rho"],
                            "target_nu": row["target_nu"], "nu_eff": row["nu_eff"]})
    plotter.screenshot(str(OUT / "fig09_same_target_diversity_v1f.png"), return_img=False)
    plotter.close()
    pd.DataFrame(source_rows).to_csv(SOURCE / "same_target_five_draws_v1f.csv", index=False)


def write_index(summary: pd.DataFrame, density: pd.DataFrame,
                structures: list[dict], stls: pd.DataFrame) -> None:
    files = [
        ("fig01_pipeline", "End-to-end dataset generation, model training, sampling, verification, and export."),
        ("fig02_matched_results", "Corrected V1/V1f physics-on versus physics-off results; Wilson intervals for validity; property errors and R² are computed on valid candidates."),
        ("fig03_v1f_parity", "Target versus FEA-achieved properties for both arms; crosses denote filter-invalid samples."),
        ("fig04_validity_by_density", "V1f validity by target density; points show proportions and bars show 95% Wilson intervals."),
        ("fig05_dataset_coverage", "V1f training split property coverage after counting each grid hash once; companion panel compares rows and unique geometries."),
        ("fig06_training_diagnostics", "V1f seed-0 TensorBoard traces; faint lines are logged values and strong lines are rolling medians."),
        ("fig07_generated_structures_v1f", "Representative valid corrected V1f candidates at low, medium, and high target density; surfaces show a 2×2×2 periodic tiling."),
        ("fig08_exported_stl_montage_v1f", "The five corrected V1f physics-off STL exports; each is checked for watertightness."),
        ("fig09_same_target_diversity_v1f", "Five fixed-seed draws for the median-density synthetic target; candidate properties are FEA measurements."),
        ("fig10_family_density_validity", "Generated validity stratified by target-family metadata and target-density bin. Family is diagnostic metadata, not a model conditioning input; Wilson intervals and valid/total counts are shown."),
        ("fig11_satisfiable_targets", "Full-set and physically satisfiable-subset validity across corrected evaluations; the full-set result remains primary and unsatisfiable-target counts are disclosed."),
        ("fig12_fea_benchmarks", "Maximum relative error against analytical homogenization benchmarks; dashed line marks the 5% acceptance tolerance."),
    ]
    literature = (
        "## Figure conventions and literature basis\n\n"
        "There is no single mandatory figure checklist for metamaterials papers. This set follows "
        "common research-paper evidence: a workflow schematic; data/property coverage; training "
        "diagnostics; target-versus-FEA parity; matched quantitative comparisons; validity and "
        "uncertainty; representative 3D designs; and a multi-draw diversity panel. Recent diffusion "
        "metamaterials work similarly separates workflow, response matching, unseen-target tests, "
        "diverse generation, and physical validation ([DiffuMeta, Nature Machine Intelligence, 2026]"
        "(https://www.nature.com/articles/s42256-026-01218-8); [conditional anisotropic diffusion, "
        "2026](https://www.techscience.com/cmc/v89n2/68836)).\n\n"
        "For reproducible figure reporting, captions should state the exact n, whether observations "
        "are targets or repeated draws, the uncertainty interval, and how invalid samples are handled. "
        "These choices follow Nature's statistical reporting guidance ([initial submission guidance]"
        "(https://www.nature.com/nature/for-authors/initial-submission); [reporting summary]"
        "(https://www.nature.com/articles/s41594-023-00932-w.pdf)). The validity charts use Wilson "
        "intervals; they do not treat five draws of one target as five independent targets.\n\n"
        "## Scope and caveats\n\n"
        "All plots use corrected V1/V1f outputs and local TensorBoard events; no training or FEA was "
        "run to produce them. V1f is the corrected dataset with 935 unique grids among 2,400 rows. "
        "The corrected experiments are seed-0 comparisons; the V1f five-draw panel shows draw "
        "variation for one target and one trained model, not training-seed uncertainty. The "
        "family-density plot reports generated validity only; family is diagnostic metadata rather "
        "than a model input, and small stratum counts limit precision. Benchmark errors are from the recorded analytical "
        "validation table. No external method baseline or multi-seed training comparison is present. "
        "The generated gallery is illustrative, not a pass-rate estimate. The STL montage is specifically "
        "the V1f physics-off export. The old `outputs/acceptance_30k/evidence/` images are legacy and "
        "are not mixed into these figures.\n\n"
        "## Rebuild\n\n"
        "```bash\n"
        ".mamba/envs/metamaterials/bin/python -m src.project_figures\n"
        "```\n\n"
        "Each quantitative figure is saved as 300-dpi PNG and vector PDF; the workflow is also saved "
        "as SVG. Minimal plotted source tables are in `source_data/`.\n"
    )
    sections = ["# Baseline figure set\n\n"
                "Publication-style, source-linked figures generated from the corrected baseline artifacts.\n"]
    sections.extend(f"## {name.replace('_', ' ').title()}\n\n![{caption}]({name}.png)\n\n{caption}\n"
                    for name, caption in files)
    sections.append(literature)
    (OUT / "README.md").write_text("\n".join(sections), encoding="utf-8")
    (SOURCE / "matched_run_metrics.csv").exists()
    LOG.info("figure index written: %s", OUT / "README.md")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    figure_workflow()
    summary = figure_results()
    figure_parity()
    density = figure_validity_density()
    manifest_coverage()
    figure_training()
    figure_family_density_validity()
    figure_satisfiable_targets()
    figure_fea_benchmarks()
    structures = render_gallery()
    stls = render_stl_export()
    figure_target_diversity()
    write_index(summary, density, structures, stls)
    LOG.info("generated figure set at %s", OUT)


if __name__ == "__main__":
    main()
