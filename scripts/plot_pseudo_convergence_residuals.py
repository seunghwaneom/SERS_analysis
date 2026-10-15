"""Residual analysis figures for the arPLS pseudo-convergence validation outputs (stored traces only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CAP = 200
WINDOW = 64
LABEL_COLORS = {
    "weight_criterion_met": "#1b7837",
    "pseudo_converged_window": "#e08214",
    "not_window_stable": "#b2182b",
}
COHORT_MARKERS = {"Au_4AB": "o", "Ag_CPA": "s", "Au_CPA": "^"}


def native_baselines(z) -> np.ndarray:
    px, x, pb = z["provider_x"], z["x"], z["provider_baselines"]
    if px.shape == x.shape and np.array_equal(px, x):
        return pb
    return np.asarray([np.interp(x, px, b) for b in pb])


def autocorrelation(values: np.ndarray, max_lag: int) -> np.ndarray:
    centered = values - values.mean()
    denom = float(np.dot(centered, centered))
    return np.array(
        [
            float(np.dot(centered[:-lag], centered[lag:])) / denom
            for lag in range(1, max_lag + 1)
        ]
    )


def record_figure(out: Path, rec: dict, fig_dir: Path) -> Path:
    z = np.load(out / f"{rec['cohort']}-{rec['index']:03d}.npz")
    x, y, mask, th = z["x"], z["y"], z["fit_mask"].astype(bool), z["tol_history"]
    native = native_baselines(z)
    win = rec["window_200"]
    k_cap = win["k_m"]
    sigma = win["sigma_window"]
    residual = y - native[k_cap]
    outside = residual[~mask] / sigma
    k = np.arange(len(th))

    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    ax = axes[0, 0]
    ax.fill_between(x, -sigma, sigma, color="0.85", label="±σ (context noise)")
    ax.plot(x, residual, color="black", lw=1, label=f"y − baseline (k={k_cap})")
    ax.axvspan(x[mask].min(), x[mask].max(), color="#9ecae1", alpha=0.3, label="CN fit interval")
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_ylabel("residual (counts)")
    ax.set_title("Residual spectrum at the cap-200 output")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[0, 1]
    ax.semilogy(k, th, color="#4d4d4d", lw=0.5)
    ax.axhline(1e-6, color="#1b7837", ls="--", lw=0.9, label="tol 1e-6")
    ax.axvline(CAP, color="#e08214", lw=0.9, label="cap 200")
    ax.set_xlabel("arPLS iteration k (tol=0 trace)")
    ax.set_ylabel("relative weight change")
    ax.set_title("Weight change (tol_history)")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[0, 2]
    span = slice(0, min(len(native), 2 * CAP + 1))
    radius = np.max(np.abs(native[span] - native[k_cap]), axis=1) / sigma
    ax.semilogy(k[span], np.maximum(radius, 1e-12), color="#2166ac", lw=0.6)
    ax.axvspan(CAP - WINDOW, CAP, color="#fdb863", alpha=0.4, label="window [136, 200]")
    ax.axhline(0.1, color="#b2182b", ls="--", lw=0.9, label="window rule 0.1 σ")
    ax.set_xlabel("arPLS iteration k")
    ax.set_ylabel(f"max|b_k − b_{k_cap}| / σ")
    ax.set_title("Baseline movement relative to the cap output")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1, 0]
    bins = np.linspace(-4, 4, 33)
    ax.hist(outside, bins=bins, density=True, color="#bababa", edgecolor="white", label="residual / σ outside CN interval")
    grid = np.linspace(-4, 4, 200)
    ax.plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color="black", lw=1, label="N(0, 1)")
    ax.set_xlabel("residual / σ")
    ax.set_ylabel("density")
    ax.set_title(f"Residual distribution (n={outside.size}, mean {outside.mean():.2f}, sd {outside.std(ddof=1):.2f})")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    lags = min(20, outside.size // 4)
    acf = autocorrelation(outside, lags)
    ax.bar(np.arange(1, lags + 1), acf, color="#4393c3")
    bound = 2 / np.sqrt(outside.size)
    ax.axhline(bound, color="#b2182b", ls="--", lw=0.8, label="±2/√n")
    ax.axhline(-bound, color="#b2182b", ls="--", lw=0.8)
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xlabel("lag (points)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Residual autocorrelation outside CN interval")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    final = np.max(np.abs(native - native[-1]), axis=1) / sigma
    block = 25
    starts = np.arange(0, len(final), block)
    envelope = np.array([final[i:i + block].max() for i in starts])
    ax.semilogy(starts, np.maximum(envelope, 1e-12), color="#542788", lw=1.2, label=f"max over {block}-iteration blocks")
    ax.axhline(0.1, color="#b2182b", ls="--", lw=0.9, label="0.1 σ")
    ax.axvline(CAP, color="#e08214", lw=0.9, label="cap 200")
    ax.set_xlabel("arPLS iteration k")
    ax.set_ylabel("max|b_k − b_2000| / σ")
    ax.set_title("Distance to the final trace iterate (envelope)")
    ax.legend(fontsize=8, loc="upper right")

    r_env = rec["endpoint_200"].get("r_env") or [None, None]
    w_text = f"W={win['W']:.3g}" if win.get("W") is not None else f"k_hit={rec['k_hit']}"
    fig.suptitle(f"{rec['cohort']} #{rec['index']} {rec['spot']} {rec['potential_V']:+.2f} V | {rec['label_200']} | "
                 f"{w_text} | r_env C={r_env[0]:.3g} A={r_env[1]:.3g}", fontsize=11)
    fig.tight_layout()
    path = fig_dir / f"residual_{rec['cohort']}_{rec['index']:03d}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def summary_figure(records: list[dict], fig_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pseudo = [r for r in records if r["label_200"] == "pseudo_converged_window"]
    for j, name in enumerate(("C", "A")):
        ax = axes[j]
        for cohort, marker in COHORT_MARKERS.items():
            sel = [r for r in pseudo if r["cohort"] == cohort]
            ax.scatter(
                [r["window_200"]["W"] for r in sel],
                [r["endpoint_200"]["r_env"][j] for r in sel],
                marker=marker,
                color=LABEL_COLORS["pseudo_converged_window"],
                edgecolor="black",
                label=f"{cohort} (n={len(sel)})",
            )
        ax.axvline(0.1, color="#b2182b", ls="--", lw=0.8, label="window rule 0.1 σ")
        ax.axhline(0.1, color="#2166ac", ls="--", lw=0.8, label="endpoint 0.1 SE")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-4, 1)
        ax.set_ylim(1e-6, 1)
        ax.set_xlabel("cap-anchored window radius W_200 (/σ)")
        ax.set_ylabel(f"late-trace difference r_env, {name}/W_full/B_none (/SE)")
        ax.set_title(f"Pseudo-converged records: {name}")
        ax.legend(fontsize=8, loc="lower right")
    converged = [r for r in records if r["label_200"] == "weight_criterion_met"]
    fig.suptitle(
        f"Window radius vs late-trace agreement (pseudo n={len(pseudo)}; weight-criterion-met n={len(converged)}, "
        f"max r_env A={max(r['endpoint_200']['r_env'][1] for r in converged):.2g})",
        fontsize=11,
    )
    fig.tight_layout()
    path = fig_dir / "summary_window_vs_endpoint.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out.glob("*_*-[0-9][0-9][0-9].json"))
    ]
    chosen = [r for r in records if r["label_200"] != "weight_criterion_met"]
    for cohort in COHORT_MARKERS:
        control = [
            r
            for r in records
            if r["cohort"] == cohort and r["label_200"] == "weight_criterion_met"
        ]
        if control:
            chosen.append(min(control, key=lambda r: r["record_id"]))
    paths = [record_figure(out, r, fig_dir) for r in chosen]
    paths.append(summary_figure(records, fig_dir))
    print("FIGURES", len(paths))


if __name__ == "__main__":
    main()
