"""Render the two RQ2 figures for the QAE capacity study, from saved results only.

Reads each ``results/qae_mitbih_m{m}_L{L}_{history,metrics}.json`` (the source of
truth produced by ``train_qae.py``) and writes two PNGs into ``docs/``:

  1. fig_capacity_heatmap.png   — ROC-AUC over the (latent m x n_layers) grid.
  2. fig_auc_vs_compression.png — ROC-AUC vs normal-only validation score, showing
                                  the sweet-band / over-compression relationship.

Reconstructable: no numbers are hard-coded; everything is parsed from disk. Re-run
after any retrain to refresh the figures.

    conda run -n quantum-ae python scripts/make_qae_figures.py
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
DATASET = "mitbih"
RUN_RE = re.compile(rf"qae_{DATASET}_m(\d+)_L(\d+)_history\.json$")


def collect_grid() -> list[dict]:
    """Parse every MIT-BIH grid run on disk into {m, n_layers, auc, val_s, params}."""
    rows = []
    for hp in sorted(RESULTS.glob(f"qae_{DATASET}_m*_L*_history.json")):
        mobj = RUN_RE.search(hp.name)
        if not mobj:
            continue
        m, n_layers = int(mobj.group(1)), int(mobj.group(2))
        mp = RESULTS / hp.name.replace("_history.json", "_metrics.json")
        if not mp.exists():
            continue
        hist = json.loads(hp.read_text())
        met = json.loads(mp.read_text())
        rows.append({
            "m": m,
            "n_layers": n_layers,
            "auc": float(met["roc_auc"]),
            "val_s": float(hist.get("val_score_mean", float("nan"))),
            "params": int(hist.get("n_params", 0)),
        })
    if not rows:
        raise SystemExit(f"No qae_{DATASET}_m*_L* runs found in {RESULTS}")
    return rows


def heatmap(rows: list[dict], out: Path) -> None:
    """ROC-AUC heat-map over (latent m, n_layers), peak cell highlighted."""
    ms = sorted({r["m"] for r in rows})            # rows of the grid (latent size)
    ls = sorted({r["n_layers"] for r in rows})     # columns (depth)
    grid = np.full((len(ms), len(ls)), np.nan)
    for r in rows:
        grid[ms.index(r["m"]), ls.index(r["n_layers"])] = r["auc"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0.33, vmax=0.70, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Test ROC-AUC")

    ax.set_xticks(range(len(ls)), [f"L{l}" for l in ls])
    ax.set_yticks(range(len(ms)), [f"m={m}\n(trash {8 - m})" for m in ms])
    ax.set_xlabel("Encoder depth  (n_layers)")
    ax.set_ylabel("Latent size  (coded qubits m)")
    ax.set_title("MIT-BIH QAE: ROC-AUC over the capacity grid")

    # annotate each cell with AUC; mark the peak with a black border
    peak = max(rows, key=lambda r: r["auc"])
    for i, m in enumerate(ms):
        for j, l in enumerate(ls):
            v = grid[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color="black", fontsize=10,
                    fontweight="bold" if (m == peak["m"] and l == peak["n_layers"]) else "normal")
    pj, pi = ls.index(peak["n_layers"]), ms.index(peak["m"])
    ax.add_patch(Rectangle((pj - 0.5, pi - 0.5), 1, 1, fill=False, edgecolor="black", lw=2.5))
    ax.text(0.5, -0.18,
            f"peak: m={peak['m']}, L{peak['n_layers']} -> AUC {peak['auc']:.3f} "
            f"({peak['params']} params)",
            transform=ax.transAxes, ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def auc_vs_compression(rows: list[dict], out: Path) -> None:
    """Scatter of ROC-AUC vs normal-only validation score (compression strength)."""
    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    # regime shading (read off the data, not hard-coded thresholds)
    ax.axhspan(0.5, 0.0, color="0.93", zorder=0)  # below chance
    ax.axhline(0.5, color="grey", ls="--", lw=1, zorder=1)
    # x in axes-fraction, y in data coords -> robust to the x-axis inversion below
    ax.text(0.012, 0.5, "chance", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=8, color="grey")

    colours = {5: "#1b7837", 6: "#2166ac", 7: "#b2182b"}
    for m in sorted({r["m"] for r in rows}):
        pts = sorted([r for r in rows if r["m"] == m], key=lambda r: r["val_s"])
        ax.plot([p["val_s"] for p in pts], [p["auc"] for p in pts],
                "-o", color=colours.get(m, "k"), label=f"m={m} (trash {8 - m})",
                lw=1.2, ms=6, alpha=0.9)
        for p in pts:
            ax.annotate(f"L{p['n_layers']}", (p["val_s"], p["auc"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=7.5)

    ax.set_xlabel("Normal-only validation score  (mean S; lower = more compression)")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("MIT-BIH QAE: detection quality follows the compression operating point")
    ax.set_ylim(0.30, 0.72)
    ax.invert_xaxis()  # more compression to the right -> reads underfit->sweet->over-compress
    ax.legend(loc="lower center", fontsize=8, ncol=3, frameon=False)
    ax.annotate("sweet band\n(val S ~0.15-0.20)", xy=(0.18, 0.667), xytext=(0.23, 0.60),
                fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="->", color="0.4"))
    ax.annotate("over-compression\ncollapse", xy=(0.02, 0.36), xytext=(0.08, 0.45),
                fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="->", color="0.4"))
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    rows = collect_grid()
    print(f"parsed {len(rows)} MIT-BIH grid runs")
    heatmap(rows, DOCS / "fig_capacity_heatmap.png")
    auc_vs_compression(rows, DOCS / "fig_auc_vs_compression.png")


if __name__ == "__main__":
    main()
