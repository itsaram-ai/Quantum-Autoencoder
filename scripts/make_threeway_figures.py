"""Draw the figures that compare all three models against each other.

Everything is read from saved results and nothing is retrained. The per anomaly type
panel also needs the MIMIC-IV test labels, which is why that one file is kept in the
archive alongside the code.

    python scripts/make_threeway_figures.py
"""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"
C = {"lstm_ae": "#1f77b4", "tcn_ae": "#d62728", "qae": "#2ca02c"}
LBL = {"lstm_ae": "LSTM-AE", "tcn_ae": "TCN-AE", "qae": "QAE"}


def load_master():
    with open(RES / "master_results.csv", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def roc_overlay(dataset, runs, title, out):
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="chance (AUC 0.500)")
    for run, model, auc in runs:
        d = np.load(RES / f"{run}_roc.npz")
        plt.plot(d["fpr"], d["tpr"], color=C[model], lw=2.2, label=f"{LBL[model]}  (AUC {auc:.3f})")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title(title)
    plt.legend(loc="lower right", frameon=True); plt.grid(alpha=0.25)
    plt.gca().set_aspect("equal"); plt.tight_layout(); plt.savefig(out, dpi=300); plt.close()
    print("wrote", out.name)


def params_vs_auc(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, ds, dname in [(axes[0], "mitbih", "MIT-BIH"), (axes[1], "mimic4", "MIMIC-IV")]:
        for model in ("lstm_ae", "tcn_ae", "qae"):
            pts = [(int(r["params"]), float(r["roc_auc"])) for r in rows
                   if r["dataset"] == ds and r["model"] == model
                   and "recon" not in r["run_name"] and "shotcheck" not in r["run_name"] and r["params"]]
            if not pts:
                continue
            xs, ys = zip(*sorted(pts))
            ax.scatter(xs, ys, color=C[model], s=60, label=LBL[model], zorder=3, edgecolor="white", linewidth=0.6)
        ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.6); ax.set_xscale("log")
        ax.set_xlabel("trainable parameters (log scale)"); ax.set_title(dname); ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("ROC-AUC"); axes[0].legend(loc="lower right", frameon=True)
    fig.suptitle("Parameter efficiency: detection quality vs trainable parameter count", y=1.00)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(); print("wrote", out.name)


def rq2_threeway(rows, dataset, dname, out):
    def series(model, bn, filt):
        pts = []
        for r in rows:
            if r["dataset"] != dataset or r["model"] != model or not filt(r):
                continue
            pts.append((bn(r), float(r["roc_auc"]), float(r["f1"]), r["run_name"]))
        return sorted(pts)
    lstm = series("lstm_ae", lambda r: int(r["latent_dim"]), lambda r: "recon" not in r["run_name"] and r["latent_dim"])
    tcn = series("tcn_ae", lambda r: int(r["latent_dim"]) * 8, lambda r: "recon" not in r["run_name"] and r["latent_dim"])
    qae = series("qae", lambda r: 2 ** int(r["latent_dim"]), lambda r: r["run_name"].endswith("_L3") and "recon" not in r["run_name"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    for ax, idx, ylab in [(a1, 1, "ROC-AUC"), (a2, 2, "F1")]:
        for data, model in [(lstm, "lstm_ae"), (tcn, "tcn_ae"), (qae, "qae")]:
            if not data:
                continue
            ax.plot([p[0] for p in data], [p[idx] for p in data], "o-", color=C[model], lw=2, ms=7, label=LBL[model])
        if idx == 1:
            ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.6)
        ax.set_xscale("log", base=2); ax.set_ylabel(ylab); ax.grid(alpha=0.25, which="both")
    a1.set_title("RQ2 bottleneck sweep - " + dname + "\nx = latent values retained (LSTM: latent_dim, TCN: code_size, QAE: $2^m$, depth L3)", fontsize=10)
    a1.legend(loc="best", frameon=True); a2.set_xlabel("latent values retained (log$_2$ scale)")
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(); print("wrote", out.name)


def per_type_mimic(out):
    types = np.load(RES / "mimic4_test_anomaly_types.npy")
    lbl = np.load(PROC / "mimic4_test_labels.npy").astype(int)
    normal = lbl == 0
    TYPES = ["flatline", "spike", "clipping", "noise_burst", "baseline_drift"]
    runs = {"LSTM-AE (l4)": ("lstm_ae", "results/lstm_ae_mimic4_l4_test_scores.npy"),
            "TCN-AE (l16)": ("tcn_ae", "results/tcn_ae_mimic4_l16_test_scores.npy"),
            "QAE (m6,L3)": ("qae", "results/qae_mimic4_m6_L3_test_scores.npy")}
    aucs = {}
    for name, (model, path) in runs.items():
        sc = np.load(ROOT / path); row = []
        for t in TYPES:
            mask = types == t
            y = np.concatenate([np.ones(mask.sum()), np.zeros(normal.sum())])
            s = np.concatenate([sc[mask], sc[normal]])
            row.append(roc_auc_score(y, s))
        aucs[name] = row
        print("  per-type AUC", name, dict(zip(TYPES, [round(a, 3) for a in row])))
    x = np.arange(len(TYPES)); names = list(runs); n = len(names); w = 0.8 / n
    plt.figure(figsize=(10, 5))
    for i, name in enumerate(names):
        plt.bar(x + (i - (n - 1) / 2) * w, aucs[name], w, color=C[runs[name][0]], label=name, edgecolor="white")
    plt.axhline(0.5, color="k", ls="--", lw=1, label="chance (0.5)")
    plt.xticks(x, [t.replace("_", "\n") for t in TYPES])
    plt.ylabel("per-type ROC-AUC (type vs normal)")
    plt.title("MIMIC-IV per-anomaly-type detection - all three models")
    plt.ylim(0, 1.05); plt.legend(loc="upper right", frameon=True, ncol=2); plt.grid(alpha=0.25, axis="y")
    plt.tight_layout(); plt.savefig(out, dpi=300); plt.close(); print("wrote", out.name)


if __name__ == "__main__":
    rows = load_master()
    roc_overlay("mitbih", [("lstm_ae_mitbih_l4", "lstm_ae", 0.7588), ("tcn_ae_mitbih_l4", "tcn_ae", 0.6701), ("qae_mitbih_m5_L3", "qae", 0.6682)], "ROC - MIT-BIH (real arrhythmias)", RES / "roc_overlay_mitbih.png")
    roc_overlay("mimic4", [("lstm_ae_mimic4_l4", "lstm_ae", 0.7030), ("tcn_ae_mimic4_l16", "tcn_ae", 0.7172), ("qae_mimic4_m6_L3", "qae", 0.5631)], "ROC - MIMIC-IV (synthetic anomalies)", RES / "roc_overlay_mimic4.png")
    params_vs_auc(rows, RES / "params_vs_auc.png")
    rq2_threeway(rows, "mitbih", "MIT-BIH", RES / "rq2_threeway_mitbih.png")
    rq2_threeway(rows, "mimic4", "MIMIC-IV", RES / "rq2_threeway_mimic4.png")
    per_type_mimic(RES / "per_type_detection_mimic4.png")
    print("done.")
