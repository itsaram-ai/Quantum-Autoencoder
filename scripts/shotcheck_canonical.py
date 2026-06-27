"""Canonical QAE shot-check — validate the BLESSED config per dataset against the
4096-shot swap test on the Classiq cloud, WITHOUT retraining anything.

Why this script exists
----------------------
``run_qae_all.py`` still names its sweep/shot-check runs ``qae_{dataset}_m{m}``
(the LEGACY pre-n_layers convention). Running it would retrain a fresh sweep and
shot-check the wrong runs — and for MIMIC, where every config sits at chance, it
would pick an essentially random ``m``. This driver shot-checks exactly the
canonical ``qae_{dataset}_m{m}_L{n_layers}`` runs already on disk (the ones in the
dissertation), reusing their trained checkpoints. No training happens here.

Run (quantum-ae conda env)
-----------------------------
    conda run -n quantum-ae python scripts/shotcheck_canonical.py                # both datasets
    conda run -n quantum-ae python scripts/shotcheck_canonical.py --dataset mitbih
    conda run -n quantum-ae python scripts/shotcheck_canonical.py --dataset mimic4

Resumable: per-window circuits and partial scores persist to disk — Ctrl-C and
re-run to continue from where it stopped. Re-running after completion is a no-op
(pass --force to redo). Needs Classiq cloud auth and the laptop kept awake;
~1.5 h/dataset (200 windows x 4096 shots). Progress prints a per-window line with
elapsed time and a running ETA.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# Reuse the exact shot-check implementation + helpers from the overnight runner.
from run_qae_all import CONFIGS, _fmt_dur, load_cfg, log, shot_check  # noqa: E402


def canonical_run_name(cfg: dict) -> str:
    """Blessed run name = qae_{dataset}_m{coded_qubits}_L{n_layers}, from the YAML.

    Derived from the config (not hard-coded) so it always tracks the blessed
    bottleneck/capacity if the YAML defaults change.
    """
    return f"qae_{cfg['dataset']}_m{cfg['model']['coded_qubits']}_L{cfg['qae']['n_layers']}"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Shot-check the canonical QAE config per dataset (no retrain).")
    ap.add_argument("--dataset", choices=["mitbih", "mimic4", "all"], default="all",
                    help="shot-check one dataset's canonical run (default: all)")
    ap.add_argument("--force", action="store_true",
                    help="redo even if a shot-check result already exists")
    ap.add_argument("--subset", type=int, default=None,
                    help="override the number of test windows (default: YAML "
                         "shot_check_subset, = 200). Larger = a more robust cloud AUC "
                         "but slower (~27 s/window). Results are written to "
                         "'{run}_n{N}_shotcheck_*' so the canonical 200-window results "
                         "are never overwritten. Resumable per subset size.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan (which runs would be shot-checked) and exit — no cloud")
    args = ap.parse_args()

    configs = CONFIGS
    if args.dataset != "all":
        configs = [p for p in CONFIGS if load_cfg(p)["dataset"] == args.dataset]

    res_dir = ROOT / "results"

    # Up-front plan banner so the terminal shows exactly what will run.
    print("=" * 74)
    log("CANONICAL QAE SHOT-CHECK (no retrain)")
    for p in configs:
        cfg = load_cfg(p)
        rn = canonical_run_name(cfg)
        ready = (res_dir / f"{rn}_history.json").exists()
        eff_sub = args.subset if args.subset is not None else cfg["qae"]["shot_check_subset"]
        est_h = eff_sub * 27 / 3600  # ~27 s/window on the cloud (synthesis-dominated)
        out_tag = f"_n{args.subset}" if args.subset is not None else ""
        print(f"    {cfg['dataset']:8s}: {rn}{out_tag} "
              f"shots={cfg['qae']['num_shots']} subset={eff_sub} (~{est_h:.1f} h) "
              f"{'(ready)' if ready else '(MISSING history.json — train it first!)'}")
    print("    backend: Classiq cloud (~27 s/window) — keep the laptop awake & online")
    print("=" * 74)

    if args.dry_run:
        log("dry run — no cloud work performed.")
        return

    t0 = time.perf_counter()
    for p in configs:
        cfg = load_cfg(p)
        rn = canonical_run_name(cfg)
        if not (res_dir / f"{rn}_history.json").exists():
            log(f"[skip] {rn}: no history.json on disk — nothing to shot-check.")
            continue
        print("\n" + "=" * 74)
        log(f"SHOT-CHECK — {cfg['dataset']}  run={rn}")
        print("=" * 74)
        out_suffix = f"_n{args.subset}" if args.subset is not None else ""
        shot_check(cfg, rn, args.force, n_sub_override=args.subset, out_suffix=out_suffix)
        log(f"{cfg['dataset']} done — elapsed {_fmt_dur(time.perf_counter() - t0)}")

    log(f"ALL CANONICAL SHOT-CHECKS DONE in {_fmt_dur(time.perf_counter() - t0)}. "
        f"Results: results/<run>_shotcheck_metrics.json + _shotcheck_hist.png")


if __name__ == "__main__":
    main()
