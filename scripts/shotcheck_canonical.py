"""Re-score the selected configurations by measurement rather than calculation.

Every reported score is worked out exactly from the simulated state. A real quantum
computer cannot do that; it has to run the circuit many times and count the results,
which introduces sampling noise. This script repeats the scoring that way, using the
Classiq cloud, to show the findings survive being measured.

Nothing is retrained. It reads the trained models already on disk and re-scores them.
The companion script ``run_qae_all.py`` is not used for this, because it names its
runs under an older convention and would train a fresh set rather than checking the
reported ones.

It takes about an hour and a half per dataset and needs a Classiq account. It can be
stopped and restarted: finished circuits and partial scores are kept, so it picks up
where it left off. ``--subset`` runs fewer windows and writes under a different name,
so the reported output cannot be overwritten.

    python scripts/shotcheck_canonical.py --dataset mitbih
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# The measurement code itself lives in the other runner; only the choice of which
# runs to check differs here.
from run_qae_all import CONFIGS, _fmt_dur, load_cfg, log, shot_check  # noqa: E402


def canonical_run_name(cfg: dict) -> str:
    """Work out the name of the reported run for a dataset, from its config file.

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

    # Print the plan first, so it is clear what is about to happen.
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
