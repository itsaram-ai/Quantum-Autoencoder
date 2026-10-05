"""Export the synthesised circuit from Classiq, for inspection in its viewer.

Needs a Classiq account. Not part of any reported result.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from classiq import show, synthesize                 # noqa: E402
from qae_classiq import build_swaptest_model         # noqa: E402
from models.qae import windows_to_amplitudes         # noqa: E402

# The reported MIT-BIH configuration.
X = np.load(ROOT / "data/processed/mitbih_test_windows_raw.npy", mmap_mode="r")
amps, zero = windows_to_amplitudes(np.asarray(X[0:1], dtype=np.float64))
assert not zero[0], "window has zero energy, pick another index"

qprog = synthesize(build_swaptest_model(amps[0].tolist(), 8, 5, 0.0, 3))

out = ROOT / "docs" / "figure_4_2_qae_m5_L3.qprog"
out.parent.mkdir(parents=True, exist_ok=True)
qprog.save_result(str(out))
print("saved:", out)

show(qprog)   # opens the visualiser in your browser