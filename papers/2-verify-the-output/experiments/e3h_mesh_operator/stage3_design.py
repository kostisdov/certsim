"""Stage 3: nested training designs of 64, 128 and 256 members in E3c's parameter box (any env with scipy).

Members 0-63 are E3c's training set (Latin hypercube, seed 0, in (log rho, L); common.sample_sets);
members 64-127 a second Latin hypercube of 64 points (seed 1); members 128-255 a third of 128 points
(seed 2), all mapped to the box by the same transform. The first n members form the design of size
n (n = 64, 128, 256), so the designs are nested; each block is a Latin hypercube, the unions are not.

    uv run --project ../../../.. python stage3_design.py      # writes results/stage3/design.json
"""

import json
import sys

import numpy as np
from scipy.stats import qmc

from stage2common import E3C, HERE, write_json

sys.path.insert(0, str(E3C))
from common import L_RANGE, RHO_RANGE  # noqa: E402

LO = np.array([np.log(RHO_RANGE[0]), L_RANGE[0]])
HI = np.array([np.log(RHO_RANGE[1]), L_RANGE[1]])


def to_params(u):
    x = LO + u * (HI - LO)
    return [(float(np.exp(a)), float(b)) for a, b in x]


def unit(pts):
    p = np.array(pts)
    return (np.stack([np.log(p[:, 0]), p[:, 1]], 1) - LO) / (HI - LO)


def main():
    samples = json.loads((E3C / "samples.json").read_text())
    block0 = to_params(qmc.LatinHypercube(d=2, seed=0).random(64))
    assert np.allclose(np.array(block0), np.array(samples["train"]), rtol=0, atol=1e-15), "block 0 != E3c train"
    block1 = to_params(qmc.LatinHypercube(d=2, seed=1).random(64))
    block2 = to_params(qmc.LatinHypercube(d=2, seed=2).random(128))
    design = block0 + block1 + block2
    u = unit(design)
    held = unit(samples["calib"] + samples["test_in"])
    info = {}
    for n in (64, 128, 256):
        d = np.linalg.norm(held[:, None, :] - u[None, :n, :], axis=2).min(1)  # unit-box distance to nearest training point
        dd = np.linalg.norm(u[:n, None] - u[None, :n], axis=2) + np.eye(n) * 9
        info[n] = dict(nearest_train_to_calib_test_unitbox=[float(d.min()), float(np.median(d)), float(d.max())],
                       min_pair_distance_unitbox=float(dd.min()),
                       rho_range=[float(np.exp(LO[0] + u[:n, 0].min() * (HI[0] - LO[0]))),
                                  float(np.exp(LO[0] + u[:n, 0].max() * (HI[0] - LO[0])))],
                       L_range_mm=[float(1e3 * (LO[1] + u[:n, 1].min() * (HI[1] - LO[1]))),
                                   float(1e3 * (LO[1] + u[:n, 1].max() * (HI[1] - LO[1])))])
        print(n, info[n])
    write_json(HERE / "results" / "stage3" / "design.json",
               dict(rule="block0 = E3c train (LHS seed 0, 64); block1 = LHS seed 1 (64); block2 = LHS seed 2 (128); "
                         "design of size n = first n members; (log rho, L) uniform on the box",
                    design=design, stats=info))


if __name__ == "__main__":
    main()
