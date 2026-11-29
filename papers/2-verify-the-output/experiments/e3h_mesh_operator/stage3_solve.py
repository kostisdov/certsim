"""Stage 3: FEniCSx primal and dual solves for the new training members 64-255 of results/stage3/design.json
(pixi environment of ../e1_fenicsx), with the same mesh, maps and solver as fem.py solve.

Members 0-63 are E3c's training set, already solved as data/train_<k>.npz. The new ones are written as
data/ext_<k>.npz (k = 64..255), so that Stage 2's glob "train_*" does not pick them up. There is no
E3c reference for them; the check is the gap between FEniCSx's primal and dual conductances.

    pixi run --manifest-path ../e1_fenicsx/pixi.toml python stage3_solve.py
"""

import json
import time

import numpy as np

from fem import DATA, HERE, Solver


def main():
    design = json.loads((HERE / "results" / "stage3" / "design.json").read_text())["design"]
    solver = Solver()
    t_all = time.perf_counter()
    for k in range(64, len(design)):
        out = DATA / f"ext_{k:03d}.npz"
        if out.exists():
            continue
        rho, L = design[k]
        res = solver.solve(rho, L)
        np.savez(out, rho=rho, L=L, **res)
        gap = res["conductance"] / res["dual_conductance"] - 1
        print(f"ext {k}: rho {rho:.3f} L {L * 1e3:.3f} mm; Z primal {1 / res['conductance']:.6f}, "
              f"dual {1 / res['dual_conductance']:.6f} ohm; G_primal / G_dual - 1 = {gap:.2e}; "
              f"{res['primal_s']:.2f} + {res['dual_s']:.2f} s", flush=True)
    print(f"total {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
