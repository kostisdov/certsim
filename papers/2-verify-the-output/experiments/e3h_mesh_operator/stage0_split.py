"""Stage 0 supplement: which field limits the operator's width on the triangles? The e3c nodal-loss
prediction of one field (through P) paired with FEniCSx's field for the other, transfer route.

    uv run --project ../../../.. python stage0_split.py      # writes results/stage0_split.json
"""

import json
import time

import numpy as np

from hcommon import E3C, Mesh
from stage0 import OUT, load_member, row_tri


def main(members=(0, 3, 4, 6)):
    mesh = Mesh()
    Pv, Pp = mesh.P()
    pred = np.load(E3C / "predictions.npz")
    rows = []
    for k in members:
        ref, fem = load_member("test_in", k)
        rho, L = float(ref["rho"]), float(ref["L"])
        z_true = 0.5 * (float(ref["Z_lo"]) + float(ref["Z_hi"]))
        v_op = Pv @ pred["test_in"][k, 0].astype(float).ravel()
        p_op = Pp @ pred["test_in"][k, 1].astype(float).ravel()
        for tag, v, p in (("operator v, FEniCSx psi", v_op, fem["psi"]), ("FEniCSx v, operator psi", fem["v"], p_op)):
            r = row_tri(tag, mesh, rho, L, v, p, z_true, time.perf_counter())
            r.update(member=k, width=(r["rigorous"]["Z"][1] - r["rigorous"]["Z"][0]) / z_true)
            nat = mesh.evaluate(*mesh.admissible_tri(v, p), rho, L)
            # relative energy errors against the FEniCSx pair (float64, non-rigorous)
            r["E_v_minus_G"] = nat["E_v"] - float(fem["conductance"])
            r["W_F_minus_Phi"] = nat["W_F"] - nat["Phi"]
            print(f"test_in {k} {tag:26s} certified width {r['width']:.2e} eta {r['rigorous']['eta']:.2e}", flush=True)
            rows.append(r)
    (OUT / "stage0_split.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
