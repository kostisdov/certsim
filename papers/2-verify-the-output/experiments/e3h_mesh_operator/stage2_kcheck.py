"""Stage 2 check of the exported stiffness matrices (certsim or PyTorch env; numpy/scipy only).

For all 108 members: v*^T K_v v* against FEniCSx's conductance (V^2 G), psi*^T K_psi psi* against
V^2 G_dual (= W_F of FEniCSx's dual field, W_F = V Phi at the optimal shaft value); Galerkin
orthogonality (K_v v* and K_psi psi* vanish on free dofs; the shaft rows of K_psi psi* sum to
2 pi V, the optimality of the shaft value). Then the energy loss of E3c's nodal operator mapped
through P (Stage 0 (d)) on the calibration and test members: the starting point of training.

    uv run --project ../../../.. python stage2_kcheck.py      # writes results/stage2_kcheck.json
"""

import numpy as np

from stage2common import E3C, HERE, VOLT, Stiffness, admissible_np, energy_loss_np, load_P, load_member, members, write_json


def main():
    K = Stiffness()
    Pv, Pp, bc = load_P()
    n = Pv.shape[0]
    free_v = np.ones(n, bool)
    free_v[bc["el_v"]] = free_v[bc["gr_v"]] = False
    free_p = np.ones(n, bool)
    free_p[bc["axis_p"]] = free_p[bc["shaft_p"]] = False
    rows = []
    for name in ("train", "calib", "test_in", "test_out"):
        for f in members(name):
            m = load_member(f)
            Kv, Kp = K.matrix("v", m["rho"], m["L"]), K.matrix("psi", m["rho"], m["L"])
            rv, rp = Kv @ m["v"], Kp @ m["psi"]
            Ev, Wp = m["v"] @ rv, m["psi"] @ rp
            rows.append(dict(member=m["tag"], E_v_rel_diff=abs(Ev / (VOLT**2 * m["G"]) - 1),
                             W_F_rel_diff=abs(Wp / (VOLT**2 * m["G_dual"]) - 1),
                             res_v_free_rel=float(np.abs(rv[free_v]).max() / np.abs(rv).max()),
                             res_psi_free_rel=float(np.abs(rp[free_p]).max() / np.abs(rp).max()),
                             shaft_sum_over_2piV=float(rp[bc["shaft_p"]].sum() / (2 * np.pi * VOLT))))
    worst = {k: float(max(r[k] for r in rows)) for k in ("E_v_rel_diff", "W_F_rel_diff", "res_v_free_rel", "res_psi_free_rel")}
    worst["shaft_sum_over_2piV_range"] = [min(r["shaft_sum_over_2piV"] for r in rows), max(r["shaft_sum_over_2piV"] for r in rows)]
    print(worst)

    pred = np.load(E3C / "predictions.npz")
    start = []
    for name in ("calib", "test_in", "test_out"):
        for k, fn in enumerate(pred[name + "_files"]):
            m = load_member(HERE / "data" / str(fn))
            v, psi = admissible_np(Pv @ pred[name][k, 0].astype(float).ravel(), Pp @ pred[name][k, 1].astype(float).ravel(), bc)
            lv, lp = energy_loss_np(v, psi, m, K.matrix("v", m["rho"], m["L"]), K.matrix("psi", m["rho"], m["L"]))
            start.append(dict(member=m["tag"], loss_v=lv, loss_psi=lp, loss=lv + lp))
            print(f"{m['tag']}: relative energy error v {lv:.3e}  psi {lp:.3e}", flush=True)
    write_json(HERE / "results" / "stage2_kcheck.json", dict(worst=worst, rows=rows, e3c_nodal_mapped=start))


if __name__ == "__main__":
    main()
