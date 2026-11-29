"""Stage 2 evaluation on the 12 in-range and 8 out-of-range test members (combined env).

For each variant (weights) and member: the FNO forward pass on the GPU (MPS, synchronized, after a
warm-up; including the copy to the CPU), then P and the boundary values (numpy, float64) -- the two
timed separately, median of REPS repetitions; then
  - the relative energy errors (FEniCSx stiffness, float64; the training loss),
  - the float64 native interval on the triangles (hcommon.Mesh.evaluate; NOT rigorous),
  - the transfer route: T (evaluate at the certificate nodes, boundary values) and fast_check, both
    timed; this interval is the rigorous one,
  - contains-truth against the E3c reference impedance (midpoint of its rigorous interval).
Widths are (Z_hi - Z_lo) / Z_true, as in E3c and Stage 0.

    uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python evaluate_stage2.py VARIANT=WEIGHTS ...
      (WEIGHTS: a path, or "e3c" for ../e3c_operator/operator.pt, i.e. Stage 0 (d), no retraining)
Writes results/stage2/runs/<variant>/<member>.json.
"""

import json
import sys
import time

import numpy as np
import torch

from hcommon import Mesh, certify
from stage2common import E3C, HERE, Stiffness, admissible_np, energy_loss_np, load_member, load_P, members, write_json
from train_tri import DEVICE, inputs, model_from

RUNS = HERE / "results" / "stage2" / "runs"
REPS = 5


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def main(specs):
    meta0 = json.loads((E3C / "train_meta.json").read_text())
    stats = {k: meta0[k] for k in ("lr_mu", "lr_sd", "L_mu", "L_sd", "v_sd", "psi_sd")}
    lay = dict(np.load(E3C / "layout.npz"))
    mesh, K = Mesh(), Stiffness()
    Pv, Pp, bc = load_P()
    mesh.T()
    pred_e3c = np.load(E3C / "predictions.npz")
    mems = [load_member(f) for f in members("test_in") + members("test_out")]
    for spec in specs:
        name, w = spec.split("=")
        model = model_from(E3C / "operator.pt" if w == "e3c" else HERE / w)
        model.eval()
        X = inputs(np.array([m["rho"] for m in mems]), np.array([m["L"] for m in mems]), lay, stats).to(DEVICE)
        with torch.no_grad():
            model(X[:1])
            sync()
        for k, m in enumerate(mems):
            t_net, t_head = [], []
            for _ in range(REPS):
                with torch.no_grad():
                    t0 = time.perf_counter()
                    out = model(X[k:k + 1])[0]
                    o = out.cpu().double().numpy()  # two steps (see train_tri.Head)
                    sync()
                    t1 = time.perf_counter()
                v, psi = admissible_np(Pv @ (o[0].ravel() * stats["v_sd"]), Pp @ (o[1].ravel() * stats["psi_sd"]), bc)
                t2 = time.perf_counter()
                t_net.append(t1 - t0)
                t_head.append(t2 - t1)
            row = dict(variant=name, weights=w, member=m["tag"], rho=m["rho"], L=m["L"], Z_true=m["Z_true"],
                       net_s=float(np.median(t_net)), head_s=float(np.median(t_head)),
                       forward_s=float(np.median(np.array(t_net) + np.array(t_head))),
                       fenicsx_s=m["fem_s"], fenicsx_primal_s=m["primal_s"], fenicsx_dual_s=m["dual_s"])
            if w == "e3c":  # the fresh prediction must equal E3c's stored one
                setname = "test_in" if m["tag"].startswith("test_in") else "test_out"
                idx = int(m["tag"].split("_")[-1])
                ref = pred_e3c[setname][idx].astype(float)
                row["max_diff_vs_e3c_predictions"] = float(np.abs(o * np.array([stats["v_sd"], stats["psi_sd"]])[:, None, None] - ref).max())
            lv, lp = energy_loss_np(v, psi, m, K.matrix("v", m["rho"], m["L"]), K.matrix("psi", m["rho"], m["L"]))
            row.update(energy_v=lv, energy_psi=lp, energy=lv + lp)
            nat = mesh.evaluate(v, psi, m["rho"], m["L"])
            row["native_f64"] = dict(Z=list(nat["Z"]), width=(nat["Z"][1] - nat["Z"][0]) / m["Z_true"], eta=nat["eta"],
                                     eta2=nat["eta2"], E_v=nat["E_v"], W_F=nat["W_F"])
            t0 = time.perf_counter()
            vt, pt = mesh.to_tensor(v, psi, m["rho"], m["L"])
            t1 = time.perf_counter()
            rig = certify(m["rho"], m["L"], vt, pt)
            t2 = time.perf_counter()
            rig["width"] = (rig["Z"][1] - rig["Z"][0]) / m["Z_true"]
            row.update(rigorous=rig, transfer_s=t1 - t0, check_s=t2 - t1,
                       contains=bool(rig["Z"][0] <= m["Z_true"] <= rig["Z"][1]))
            print(f"{name:10s} {m['tag']:12s} width {rig['width']:9.3e} eta {rig['eta']:8.2e} contains {row['contains']} | "
                  f"f64 {row['native_f64']['width']:9.3e} | energy v {lv:.2e} psi {lp:.2e} | net {row['net_s']:.3f} "
                  f"head {row['head_s']:.4f} transfer {row['transfer_s']:.2f} check {row['check_s']:.2f} s", flush=True)
            write_json(RUNS / name / f"{m['tag']}.json", row)
            np.savez(RUNS / name / f"{m['tag']}.npz", v=v, psi=psi)  # admissible triangle dofs (for stage2_diag.py)


if __name__ == "__main__":
    main(sys.argv[1:])
