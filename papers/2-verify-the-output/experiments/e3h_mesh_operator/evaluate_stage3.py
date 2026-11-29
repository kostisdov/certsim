"""Stage 3 evaluation on the 12 in-range and 8 out-of-range test members (combined env).

Same procedure as evaluate_stage2.py (forward pass timed on the GPU, P and boundary values, relative
energy errors, float64 native interval (not rigorous), transfer route T + fast_check (rigorous),
contains-truth against E3c's reference), for Stage 3's weights; a spec may carry the Fourier modes of
the capacity variant. Also writes the per-member calibration loss of the evaluated weights (float64,
as in training), so the calibration loss reported with each model is that of the weights evaluated.

    uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python evaluate_stage3.py \
        NAME=WEIGHTS[:M1,M2] ...
Writes results/stage3/runs/<NAME>/<member>.json (+ .npz fields) and results/stage3/runs/<NAME>/calib.json.
"""

import sys
import time

import numpy as np
import torch
from neuralop.models import FNO

from hcommon import Mesh, certify
from stage2common import HERE, Stiffness, admissible_np, energy_loss_np, load_member, load_P, members, write_json
from train_tri import DEVICE, inputs

E3C = HERE.parent / "e3c_operator"
RUNS = HERE / "results" / "stage3" / "runs"
REPS = 5


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def load_model(path, modes):
    model = FNO(n_modes=modes, hidden_channels=32, in_channels=5, out_channels=2, n_layers=4,
                domain_padding=0.1).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))  # our own weights
    model.eval()
    return model


def main(specs):
    import json

    meta0 = json.loads((E3C / "train_meta.json").read_text())
    stats = {k: meta0[k] for k in ("lr_mu", "lr_sd", "L_mu", "L_sd", "v_sd", "psi_sd")}
    lay = dict(np.load(E3C / "layout.npz"))
    mesh, K = Mesh(), Stiffness()
    Pv, Pp, bc = load_P()
    mesh.T()
    mems = [load_member(f) for f in members("test_in") + members("test_out")]
    cal = [load_member(f) for f in members("calib")]
    assert len(mems) == 20 and len(cal) == 24
    X = inputs(np.array([m["rho"] for m in mems]), np.array([m["L"] for m in mems]), lay, stats).to(DEVICE)
    Xc = inputs(np.array([m["rho"] for m in cal]), np.array([m["L"] for m in cal]), lay, stats).to(DEVICE)
    for spec in specs:
        name, rest = spec.split("=")
        w, _, md = rest.partition(":")
        modes = tuple(int(x) for x in md.split(",")) if md else (48, 24)
        model = load_model(HERE / w, modes)

        def fields(x):
            with torch.no_grad():
                o = model(x)[0].cpu().double().numpy()  # two steps (see train_tri.Head)
            return admissible_np(Pv @ (o[0].ravel() * stats["v_sd"]), Pp @ (o[1].ravel() * stats["psi_sd"]), bc)

        crow = []
        for k, m in enumerate(cal):
            v, psi = fields(Xc[k:k + 1])
            lv, lp = energy_loss_np(v, psi, m, K.matrix("v", m["rho"], m["L"]), K.matrix("psi", m["rho"], m["L"]))
            crow.append(dict(member=m["tag"], energy_v=lv, energy_psi=lp, energy=lv + lp))
        ce = np.array([r["energy"] for r in crow])
        write_json(RUNS / name / "calib.json", dict(variant=name, weights=w, modes=list(modes), calib_energy_mean=float(ce.mean()),
                                                    calib_energy_max=float(ce.max()), per_member=crow))
        print(f"{name}: calibration energy loss mean {ce.mean():.4e} max {ce.max():.4e}", flush=True)
        with torch.no_grad():
            model(X[:1])
            sync()
        for k, m in enumerate(mems):
            t_net, t_head = [], []
            for _ in range(REPS):
                with torch.no_grad():
                    t0 = time.perf_counter()
                    out = model(X[k:k + 1])[0]
                    o = out.cpu().double().numpy()
                    sync()
                    t1 = time.perf_counter()
                v, psi = admissible_np(Pv @ (o[0].ravel() * stats["v_sd"]), Pp @ (o[1].ravel() * stats["psi_sd"]), bc)
                t2 = time.perf_counter()
                t_net.append(t1 - t0)
                t_head.append(t2 - t1)
            row = dict(variant=name, weights=w, modes=list(modes), member=m["tag"], rho=m["rho"], L=m["L"],
                       Z_true=m["Z_true"], net_s=float(np.median(t_net)), head_s=float(np.median(t_head)),
                       forward_s=float(np.median(np.array(t_net) + np.array(t_head))), fenicsx_s=m["fem_s"])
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
            print(f"{name:14s} {m['tag']:12s} width {rig['width']:9.3e} eta {rig['eta']:8.2e} contains {row['contains']} | "
                  f"f64 {row['native_f64']['width']:9.3e} | energy v {lv:.2e} psi {lp:.2e} | net {row['net_s']:.3f} "
                  f"head {row['head_s']:.4f} transfer {row['transfer_s']:.2f} check {row['check_s']:.2f} s", flush=True)
            write_json(RUNS / name / f"{m['tag']}.json", row)
            np.savez(RUNS / name / f"{m['tag']}.npz", v=v, psi=psi)
        del model


if __name__ == "__main__":
    main(sys.argv[1:])
