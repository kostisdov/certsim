"""Verify the smoothing layer's backward pass before training (combined env).

On one training member (train_000, cached systems):
 1. adjoint test of the layer's Jacobian J (homogeneous layer) for k = 1, 2, 5:
    <J d, w> against <d, J^T w> for random d, w;
 2. directional finite differences of the full loss path used in training
    (network-shaped full fields v, psi -> to_dofs -> SmoothLayer -> EnergyLoss),
    central differences at three step sizes along random directions; the loss is
    quadratic in the fields, so central differences are exact up to rounding;
 3. that to_dofs reproduces E3e's admissible + v_dofs / s_dofs, and that
    certify_operator.admissible leaves the layer's output unchanged.
Writes gradcheck.json.

    uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python gradcheck.py
"""

import json
import sys

import numpy as np
import torch

from layer import EnergyLoss, SmoothLayer, Structure, System, fields_from_dofs, index_tensors, to_dofs, HERE

sys.path.insert(0, str(HERE.parent / "e3c_operator"))
from certify_operator import admissible  # noqa: E402
from systems import Member  # noqa: E402

rng = np.random.default_rng(0)
st = Structure()
sysm = System.from_cache(st, "train_000")
idx = index_tensors(st)
out = {"member": "train_000", "setup_s": sysm.setup_s}

# 1. adjoint test
adj = []
for k in (1, 2, 5):
    for trial in range(3):
        dx, ds = rng.standard_normal(st.nv), rng.standard_normal(st.ns)
        wx, ws = rng.standard_normal(st.nv), rng.standard_normal(st.ns)
        Jx, Js = sysm.forward(dx, ds, k, homogeneous=True)
        gx, gs = sysm.adjoint(wx, ws, k)
        lhs, rhs = Jx @ wx + Js @ ws, dx @ gx + ds @ gs
        scale = np.sqrt((Jx @ Jx + Js @ Js) * (wx @ wx + ws @ ws))
        adj.append(dict(k=k, trial=trial, lhs=lhs, rhs=rhs, rel=abs(lhs - rhs) / scale))
        print(f"adjoint k {k}: <Jd,w> {lhs:.12e}  <d,J^T w> {rhs:.12e}  |diff|/(|Jd||w|) {adj[-1]['rel']:.1e}", flush=True)
out["adjoint"] = adj

# 2. finite differences on the training loss path
d = np.load(HERE.parent / "e3c_operator" / "data" / "train_000.npz")
v_base = d["v"].astype(np.float64)
psi_base = d["psi"].astype(np.float64)
# a network-like starting point: reference plus smooth and nodal perturbations
J, I = np.meshgrid(np.linspace(0, 1, st.shape[0]), np.linspace(0, 1, st.shape[1]), indexing="ij")
v0 = v_base + 1e-3 * np.sin(3 * J) * np.cos(2 * I) + 1e-4 * rng.standard_normal(st.shape)
p0 = psi_base * (1 + 1e-2 * np.cos(5 * J * I)) + 1e-6 * rng.standard_normal(st.shape)


def loss_of(v, p, k):
    x0, s0 = to_dofs(st, v, p, idx)
    xk, sk = SmoothLayer.apply(x0, s0, sysm, k)
    return EnergyLoss.apply(xk, sk, sysm)


fd = []
for k in (1, 2, 5):
    vt = torch.tensor(v0, requires_grad=True)
    pt = torch.tensor(p0, requires_grad=True)
    L = loss_of(vt, pt, k)
    L.backward()
    gv, gp = vt.grad.numpy(), pt.grad.numpy()
    for trial in range(2):
        dv = rng.standard_normal(st.shape) * 1e-4
        dp = rng.standard_normal(st.shape) * 1e-7
        lin = float((gv * dv).sum() + (gp * dp).sum())
        for eps in (1e-1, 1e-2, 1e-3):
            with torch.no_grad():
                Lp = loss_of(torch.tensor(v0 + eps * dv), torch.tensor(p0 + eps * dp), k).item()
                Lm = loss_of(torch.tensor(v0 - eps * dv), torch.tensor(p0 - eps * dp), k).item()
            fdv = (Lp - Lm) / (2 * eps)
            fd.append(dict(k=k, trial=trial, eps=eps, loss=float(L), fd=fdv, autograd=lin,
                           rel=abs(fdv - lin) / abs(lin)))
            print(f"FD k {k} eps {eps:.0e}: loss {float(L):.4e}  FD {fdv:.10e}  autograd {lin:.10e}  "
                  f"rel diff {fd[-1]['rel']:.1e}", flush=True)
out["finite_differences"] = fd

# 3. admissibility conventions
m = Member(float(d["rho"]), float(d["L"]))
va, pa = admissible(m.spec, v0, p0, m.m2d)
x_e3e, s_e3e = m.v_dofs(va), m.s_dofs(pa)
x_us, s_us = to_dofs(st, torch.tensor(v0), torch.tensor(p0), idx)
out["to_dofs_vs_e3e"] = dict(x=float(np.abs(x_us.numpy() - x_e3e).max()), s=float(np.abs(s_us.numpy() - s_e3e).max()))
xk, sk = sysm.forward(x_e3e, s_e3e, 2)
vf, pf = fields_from_dofs(st, sysm, xk, sk)
va2, pa2 = admissible(m.spec, vf, pf, m.m2d)
out["admissible_identity_on_output"] = dict(v=float(np.abs(va2 - vf).max()), psi=float(np.abs(pa2 - pf).max()))
out["fields_vs_member"] = dict(v=float(np.abs(m.v_full(xk) - vf).max()), psi=float(np.abs(m.psi_full(sk) - pf).max()))
print(json.dumps({k: out[k] for k in ("to_dofs_vs_e3e", "admissible_identity_on_output", "fields_vs_member")}))
out["max_adjoint_rel"] = max(a["rel"] for a in adj)
out["max_fd_rel"] = max(f["rel"] for f in fd)
(HERE / "gradcheck.json").write_text(json.dumps(out, indent=1))
