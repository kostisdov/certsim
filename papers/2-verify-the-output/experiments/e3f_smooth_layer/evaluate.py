"""Evaluate the networks with and without the smoothing layer on the E3c test members (combined env).

For each test member: assemble the systems as E3e does (systems.Member; assembly
timed but excluded, as in E3e), build the two line smoothers (timed: the layer's
one-time setup), predict with each network on the GPU (timed, synchronized, after
a warm-up), apply k sweeps (timed), make the pair admissible
(certify_operator.admissible) and certify with fast_check. Variants:

  nodal k=0,1,2,5   E3c operator.pt, raw and with k post-hoc sweeps (no retraining)
  energy k=0        E3c operator_energy.pt, raw
  ft<K> k=K         operator fine-tuned through the K-sweep layer (train_layer.py)

Diagnostics of the remaining error e = (x - x*, s - s*) against the exact discrete
solution (cache.py), each in its own system's energy norm:
  ev, es            relative energy errors |e|^2 / E*;
  c1_v, c1_s        fraction of the error energy in the degree-1 space on the same grid
                    (the coarse space of E3e's p-multigrid), by A-orthogonal projection;
  c8_v, c8_s        the same for a much coarser space: piecewise-linear on every 8th grid
                    line in each direction (about 900 unknowns), a global, smooth space;
  p20_v, p20_s      fraction of the error energy left after 20 further homogeneous
                    sweeps (what the smoother cannot remove quickly).

    uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python evaluate.py test_in:0 ... test_out:7
Writes runs/<member>.json (recomputes all variants each time it is run).
"""

import json
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

from layer import HERE, Structure, System, fields_from_dofs
from train_layer import model_from

E3C = HERE.parent / "e3c_operator"
sys.path.insert(0, str(E3C))
from certify_operator import admissible, certify  # noqa: E402
from common import DEGREE  # noqa: E402
from systems import Member, coarse_prolongation  # noqa: E402
from train_operator import DEVICE, inputs  # noqa: E402

WEIGHTS = HERE / "results" / "weights"
POSTHOC_K = (0, 1, 2, 5)


def networks():
    nets = {"nodal": (E3C / "operator.pt", POSTHOC_K), "energy": (E3C / "operator_energy.pt", (0,))}
    for K in (1, 2, 5):
        f = WEIGHTS / f"operator_k{K}.pt"
        if f.exists():
            nets[f"ft{K}"] = (f, (K,))
    return nets


def vertex_cmap(m, system):
    """Column of coarse_prolongation(m, system) for each grid vertex (-1: none); same logic."""
    p = DEGREE
    nz, nr = len(m.z), len(m.r)
    vert_node = (p * np.arange(nz)[:, None] * m.shape[1] + p * np.arange(nr)[None, :]).ravel()
    fdof = np.full(m.n, -1)
    if system == "v":
        fdof[m.free] = np.arange(len(m.free))
        shaft_node = None
    else:
        fdof[m.own] = np.arange(len(m.own))
        shaft_node = m.m2d["shaft"].ravel() & ~m.m2d["axis"].ravel()
    vd = fdof[vert_node]
    cmap = np.full(len(vert_node), -1)
    sel = vd >= 0
    cmap[sel] = np.arange(sel.sum())
    nc = int(sel.sum())
    is_shaft = np.zeros(len(vert_node), bool)
    if shaft_node is not None:
        is_shaft = shaft_node[vert_node]
        cmap[is_shaft] = nc
        nc += 1
    return cmap, is_shaft, nc


def interp_lines(x, every):
    """Piecewise-linear interpolation (physical coordinate) from every `every`-th line to all lines."""
    keep = np.unique(np.append(np.arange(0, len(x), every), len(x) - 1))
    rows, cols, vals = [], [], []
    for j, t in enumerate(x):
        q = min(np.searchsorted(x[keep], t, side="right") - 1, len(keep) - 2)
        a = (t - x[keep[q]]) / (x[keep[q + 1]] - x[keep[q]])
        rows += [j, j]
        cols += [q, q + 1]
        vals += [1 - a, a]
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(x), len(keep)))


class Coarse:
    """A-orthogonal projections onto the degree-1 space (C1) and the every-8th-line space (C8)."""

    def __init__(self, m, A, system):
        P1 = coarse_prolongation(m, system)
        cmap, is_shaft, nc = vertex_cmap(m, system)
        assert nc == P1.shape[1]
        Qfull = sp.kron(interp_lines(m.z, 8), interp_lines(m.r, 8), format="csr")  # vertices x coarse vertices
        rows = np.nonzero((cmap >= 0) & ~is_shaft)[0]
        Q = sp.lil_matrix((nc, Qfull.shape[1] + (1 if is_shaft.any() else 0)))
        Q[cmap[rows], :Qfull.shape[1]] = Qfull[rows]
        if is_shaft.any():
            Q[nc - 1, Qfull.shape[1]] = 1.0  # the merged shaft unknown is its own coarse function
        Q = Q.tocsr()
        P8 = (P1 @ Q).tocsc()
        P8 = P8[:, np.nonzero(np.asarray(abs(P8).sum(axis=0)).ravel() > 0)[0]]
        self.A = A
        self.P = {"c1": P1.tocsr(), "c8": P8.tocsr()}
        self.Ac = {"c1": (P1.T @ A @ P1).tocsc(), "c8": (P8.T @ A @ P8).toarray()}
        import scipy.sparse.linalg as spla
        self.lu1 = spla.splu(self.Ac["c1"])
        w, V = np.linalg.eigh(self.Ac["c8"])
        keep = w > w.max() * 1e-13
        self.c8 = (V[:, keep], w[keep])
        self.n = {"c1": P1.shape[1], "c8": int(keep.sum())}

    def fractions(self, e):
        Ae = self.A @ e
        E = float(e @ Ae)
        r1 = self.P["c1"].T @ Ae
        f1 = float(r1 @ self.lu1.solve(r1)) / E
        r8 = self.c8[0].T @ (self.P["c8"].T @ Ae)
        f8 = float(np.sum(r8 ** 2 / self.c8[1])) / E
        return f1, f8


def persist(lgs, A, e, m_sweeps=20):
    z = e.copy()
    zero = np.zeros_like(e)
    for _ in range(m_sweeps):
        lgs.sweep(z, zero)
    return float(z @ (A @ z)) / float(e @ (A @ e))


def run(name, k, st, nets, stats, lay):
    tag = f"{name}_{k:03d}"
    d = np.load(E3C / "data" / f"{tag}.npz")
    rho, L = float(d["rho"]), float(d["L"])
    Zr = (float(d["Z_lo"]), float(d["Z_hi"]))
    z_true = 0.5 * (Zr[0] + Zr[1])
    t0 = time.perf_counter()
    m = Member(rho, L)
    t_asm = time.perf_counter() - t0
    system = System.from_member(st, m, tag)
    cv, cs = Coarse(m, system.Kff, "v"), Coarse(m, system.A, "s")
    X = inputs(np.array([rho]), np.array([L]), lay, stats).to(DEVICE)
    ref_pred = np.load(E3C / "predictions.npz")
    assert str(ref_pred[name + "_files"][k]) == f"{tag}.npz"
    rows, net_info = [], {}
    for net, (path, ks) in nets.items():
        model = model_from(path)
        model.eval()
        with torch.no_grad():
            model(X)  # warm-up
            if DEVICE == "mps":
                torch.mps.synchronize()
            t1 = time.perf_counter()
            y = model(X).cpu().numpy()[0]
            t_net = time.perf_counter() - t1
        v_pred, psi_pred = y[0] * stats["v_sd"], y[1] * stats["psi_sd"]
        info = dict(t_net=t_net)
        if net == "nodal":
            info["max_diff_vs_e3c_predictions"] = [float(np.abs(v_pred - ref_pred[name][k, 0]).max()),
                                                   float(np.abs(psi_pred - ref_pred[name][k, 1]).max())]
        net_info[net] = info
        for kk in ks:
            t1 = time.perf_counter()
            va, pa = admissible(m.spec, v_pred, psi_pred, m.m2d)
            x0, s0 = m.v_dofs(va), m.s_dofs(pa)
            x, s = system.forward(x0, s0, kk)
            t_layer = time.perf_counter() - t1
            v_c, psi_c = admissible(m.spec, *fields_from_dofs(st, system, x, s), m.m2d)
            rep, t_chk = certify(m.spec, m.r, m.z, v_c, psi_c)
            lo, hi = rep.impedance.lo, rep.impedance.hi
            ev, es, _, _ = system.energy_errors(x, s)
            ex, es_ = x - system.x_star, s - system.s_star
            c1v, c8v = cv.fractions(ex)
            c1s, c8s = cs.fractions(es_)
            row = dict(net=net, k=kk, Z_cert=[lo, hi], rel_width=(hi - lo) / z_true, eta=rep.eta.hi,
                       contains_truth=bool(lo <= z_true <= hi), overlaps_ref=bool(lo <= Zr[1] and Zr[0] <= hi),
                       ev=ev, es=es, c1_v=c1v, c1_s=c1s, c8_v=c8v, c8_s=c8s,
                       p20_v=persist(system.lv, system.Kff, ex), p20_s=persist(system.ls, system.A, es_),
                       t_net=t_net, t_layer=t_layer, check_s=t_chk)
            rows.append(row)
            print(f"{tag} {net:6s} k {kk}  width {row['rel_width']:.2e}  eta {row['eta']:.2e}  ev {ev:.1e}  es {es:.1e}  "
                  f"C1 {c1v:.2f}/{c1s:.2f}  C8 {c8v:.2f}/{c8s:.2f}  p20 {row['p20_v']:.2f}/{row['p20_s']:.2f}  "
                  f"t {t_net:.2f}+{t_layer:.2f} s  in {row['contains_truth']}", flush=True)
    res = dict(member=tag, rho=rho, L=L, Z_ref=list(Zr), Z_true=z_true, E_star=system.E_star, assemble_s=t_asm,
               setup_s=system.setup_s, coarse_dims=dict(v=cv.n, s=cs.n), nets=net_info, rows=rows)
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / f"{tag}.json").write_text(json.dumps(res, indent=1))


def main(args):
    lay = dict(np.load(E3C / "layout.npz"))
    meta0 = json.loads((E3C / "train_meta.json").read_text())
    stats = {key: meta0[key] for key in ("lr_mu", "lr_sd", "L_mu", "L_sd", "v_sd", "psi_sd")}
    st = Structure()
    nets = networks()
    print("networks:", list(nets), flush=True)
    for a in args:
        name, kk = a.split(":")
        run(name, int(kk), st, nets, stats, lay)


if __name__ == "__main__":
    main(sys.argv[1:])
