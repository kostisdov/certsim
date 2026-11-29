"""Correct surrogate fields with a few iterations of an iterative solver, then certify (certsim env).

For one E3c test member: assemble our solver's two systems (systems.Member),
time the direct solve, and from each starting point

  zero      boundary values only (v = Dirichlet data, psi = 0),
  nodal     the Fourier neural operator trained with the nodal loss,
  energy    the same operator after energy-loss fine-tuning,
  reduced   the reduced-order surrogate (POD coefficients from a small network),

run each method for k iterations on the potential system, then k iterations on
the stream-function system (right-hand side from the corrected potential,
started from the surrogate's own stream function). Methods: "lgs", symmetric
line Gauss-Seidel alone (one iteration = one symmetric sweep); "pcg_pmg", CG
preconditioned by a two-level p-multigrid cycle (line sweep, exact coarse
correction on the degree-1 space of the same grid, line sweep). Then make the pair admissible
exactly as ../e3c_operator/certify_operator.admissible, and certify with
fast_check. Writes runs/<member>.json.

    uv run --project ../../../.. --with pyamg python correct.py test_in:0 test_out:3   # skips members already in runs/
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E3C = HERE.parent / "e3c_operator"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(E3C))
from certify_operator import admissible, certify  # noqa: E402
from systems import PMG, LineGS, Member, pcg  # noqa: E402

# the first three in-range members were also run with lgs up to 200 sweeps (pilot)
KS = {"lgs": [0, 1, 2, 5, 10, 20, 50], "pcg_pmg": [0, 1, 2, 3, 5, 10, 20]}
METHODS = ("lgs", "pcg_pmg")


class Pre:
    """Preconditioner as an object with @, for systems.pcg."""

    def __init__(self, f):
        self.f = f

    def __matmul__(self, r):
        return self.f(r)


def starts(name, k, m):
    preds = {"nodal": np.load(E3C / "predictions.npz"), "energy": np.load(E3C / "predictions_energy.npz"),
             "reduced": np.load(HERE / "reduced_predictions.npz")}
    out = {"zero": (m.vD.reshape(m.shape), np.zeros(m.shape))}
    for tag, p in preds.items():
        assert str(p[name + "_files"][k]) == f"{name}_{k:03d}.npz"
        x = p[name][k]
        out[tag] = (x[0], x[1])
    return out


def run(name, k, methods=METHODS, ks=KS, start_tags=None):
    d = np.load(E3C / "data" / f"{name}_{k:03d}.npz")
    rho, L = float(d["rho"]), float(d["L"])
    Zr = (float(d["Z_lo"]), float(d["Z_hi"]))
    z_true = 0.5 * (Zr[0] + Zr[1])
    m = Member(rho, L)
    v_dir, psi_dir, t_dir = m.direct()
    rep, t_chk = certify(m.spec, m.r, m.z, v_dir, psi_dir)
    direct = dict(times=t_dir, check_s=t_chk, Z_cert=[rep.impedance.lo, rep.impedance.hi], eta=rep.eta.hi,
                  rel_width=(rep.impedance.hi - rep.impedance.lo) / z_true)
    print(f"{name} {k}: rho {rho:.2f} L {L * 1e3:.2f} mm; direct {t_dir['total']:.1f} s, width {direct['rel_width']:.1e}",
          flush=True)
    xv_dir = v_dir.ravel()[m.free]
    Ev = float(np.sqrt(xv_dir @ (m.Kff @ xv_dir)))

    # method setup (timed); the two-level preconditioner reuses the line smoothers
    lv, ls = LineGS(m.Kff, m.v_lines), LineGS(m.A, m.s_lines)
    pv, ps = PMG(m, "v", smoother=lv), PMG(m, "s", smoother=ls)
    setup = {"lgs": lv.setup_s + ls.setup_s}
    setup["pcg_pmg"] = setup["lgs"] + pv.setup_s + ps.setup_s
    solvers = {"lgs": (lambda b, x0, kk: lv.run(b, x0, kk)[:2], lambda b, x0, kk: ls.run(b, x0, kk)[:2]),
               "pcg_pmg": (lambda b, x0, kk: pcg(m.Kff, b, x0, pv, kk)[:2],
                           lambda b, x0, kk: pcg(m.A, b, x0, ps, kk)[:2])}

    rows = []
    for tag, (v0, psi0) in starts(name, k, m).items():
        if start_tags and tag not in start_tags:
            continue
        va, pa = admissible(m.spec, v0, psi0, m.m2d)
        x0, s0 = m.v_dofs(va), m.s_dofs(pa)
        for meth in methods:
            sv, ss = solvers[meth]
            xs, tv = sv(m.bv, x0, ks[meth])
            for kk in ks[meth]:
                v = m.v_full(xs[kk])
                if kk == 0:
                    s, ts = s0, {0: 0.0}
                else:
                    t0 = time.perf_counter()
                    b = m.s_rhs(v)
                    t_rhs = time.perf_counter() - t0
                    sd, ts = ss(b, s0, [kk])
                    s = sd[kk]
                    ts = {kk: ts[kk] + t_rhs}
                v_c, psi_c = admissible(m.spec, v, m.psi_full(s), m.m2d)
                rep, t_chk = certify(m.spec, m.r, m.z, v_c, psi_c)
                lo, hi = rep.impedance.lo, rep.impedance.hi
                e = xs[kk] - xv_dir
                row = dict(start=tag, method=meth, k=kk, Z_cert=[lo, hi], rel_width=(hi - lo) / z_true,
                           eta=rep.eta.hi, contains_truth=bool(lo <= z_true <= hi),
                           overlaps_ref=bool(lo <= Zr[1] and Zr[0] <= hi),
                           v_energy_err=float(np.sqrt(max(e @ (m.Kff @ e), 0.0)) / Ev),
                           t_v=tv[kk], t_psi=ts[kk], t_iter=tv[kk] + ts[kk], check_s=t_chk)
                rows.append(row)
                print(f"  {tag:7s} {meth:8s} k {kk:4d}  width {row['rel_width']:.2e}  eta {row['eta']:.1e}  "
                      f"v-err {row['v_energy_err']:.1e}  t {row['t_iter']:.2f} s  in {row['contains_truth']}",
                      flush=True)
    res = dict(member=f"{name}_{k:03d}", rho=rho, L=L, Z_ref=list(Zr), Z_true=z_true, assemble_s=m.assemble_s,
               direct=direct, setup=setup, ks=ks, rows=rows)
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / f"{name}_{k:03d}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    for arg in sys.argv[1:]:  # e.g. test_in:3 test_out:0
        name, kk = arg.split(":")
        if not (HERE / "runs" / f"{name}_{int(kk):03d}.json").exists():
            run(name, int(kk))
