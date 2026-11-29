"""Stage 1 validation of the float64 triangle evaluator and the transfer route (certsim env).

(i)   Cell level: on rectangles split into two triangles, fields of total degree <= 3 (v in (r, z),
      psi in (s, z)) are representable both as tensor cubics (the checker's cell algebra) and as
      cubic triangles; compare the checker's exact (arb) cell integrals with p3.energy_v / energy_psi.
(ii)  Galerkin: E_v of FEniCSx's potential equals FEniCSx's own conductance (all members); the dual
      side is compared with FEniCSx's dual conductance (its quadrature, degree 12, is inexact
      for 1/s), and the evaluator's quadrature is checked for convergence.
(iii) Transfer route: on the in-range test members, the rigorous interval of the transferred fields
      (fast_check) against the native float64 interval on the triangles.

    uv run --project ../../../.. python validate.py          # writes results/validate.json
"""

import json
import time

import numpy as np
from flint import arb

import p3
from hcommon import HERE, Mesh, certify
from certsim.checker import _Basis, _Cell, _curl, _grad

rng = np.random.default_rng(0)


def checker_cell(r1, r2, z1, z2, sigma, fv, fpsi):
    """Checker's exact E_v and W_F on one cell for nodal functions fv(r, z), fpsi(s, z)."""
    p = 3
    basis = _Basis(p)
    R1, R2, Z1, Z2, sig = arb(r1), arb(r2), arb(z1), arb(z2), arb(sigma)
    cell = _Cell(R1, R2, Z1, Z2, sig, p)
    s1, s2 = r1 * r1, r2 * r2
    nv = [[fv(a / p, b / p) for a in range(p + 1)] for b in range(p + 1)]  # local coordinates of the cell
    npsi = [[fpsi(a / p, b / p) for a in range(p + 1)] for b in range(p + 1)]
    sv = _grad(basis.monomials([[arb(x) for x in row] for row in nv]), p, cell.hr, cell.hz, sig)
    F = _curl(basis.monomials([[arb(x) for x in row] for row in npsi]), p, R1, cell.hr, cell.hz,
              R1 * R1, R2 * R2 - R1 * R1)
    return float(cell.inner(sv, sv).mid()), float(cell.inner(F, F).mid())


def tri_cell(x1, x2, y1, y2, f):
    """Rectangle split into two triangles; P3 dofs of f (a function of the rectangle's local
    coordinates in [0, 1]^2, evaluated there exactly) at REF nodes. Returns vert (2, 3, 2), dofs, values."""
    vert = np.array([[(x1, y1), (x2, y1), (x2, y2)], [(x1, y1), (x2, y2), (x1, y2)]], float)
    loc = np.array([[(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 1), (0, 1)]], float)
    dofs = np.arange(20).reshape(2, 10)
    vals = np.empty(20)
    for c in range(2):
        x0, J = loc[c, 0], np.stack([loc[c, 1] - loc[c, 0], loc[c, 2] - loc[c, 0]], 1)
        for k, (X, Y) in enumerate(p3.REF):
            x, y = x0 + J @ (X, Y)
            vals[10 * c + k] = f(x, y)
    return vert, dofs, vals


def rand_poly(zero_at_x0=False):
    """Random polynomial of total degree <= 3 in the local coordinates (X, Y) of a cell."""
    c = rng.normal(size=10)

    def f(X, Y):
        val = sum(ci * X**a * Y**b for ci, (a, b) in zip(c, [(a, b) for a in range(4) for b in range(4 - a)]))
        return val
    if zero_at_x0:  # psi = s * q(s, z), q of total degree 2: vanishes on the axis
        c2 = rng.normal(size=6)

        def f(X, Y):  # noqa: F811
            return X * sum(ci * X**a * Y**b for ci, (a, b) in zip(c2, [(a, b) for a in range(3) for b in range(3 - a)]))
    return f


def part_i():
    cases = [("generic", 2e-3, 2.5e-3, -1e-3, -0.7e-3), ("thin in r at r = a", 1.25e-3, 1.25e-3 + 1e-9, 0.1e-3, 0.4e-3),
             ("thin in z", 3e-3, 3.25e-3, -1e-9, 0.0), ("near axis, thick", 1e-4, 1.1e-3, -2e-3, -1.75e-3),
             ("far field", 20e-3, 28e-3, -30e-3, -22e-3), ("axis cell", 0.0, 0.25e-3, -1e-3, -0.75e-3)]
    out = []
    for name, r1, r2, z1, z2 in cases:
        sigma = 0.25
        fv = rand_poly()
        fpsi = rand_poly(zero_at_x0=(r1 == 0.0))
        Ev_c, WF_c = checker_cell(r1, r2, z1, z2, sigma, fv, fpsi)
        vv, dv, xv = tri_cell(r1, r2, z1, z2, fv)
        vp, dp, xp = tri_cell(r1 * r1, r2 * r2, z1, z2, fpsi)
        Ev_t, _ = p3.energy_v(vv, dv, np.full(2, sigma), xv)
        WF_t, _ = p3.energy_psi(vp, dp, np.full(2, 1 / sigma), xp)
        WF_t2, _ = p3.energy_psi(vp, dp, np.full(2, 1 / sigma), xp, n=20, depth=8)
        row = dict(case=name, E_v_rel_diff=abs(Ev_t - Ev_c) / abs(Ev_c), W_F_rel_diff=abs(WF_t - WF_c) / abs(WF_c),
                   W_F_rel_diff_n20_depth8=abs(WF_t2 - WF_c) / abs(WF_c))
        print(row, flush=True)
        out.append(row)
    return out


def part_ii(mesh):
    rows = []
    for f in sorted((HERE / "data").glob("*.npz")):
        d = np.load(f)
        rho, L = float(d["rho"]), float(d["L"])
        t0 = time.perf_counter()
        b = mesh.evaluate(d["v"], d["psi"], rho, L)
        t_eval = time.perf_counter() - t0
        row = dict(member=f.stem, rho=rho, L=L, G_fenics=float(d["conductance"]), G_dual_fenics=float(d["dual_conductance"]),
                   E_v=b["E_v"], E_v_rel_diff=abs(b["E_v"] - float(d["conductance"])) / float(d["conductance"]),
                   dual_rel_diff=abs(b["Phi"] ** 2 / b["W_F"] - float(d["dual_conductance"])) / float(d["dual_conductance"]),
                   native=b, eval_s=t_eval)
        rows.append(row)
    # quadrature convergence of W_F on four members
    conv = []
    for f in sorted((HERE / "data").glob("test_in_*.npz"))[:4]:
        d = np.load(f)
        rho, L = float(d["rho"]), float(d["L"])
        a = mesh.evaluate(d["v"], d["psi"], rho, L)
        b = mesh.evaluate(d["v"], d["psi"], rho, L, n=16, depth=9)
        conv.append(dict(member=f.stem, W_F=a["W_F"], W_F_fine=b["W_F"], rel_diff=abs(a["W_F"] - b["W_F"]) / b["W_F"],
                         eta2=a["eta2"], eta2_fine=b["eta2"]))
        print(conv[-1], flush=True)
    return rows, conv


def part_iii(mesh):
    rows = []
    for f in sorted((HERE / "data").glob("test_in_*.npz")) + sorted((HERE / "data").glob("test_out_*.npz")):
        d = np.load(f)
        rho, L = float(d["rho"]), float(d["L"])
        ref = np.load(HERE.parent / "e3c_operator" / "data" / f.name)
        z_ref = (float(ref["Z_lo"]), float(ref["Z_hi"]))
        nat = mesh.evaluate(d["v"], d["psi"], rho, L)
        t0 = time.perf_counter()
        v, psi = mesh.to_tensor(d["v"], d["psi"], rho, L)
        t_tr = time.perf_counter() - t0
        rig = certify(rho, L, v, psi)
        dv = np.abs(v - ref["v"].astype(float)).max()
        row = dict(member=f.stem, rho=rho, L=L, Z_e3c_ref=z_ref, native_f64=dict(Z=nat["Z"], rel_width=nat["rel_width"], eta=nat["eta"]),
                   transfer=rig, transfer_s=t_tr,
                   transfer_contains_native=bool(rig["Z"][0] <= nat["Z"][0] and nat["Z"][1] <= rig["Z"][1]),
                   transfer_wider=bool(rig["rel_width"] >= nat["rel_width"]),
                   transfer_contains_ref=bool(rig["Z"][0] <= z_ref[1] and z_ref[0] <= rig["Z"][1]),
                   max_abs_v_minus_e3c_ref=float(dv))
        print(f"{f.stem}: native {nat['Z'][0]:.7f}-{nat['Z'][1]:.7f} (w {nat['rel_width']:.2e}, eta {nat['eta']:.2e}); "
              f"transfer {rig['Z'][0]:.7f}-{rig['Z'][1]:.7f} (w {rig['rel_width']:.2e}, eta {rig['eta']:.2e}); "
              f"ref {z_ref[0]:.7f}-{z_ref[1]:.7f}; max|v - ref| {dv:.1e}", flush=True)
        rows.append(row)
    return rows


def main():
    mesh = Mesh()
    t0 = time.perf_counter()
    mesh.T()
    print(f"transfer maps: {time.perf_counter() - t0:.1f} s; worst barycentric outside {mesh.T_worst}")
    res = dict(cell_level=part_i())
    rows, conv = part_ii(mesh)
    ev = [r["E_v_rel_diff"] for r in rows]
    du = [r["dual_rel_diff"] for r in rows]
    print(f"(ii) E_v vs FEniCSx conductance, rel diff max {max(ev):.2e}; dual vs FEniCSx max {max(du):.2e}")
    res.update(galerkin=dict(E_v_rel_diff_max=max(ev), dual_rel_diff_max=max(du), dual_rel_diff_median=float(np.median(du)),
                             native_rel_width=[min(r["native"]["rel_width"] for r in rows), max(r["native"]["rel_width"] for r in rows)],
                             eval_s_median=float(np.median([r["eval_s"] for r in rows])), rows=rows),
               quadrature_convergence=conv, transfer=part_iii(mesh), T_worst_outside=mesh.T_worst.tolist())
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "validate.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
