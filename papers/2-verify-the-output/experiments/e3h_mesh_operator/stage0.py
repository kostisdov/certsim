"""Stage 0 of E3h: is the e3c operator's failure geometric (thin domain-spanning cells) or a matter
of accuracy? No training (certsim env).

stats: the nodal errors of the e3c operator trained with the nodal loss (predictions.npz, boundary
       values imposed as in certify_operator.admissible) on the 12 in-range test members: RMS,
       median, quantiles per field, and the normalized variogram gamma(d) / var against the
       physical distance d between node pairs along grid lines (index lags 1 ... 512), which
       separates a white (node-to-node) component from a correlated one.
run:   on four in-range test members, perturbed reference fields, certified:
  a  white Gaussian noise of the e3c RMS at the active nodes of the tensor certificate grid;
  b  the same noise at the cubic dofs of the graded triangle mesh (base: FEniCSx's P3 fields), then
     the transfer route (evaluate at the tensor nodes, impose boundary values, fast_check);
  c  Gaussian-correlated noise (one random smooth field, 1/e length ell) of the same RMS, evaluated
     on both (tensor nodes; triangle dofs -> transfer);
  e  a mixture closest to the measured error: white with the variogram's nugget fraction (node
     pairs closer than 10 nm) plus correlated over 0.5 mm for the rest, same total RMS;
  c' the same smooth noise on the tensor grid, tapered linearly to zero within 0.25 mm of the
     electrode and shaft (where the imposed boundary values meet 1 nm cells);
  f  diagnostics: the e3c prediction with reference values substituted on the nodes within 10 um
     of the electrode and shaft, or within 10 um of any graded line (r = a, z = 0, z = L);
  d  the e3c operator's own predictions (nodal and energy loss) sampled at the triangle dofs by
     bilinear interpolation on the node lattice (v in (r, z), psi in (s, z)), boundary values
     imposed, transfer route; the reference fields through the same map give its floor.
Every row reports the rigorous transfer-route interval (fast_check) and, for triangle fields, the
non-rigorous float64 interval computed on the triangles themselves.

    uv run --project ../../../.. python stage0.py stats
    uv run --project ../../../.. python stage0.py run [members=0,3,4,6] [seeds=2]
"""

import json
import sys
import time

import numpy as np

from hcommon import E3C, HERE, SHAPE, Mesh, admissible, certify, grid_for, masks_for, nodes, spec_for

OUT = HERE / "results"
ELL_MIX = 0.5e-3


def load_member(name, k):
    ref = np.load(E3C / "data" / f"{name}_{k:03d}.npz")
    fem = np.load(HERE / "data" / f"{name}_{k:03d}.npz")
    return ref, fem


def free_masks(m):
    return (m["active"] & ~(m["electrode"] | m["ground"]), m["active"] & ~(m["axis"] | m["shaft"]))


def errors(k, pred):
    ref, _ = load_member("test_in", k)
    rho, L = float(ref["rho"]), float(ref["L"])
    m = masks_for(L)
    v, psi = admissible(spec_for(rho, L), pred["test_in"][k, 0], pred["test_in"][k, 1], m)
    return v - ref["v"].astype(float), psi - ref["psi"].astype(float), m, ref, L


def variogram(e, free, xn, zn, lags=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512)):
    """Pairs along z-lines and r-lines at index lags; returns distances and squared increments."""
    ds, g = [], []
    for k in lags:
        for axis in (0, 1):
            if axis == 0:
                ok = free[:-k, :] & free[k:, :]
                d = np.broadcast_to((zn[k:] - zn[:-k])[:, None], ok.shape)
                de = e[k:, :] - e[:-k, :]
            else:
                ok = free[:, :-k] & free[:, k:]
                d = np.broadcast_to((xn[k:] - xn[:-k])[None, :], ok.shape)
                de = e[:, k:] - e[:, :-k]
            ds.append(d[ok])
            g.append(0.5 * de[ok] ** 2)
    return np.concatenate(ds), np.concatenate(g)


def cmd_stats():
    pred = np.load(E3C / "predictions.npz")
    r_lines, _ = grid_for(3e-3)
    rn, sn = nodes(r_lines), nodes(r_lines**2)
    bins = np.array([0, 1e-8, 1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1])
    per, pooled = [], {"v": [], "psi": []}
    vg = {"v": [[] for _ in bins[:-1]], "psi": [[] for _ in bins[:-1]]}
    var_all = {"v": [], "psi": []}
    for k in range(12):
        ev, ep, m, ref, L = errors(k, pred)
        _, zl = grid_for(L)
        zn = nodes(zl)
        fv, fp = free_masks(m)
        row = dict(member=k, psi_shaft_ref=float(ref["psi"][m["shaft"]][0]))
        for name, e, f, xn in (("v", ev, fv, rn), ("psi", ep, fp, sn)):
            x = e[f]
            pooled[name].append(x)
            row[name] = dict(rms=float(np.sqrt(np.mean(x**2))), median_abs=float(np.median(np.abs(x))),
                             p99_abs=float(np.percentile(np.abs(x), 99)), max_abs=float(np.abs(x).max()), mean=float(x.mean()))
            xr = rn if name == "v" else np.sqrt(sn)
            d, g = variogram(e, f, xr, zn)
            var_all[name].append(np.var(x))
            idx = np.digitize(d, bins) - 1
            for b in range(len(bins) - 1):
                sel = idx == b
                if sel.any():
                    vg[name][b].append((g[sel].sum(), sel.sum()))
        per.append(row)
        print(row, flush=True)
    out = dict(per_member=per, pooled={}, variogram={})
    for name in ("v", "psi"):
        x = np.concatenate(pooled[name])
        var = float(np.mean(var_all[name]))
        out["pooled"][name] = dict(rms=float(np.sqrt(np.mean(x**2))), std=float(x.std()), median_abs=float(np.median(np.abs(x))),
                                   p99_abs=float(np.percentile(np.abs(x), 99)), max_abs=float(np.abs(x).max()), n=int(x.size))
        rows = []
        for b in range(len(bins) - 1):
            if vg[name][b]:
                s = sum(a for a, _ in vg[name][b])
                n = sum(c for _, c in vg[name][b])
                rows.append(dict(d_lo=float(bins[b]), d_hi=float(bins[b + 1]), gamma_over_var=float(s / n / var), pairs=int(n)))
        out["variogram"][name] = rows
        print(name, out["pooled"][name])
        for r_ in rows:
            print(f"   d in [{r_['d_lo']:.0e}, {r_['d_hi']:.0e}) m: gamma/var {r_['gamma_over_var']:.3f}  ({r_['pairs']} pairs)")
    OUT.mkdir(exist_ok=True)
    (OUT / "stage0_stats.json").write_text(json.dumps(out, indent=1))


# --- noise -------------------------------------------------------------------------

class SmoothField:
    """Random smooth field with covariance exp(-d^2 / (2 lg^2)), unit variance (random Fourier
    features, M terms), lg = ell / sqrt(2) so that the correlation falls to 1/e at distance ell."""

    def __init__(self, ell, rng, M=2000):
        lg = ell / np.sqrt(2)
        self.k = rng.normal(size=(M, 2)) / lg
        self.ph = rng.uniform(0, 2 * np.pi, M)
        self.M = M

    def __call__(self, x):
        out = np.empty(len(x))
        for s in range(0, len(x), 20000):
            out[s:s + 20000] = np.sqrt(2 / self.M) * np.cos(x[s:s + 20000] @ self.k.T + self.ph).sum(1)
        return out


TAPER = 0.25e-3


def dist_catheter(x, L):
    """Distance from points (r, z) to the electrode and shaft (r <= a, z >= 0)."""
    a = 1.25e-3
    r, z = x[:, 0], x[:, 1]
    return np.where(z >= 0, np.maximum(r - a, 0), np.where(r <= a, -z, np.hypot(r - a, z)))


def graded_band(x, L, w=10e-6):
    """Nodes within w of a graded grid line (r = a, z = 0, z = L): the lines along which the thin cells lie."""
    a = 1.25e-3
    r, z = x[:, 0], x[:, 1]
    return (np.abs(r - a) < w) | (np.abs(z) < w) | (np.abs(z - L) < w)


def tensor_points(L):
    r_lines, z_lines = grid_for(L)
    rn, zn, sn = nodes(r_lines), nodes(z_lines), nodes(r_lines**2)
    Rv, Zv = np.meshgrid(rn, zn)
    Rp = np.meshgrid(np.sqrt(sn), zn)[0]
    return np.stack([Rv.ravel(), Zv.ravel()], 1), np.stack([Rp.ravel(), Zv.ravel()], 1)


def tri_points(mesh, L):
    pv = mesh.dofxy_v.copy()
    pp = mesh.dofxy_p.copy()
    pv[:, 1] = mesh.zmap(pv[:, 1], L)
    pp[:, 1] = mesh.zmap(pp[:, 1], L)
    pp[:, 0] = np.sqrt(np.maximum(pp[:, 0], 0))
    return pv, pp


def row_tensor(tag, rho, L, v, psi, z_true, t0):
    v, psi = admissible(spec_for(rho, L), v, psi, masks_for(L))
    rig = certify(rho, L, v, psi)
    return dict(case=tag, rigorous=rig, contains=bool(rig["Z"][0] <= z_true <= rig["Z"][1]), s=time.perf_counter() - t0)


def row_tri(tag, mesh, rho, L, v, psi, z_true, t0):
    v, psi = mesh.admissible_tri(v, psi)
    nat = mesh.evaluate(v, psi, rho, L)
    vt, pt = mesh.to_tensor(v, psi, rho, L)
    rig = certify(rho, L, vt, pt)
    return dict(case=tag, rigorous=rig, native_f64=dict(Z=nat["Z"], rel_width=nat["rel_width"], eta=nat["eta"]),
                contains=bool(rig["Z"][0] <= z_true <= rig["Z"][1]), s=time.perf_counter() - t0)


def cmd_run(members=(0, 3, 4, 6), seeds=2, ells=None):
    st = json.loads((OUT / "stage0_stats.json").read_text())
    sig_v, sig_p = st["pooled"]["v"]["rms"], st["pooled"]["psi"]["rms"]
    ells = ells or [1e-3, 0.3e-3]
    wv = st["variogram"]["v"][0]["gamma_over_var"]  # nugget fraction (pairs closer than 10 nm)
    wp = st["variogram"]["psi"][0]["gamma_over_var"]
    mesh = Mesh()
    Pv, Pp = mesh.P()
    pred = np.load(E3C / "predictions.npz")
    pred_e = np.load(E3C / "predictions_energy.npz")
    rows = []
    for k in members:
        ref, fem = load_member("test_in", k)
        rho, L = float(ref["rho"]), float(ref["L"])
        z_true = 0.5 * (float(ref["Z_lo"]) + float(ref["Z_hi"]))
        vR, pR = ref["v"].astype(float), ref["psi"].astype(float)
        vF, pF = fem["v"], fem["psi"]
        xt_v, xt_p = tensor_points(L)
        tap_v = np.minimum(1, dist_catheter(xt_v, L) / TAPER).reshape(SHAPE)
        tap_p = np.minimum(1, dist_catheter(xt_p, L) / TAPER).reshape(SHAPE)
        near_v = (dist_catheter(xt_v, L) < 10e-6).reshape(SHAPE)
        near_p = (dist_catheter(xt_p, L) < 10e-6).reshape(SHAPE)
        band_v = graded_band(xt_v, L).reshape(SHAPE)
        band_p = graded_band(xt_p, L).reshape(SHAPE)
        xm_v, xm_p = tri_points(mesh, L)
        res = []

        def add(r_):
            r_.update(member=k, rho=rho, L=L, Z_true=z_true)
            for key in ("rigorous", "native_f64"):
                if key in r_:
                    Z = r_[key]["Z"]
                    r_[key]["width"] = (Z[1] - Z[0]) / z_true  # relative to the true impedance (as in e3c)
            w = r_["rigorous"]["width"]
            nat = r_.get("native_f64")
            print(f"test_in {k} {r_['case']:44s} width {w:9.2e} eta {r_['rigorous']['eta']:8.2e} contains {r_['contains']}"
                  + (f" | float64 on triangles: width {nat['width']:9.2e} eta {nat['eta']:8.2e}" if nat else "")
                  + f"  ({r_['s']:.1f} s)", flush=True)
            res.append(r_)

        add(row_tensor("reference, tensor", rho, L, vR, pR, z_true, time.perf_counter()))
        add(row_tri("FEniCSx P3, triangles", mesh, rho, L, vF, pF, z_true, time.perf_counter()))
        for seed in range(seeds):
            rng = np.random.default_rng(100 * k + seed)
            t0 = time.perf_counter()
            add(row_tensor(f"a white, tensor (seed {seed})", rho, L, vR + sig_v * rng.normal(size=SHAPE),
                           pR + sig_p * rng.normal(size=SHAPE), z_true, t0))
            t0 = time.perf_counter()
            add(row_tri(f"b white, triangles (seed {seed})", mesh, rho, L, vF + sig_v * rng.normal(size=vF.shape),
                        pF + sig_p * rng.normal(size=pF.shape), z_true, t0))
            # mixture closest to the measured e3c error: a white part with the nugget variance at node
            # spacings below 10 nm (gamma / var there), the rest correlated over ELL_MIX
            t0 = time.perf_counter()
            fv_, fp_ = SmoothField(ELL_MIX, rng), SmoothField(ELL_MIX, rng)
            nv_t = sig_v * (np.sqrt(wv) * rng.normal(size=SHAPE) + np.sqrt(1 - wv) * fv_(xt_v).reshape(SHAPE))
            np_t = sig_p * (np.sqrt(wp) * rng.normal(size=SHAPE) + np.sqrt(1 - wp) * fp_(xt_p).reshape(SHAPE))
            add(row_tensor(f"e mixture, tensor (seed {seed})", rho, L, vR + nv_t, pR + np_t, z_true, t0))
            t0 = time.perf_counter()
            nv_m = sig_v * (np.sqrt(wv) * rng.normal(size=vF.shape) + np.sqrt(1 - wv) * fv_(xm_v))
            np_m = sig_p * (np.sqrt(wp) * rng.normal(size=pF.shape) + np.sqrt(1 - wp) * fp_(xm_p))
            add(row_tri(f"e mixture, triangles (seed {seed})", mesh, rho, L, vF + nv_m, pF + np_m, z_true, t0))
            for ell in ells:
                fv_, fp_ = SmoothField(ell, rng), SmoothField(ell, rng)
                t0 = time.perf_counter()
                nv_t, np_t = sig_v * fv_(xt_v).reshape(SHAPE), sig_p * fp_(xt_p).reshape(SHAPE)
                add(row_tensor(f"c corr {ell * 1e3:g} mm, tensor (seed {seed})", rho, L, vR + nv_t, pR + np_t, z_true, t0))
                t0 = time.perf_counter()
                add(row_tensor(f"c corr {ell * 1e3:g} mm, tensor, tapered (seed {seed})", rho, L, vR + nv_t * tap_v,
                               pR + np_t * tap_p, z_true, t0))
                t0 = time.perf_counter()
                add(row_tri(f"c corr {ell * 1e3:g} mm, triangles (seed {seed})", mesh, rho, L, vF + sig_v * fv_(xm_v),
                            pF + sig_p * fp_(xm_p), z_true, t0))
        t0 = time.perf_counter()
        add(row_tri("d reference -> P -> triangles", mesh, rho, L, Pv @ vR.ravel(), Pp @ pR.ravel(), z_true, t0))
        for tag, pr in (("nodal", pred), ("energy", pred_e)):
            assert str(pr["test_in_files"][k]) == f"test_in_{k:03d}.npz"
            t0 = time.perf_counter()
            add(row_tensor(f"d FNO {tag} loss, tensor", rho, L, pr["test_in"][k, 0], pr["test_in"][k, 1], z_true, t0))
            if tag == "nodal":
                for what, mv, mp in (("electrode/shaft layer (10 um)", near_v, near_p), ("graded bands (10 um)", band_v, band_p)):
                    t0 = time.perf_counter()
                    vv = np.where(mv, vR, pr["test_in"][k, 0])
                    pp = np.where(mp, pR, pr["test_in"][k, 1])
                    add(row_tensor(f"f FNO nodal, reference on {what}", rho, L, vv, pp, z_true, t0))
            t0 = time.perf_counter()
            add(row_tri(f"d FNO {tag} loss -> P -> triangles", mesh, rho, L, Pv @ pr["test_in"][k, 0].astype(float).ravel(),
                        Pp @ pr["test_in"][k, 1].astype(float).ravel(), z_true, t0))
        rows += res
        (OUT / "stage0.json").write_text(json.dumps(dict(sigma_v=sig_v, sigma_psi=sig_p, ells=ells, ell_mix=ELL_MIX,
                                                         white_fraction=dict(v=wv, psi=wp), rows=rows), indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "stats":
        cmd_stats()
    else:
        members = tuple(int(x) for x in a[1].split(",")) if len(a) > 1 else (0, 3, 4, 6)
        seeds = int(a[2]) if len(a) > 2 else 2
        ells = [float(x) * 1e-3 for x in a[3].split(",")] if len(a) > 3 else None
        cmd_run(members, seeds, ells)
