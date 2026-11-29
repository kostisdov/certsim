"""E3g steps 2 and 4: solver certificates and a nodal-error proxy on each grading (CPU only).

For one grading and one test member (E3c's 12 in-range and 8 out-of-range test
members), this
  - solves with our solver (degree 3) on that grading's grid for the member's L,
    certifies with the vectorized checker (impedance interval, eta, lesion
    extents at 1000 V and 700 V/cm), and also certifies the same fields rounded
    to float32 (the storage format of E3c's data/);
  - certifies the solver's float64 fields plus a perturbation with the nodal RMS
    of the E3c nodal-loss operator's error on this member (a proxy, no network):
      fno_index : the operator's actual error field (prediction made admissible,
                  minus E3c's reference, both on the 1 nm grid), resampled to this
                  grid by linear interpolation in normalized node-index
                  coordinates (an error field that is a fixed function of index
                  space, as an FNO's is), rescaled to the same nodal RMS;
      fno_phys  : the same error field, resampled by linear interpolation in
                  physical (r, z) coordinates, rescaled to the same nodal RMS;
      white     : independent Gaussian noise at every free node with the same
                  nodal RMS (per field), fixed seed.
    Every perturbed pair is made admissible exactly as in E3c
    (certify_operator.admissible) before checking.
Writes runs/<tag>_<set>_<k>.json, and with --save the float64 solver fields to
results/scratch/fields/ (not needed by the summary).

    uv run --project ../../../.. python run_tests.py [workers] [tags...]
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from gcommon import DEGREE, E3C, GRADINGS, HERE, grid_for, masks_for, spec_for  # noqa: E402
from certify_operator import admissible  # noqa: E402  (E3c, via gcommon's sys.path)
from certsim.fastcheck import fast_check  # noqa: E402
from certsim.solver import Certificate, solve  # noqa: E402
from common import grid_for as grid_for_1nm  # noqa: E402

RUNS = HERE / "runs"
VOLT, THRESH = 1000.0, 7e4
SETS = ("test_in", "test_out")


def certify(spec, r, z, v, psi):
    empty = np.zeros((0, *v.shape))
    t0 = time.perf_counter()
    rep = fast_check(spec, Certificate(r, z, v, psi, empty, empty, DEGREE, {}))
    return rep, time.perf_counter() - t0


def summary(rep, t, z_ref, ref_iv):
    """Interval, its width relative to the reference impedance (as in E3c), and checks."""
    Z = rep.impedance
    ext = rep.lesion_extent(VOLT, THRESH)
    widths = np.array([iv.rel_width for iv in rep.tile_rms_field])
    return dict(Z=[Z.lo, Z.hi], rel_width=(Z.hi - Z.lo) / z_ref, eta=rep.eta.hi,
                contains_ref=bool(Z.lo <= z_ref <= Z.hi), overlaps_ref=bool(Z.lo <= ref_iv[1] and ref_iv[0] <= Z.hi),
                depth=list(ext["depth"]), radius=list(ext["radius"]),
                tile_width_median=float(np.median(widths)), check_s=t)


def nodes(g, p=DEGREE):
    return np.append((g[:-1, None] + np.outer(np.diff(g), np.arange(p) / p)).ravel(), g[-1])


def interp2(f, src_y, src_x, dst_y, dst_x):
    """Bilinear interpolation of f (on the tensor grid src_y x src_x) at dst_y x dst_x."""
    jy = np.clip(np.searchsorted(src_y, dst_y) - 1, 0, len(src_y) - 2)
    jx = np.clip(np.searchsorted(src_x, dst_x) - 1, 0, len(src_x) - 2)
    ty = np.clip((dst_y - src_y[jy]) / (src_y[jy + 1] - src_y[jy]), 0, 1)[:, None]
    tx = np.clip((dst_x - src_x[jx]) / (src_x[jx + 1] - src_x[jx]), 0, 1)[None, :]
    a = f[np.ix_(jy, jx)]
    b = f[np.ix_(jy, jx + 1)]
    c = f[np.ix_(jy + 1, jx)]
    d = f[np.ix_(jy + 1, jx + 1)]
    return (1 - ty) * ((1 - tx) * a + tx * b) + ty * ((1 - tx) * c + tx * d)


def free_masks(spec, m):
    fv = m["active"] & ~(m["electrode"] | m["ground"])
    fp = m["active"] & ~(m["axis"] | m["shaft"])
    return fv, fp


def rms(x, mask):
    return float(np.sqrt(np.mean(x[mask] ** 2)))


def one(tag, name, k, save=False):
    out = RUNS / f"{tag}_{name}_{k:03d}.json"
    if out.exists():
        return tag, name, k, None
    pred = np.load(E3C / "predictions.npz")
    fname = str(pred[name + "_files"][k])
    d = np.load(E3C / "data" / fname)
    rho, L = float(d["rho"]), float(d["L"])
    spec = spec_for(rho, L)
    r, z = grid_for(tag, L)
    t0 = time.perf_counter()
    cert = solve(spec, r, z, degree=DEGREE)
    t_solve = time.perf_counter() - t0
    v, psi = cert.v, cert.psi
    res = dict(tag=tag, h0=GRADINGS[tag], set=name, k=k, file=fname, rho=rho, L=L, nodes=list(v.shape),
               solve_s=t_solve, Z_ref_e3c=[float(d["Z_lo"]), float(d["Z_hi"])],
               Z_claim=1 / cert.claims["conductance"])
    ref_iv = res["Z_ref_e3c"]
    z_ref = 0.5 * (ref_iv[0] + ref_iv[1])  # E3c's certified interval on the 1 nm grid, width ~1.5e-8
    res["Z_ref"] = z_ref
    res["solver"] = summary(*certify(spec, r, z, v, psi), z_ref, ref_iv)
    res["solver_f32"] = summary(*certify(spec, r, z, v.astype(np.float32).astype(float),
                                         psi.astype(np.float32).astype(float)), z_ref, ref_iv)
    if save:
        sd = HERE / "results" / "scratch" / "fields"
        sd.mkdir(parents=True, exist_ok=True)
        np.savez(sd / f"{tag}_{name}_{k:03d}.npz", v=v, psi=psi)

    # the nodal-loss operator's error on this member, on the 1 nm grid
    m1 = masks_for("1nm", L)
    v1, p1 = admissible(spec, pred[name][k, 0], pred[name][k, 1], m1)
    ev = v1 - d["v"].astype(float)
    ep = p1 - d["psi"].astype(float)
    fv1, fp1 = free_masks(spec, m1)
    rms_v, rms_p = rms(ev, fv1), rms(ep, fp1)
    res["fno_error_rms"] = dict(v=rms_v, psi=rms_p, v_max=float(np.abs(ev[fv1]).max()),
                                psi_max=float(np.abs(ep[fp1]).max()))

    m = masks_for(tag, L)
    fv, fp = free_masks(spec, m)
    shp = v.shape
    r1, z1 = grid_for_1nm(L)
    idx = lambda n: np.linspace(0.0, 1.0, n)  # noqa: E731
    perts = {
        "fno_index": (interp2(ev, idx(ev.shape[0]), idx(ev.shape[1]), idx(shp[0]), idx(shp[1])),
                      interp2(ep, idx(ep.shape[0]), idx(ep.shape[1]), idx(shp[0]), idx(shp[1]))),
        "fno_phys": (interp2(ev, nodes(z1), nodes(r1), nodes(z), nodes(r)),
                     interp2(ep, nodes(z1), nodes(r1), nodes(z), nodes(r))),
    }
    rng = np.random.default_rng(1000 * (name == "test_out") + k)
    perts["white"] = (rng.standard_normal(shp), rng.standard_normal(shp))
    res["proxy"] = {}
    for key, (pv, pp) in perts.items():
        sv, sp = rms_v / rms(pv, fv), rms_p / rms(pp, fp)
        # amplitude factor a: the same error shape at a times the operator's nodal RMS
        for a in ((1.0, 0.1, 0.01) if key != "fno_phys" else (1.0,)):
            vv, ps = admissible(spec, v + a * sv * pv, psi + a * sp * pp, m)
            row = summary(*certify(spec, r, z, vv, ps), z_ref, ref_iv)
            row.update(amp=a, scale_v=sv, scale_psi=sp, rms_v=rms(vv - v, fv), rms_psi=rms(ps - psi, fp))
            res["proxy"][key if a == 1.0 else f"{key}_x{a:g}"] = row
    res["total_s"] = time.perf_counter() - t0
    out.write_text(json.dumps(res, indent=1))
    return tag, name, k, res


def main(workers=4, tags=None, save=False):
    RUNS.mkdir(exist_ok=True)
    tags = tags or list(GRADINGS)
    jobs = [(t, s, k) for t in tags for s, n in (("test_in", 12), ("test_out", 8)) for k in range(n)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(one, *j, save) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            tag, name, k, res = f.result()
            if res is None:
                msg = "cached"
            else:
                s = res["solver"]
                msg = (f"solve {res['solve_s']:.1f} s, width {s['rel_width']:.1e}, eta {s['eta']:.1e}, "
                       + ", ".join(f"{p} {q['rel_width']:.1e}" for p, q in res["proxy"].items()))
            print(f"[{i + 1}/{len(jobs)}, {time.perf_counter() - t0:.0f} s] {tag} {name} {k}: {msg}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--save"]
    main(int(args[0]) if args else 4, args[1:] or None, "--save" in sys.argv)
