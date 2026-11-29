"""E3g step 3: reference solutions on a coarser grading, in E3c's data/ format (CPU only).

For every (rho, L) of E3c's sample sets (64 training, 24 calibration, and the 12 +
8 test members, the same points as E3c's samples.json), solves with our solver
(degree 3) on that member's grid of grading ``tag``, checks the certificate with
the vectorized checker, and writes data_<tag>/<set>_<k>.npz with the same keys as
E3c's data/ (v and psi in float32, rho, L, Z_lo, Z_hi, eta, Z_claim, solve_s),
plus eta_f32 and Z_f32_lo/hi: the certificate of the stored float32 fields
themselves. Also writes layout_<tag>.npz (node masks and node coordinates of the
index grid, as E3c's layout.py) for a later training run. Resumable.

    uv run --project ../../../.. python make_data.py <tag> [workers]
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from gcommon import DEGREE, E3C, HERE, L0, grid_for, masks_for, spec_for  # noqa: E402
from certsim.fastcheck import fast_check  # noqa: E402
from certsim.solver import Certificate, solve  # noqa: E402


def nodes(g, p=DEGREE):
    return np.append((g[:-1, None] + np.outer(np.diff(g), np.arange(p) / p)).ravel(), g[-1])


def one(tag, name, k, rho, L):
    out = HERE / f"data_{tag}" / f"{name}_{k:03d}.npz"
    if out.exists():
        return name, k, None
    t0 = time.perf_counter()
    spec = spec_for(rho, L)
    r, z = grid_for(tag, L)
    cert = solve(spec, r, z, degree=DEGREE)
    t_solve = time.perf_counter() - t0
    rep = fast_check(spec, cert)
    Z = rep.impedance
    v32, p32 = cert.v.astype(np.float32), cert.psi.astype(np.float32)
    empty = np.zeros((0, *v32.shape))
    rep32 = fast_check(spec, Certificate(r, z, v32.astype(float), p32.astype(float), empty, empty, DEGREE, {}))
    np.savez(out, v=v32, psi=p32, rho=rho, L=L, Z_lo=Z.lo, Z_hi=Z.hi, eta=rep.eta.hi,
             Z_claim=1 / cert.claims["conductance"], solve_s=t_solve, eta_f32=rep32.eta.hi,
             Z_f32_lo=rep32.impedance.lo, Z_f32_hi=rep32.impedance.hi, h0_tag=tag)
    return name, k, (t_solve, Z.lo, Z.hi, rep.eta.hi, rep32.eta.hi)


def layout(tag):
    m = masks_for(tag, L0)
    r, z0 = grid_for(tag, L0)
    np.savez(HERE / f"layout_{tag}.npz", active=m["active"], electrode=m["electrode"], ground=m["ground"],
             axis=m["axis"], shaft=m["shaft"], r_nodes=nodes(r), z_lines=z0, L0=L0, degree=DEGREE)


def main(tag, workers=4):
    (HERE / f"data_{tag}").mkdir(exist_ok=True)
    layout(tag)
    sets = json.loads((E3C / "samples.json").read_text())  # identical sample points to E3c
    jobs = [(tag, name, k, rho, L) for name, pts in sets.items() for k, (rho, L) in enumerate(pts)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(one, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            name, k, res = f.result()
            msg = "cached" if res is None else (f"solve {res[0]:.1f} s, Z {res[1]:.6f}-{res[2]:.6f}, "
                                                f"eta {res[3]:.1e}, eta(f32) {res[4]:.1e}")
            print(f"[{i + 1}/{len(jobs)}, {time.perf_counter() - t0:.0f} s] {tag} {name} {k}: {msg}", flush=True)
    print(f"total {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
