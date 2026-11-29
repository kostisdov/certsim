"""Stage 0 supplement: certified width on the triangle mesh (transfer route) against the noise level,
on one in-range member, for white, mixture and 1 mm-correlated noise scaled by a factor of the e3c
RMS. Answers: how much smaller than e3c's error must an operator's error be on this mesh for 1%?

    uv run --project ../../../.. python stage0_sweep.py [member=0]     # writes results/stage0_sweep.json
"""

import json
import sys
import time

import numpy as np

from hcommon import HERE, Mesh
from stage0 import ELL_MIX, OUT, SmoothField, load_member, row_tri, tri_points

FACTORS = (1.0, 0.3, 0.1, 0.03)


def main(k=0):
    st = json.loads((OUT / "stage0_stats.json").read_text())
    sig_v, sig_p = st["pooled"]["v"]["rms"], st["pooled"]["psi"]["rms"]
    wv, wp = st["variogram"]["v"][0]["gamma_over_var"], st["variogram"]["psi"][0]["gamma_over_var"]
    mesh = Mesh()
    ref, fem = load_member("test_in", k)
    rho, L = float(ref["rho"]), float(ref["L"])
    z_true = 0.5 * (float(ref["Z_lo"]) + float(ref["Z_hi"]))
    vF, pF = fem["v"], fem["psi"]
    xm_v, xm_p = tri_points(mesh, L)
    rng = np.random.default_rng(7)
    wn_v, wn_p = rng.normal(size=vF.shape), rng.normal(size=pF.shape)
    s1, s2 = SmoothField(1e-3, rng), SmoothField(1e-3, rng)
    c_v, c_p = s1(xm_v), s2(xm_p)
    m1, m2 = SmoothField(ELL_MIX, rng), SmoothField(ELL_MIX, rng)
    mix_v = np.sqrt(wv) * wn_v + np.sqrt(1 - wv) * m1(xm_v)
    mix_p = np.sqrt(wp) * wn_p + np.sqrt(1 - wp) * m2(xm_p)
    rows = []
    for name, nv, np_ in (("white", wn_v, wn_p), ("mixture", mix_v, mix_p), ("corr 1 mm", c_v, c_p)):
        for f in FACTORS:
            r = row_tri(f"{name} x {f}", mesh, rho, L, vF + f * sig_v * nv, pF + f * sig_p * np_, z_true, time.perf_counter())
            r["width"] = (r["rigorous"]["Z"][1] - r["rigorous"]["Z"][0]) / z_true
            r.update(noise=name, factor=f)
            print(f"{name:10s} x {f:5.2f}: certified width {r['width']:.2e}, eta {r['rigorous']['eta']:.2e}", flush=True)
            rows.append(r)
    (OUT / "stage0_sweep.json").write_text(json.dumps(dict(member=k, rows=rows), indent=1, default=float))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
