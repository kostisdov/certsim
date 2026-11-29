"""Stage 2 diagnosis (certsim env): where the remaining error energy sits.

For each evaluated variant and test member (admissible triangle dofs saved by evaluate_stage2.py):
the per-triangle energy of the error e = field - FEniCSx field (E_v: exact quadrature; W_F: the
evaluator's quadrature, not rigorous), as fractions of the total error energy, binned by the distance
of the triangle's centroid from the nearer electrode corner ((a, 0) or (a, L), in (r, z)); and the
same for the reference field's own energy.

    uv run --project ../../../.. python stage2_diag.py      # writes results/stage2_diag.json
"""

import json

import numpy as np

import p3
from hcommon import Mesh
from stage2common import HERE, load_member, write_json

RUNS = HERE / "results" / "stage2" / "runs"
BINS = np.array([0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1])
A = 1.25e-3


def main():
    mesh = Mesh()
    out = {}
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        res = {}
        for f in sorted(d.glob("*.npz")):
            m = load_member(HERE / "data" / f.name)
            x = np.load(f)
            cv, cp = mesh.verts(m["L"])
            sv, sp_ = mesh.sigma(m["rho"])
            cen = cv.mean(1)
            dist = np.minimum(np.hypot(cen[:, 0] - A, cen[:, 1]), np.hypot(cen[:, 0] - A, cen[:, 1] - m["L"]))
            b = np.digitize(dist, BINS) - 1
            row = {}
            for name, e, ref, fn in (("v", x["v"] - m["v"], m["v"], lambda u: p3.energy_v(cv, mesh.dofs_v, sv, u)[1]),
                                     ("psi", x["psi"] - m["psi"], m["psi"],
                                      lambda u: p3.energy_psi(cp, mesh.dofs_p, 1 / sp_, u)[1])):
                pe, pr = fn(e), fn(ref)
                row[name] = dict(err_rel=float(pe.sum() / pr.sum()),
                                 err_frac=[float(pe[b == k].sum() / pe.sum()) for k in range(len(BINS) - 1)],
                                 ref_frac=[float(pr[b == k].sum() / pr.sum()) for k in range(len(BINS) - 1)])
            res[m["tag"]] = row
            print(d.name, m["tag"], {k: (round(v["err_rel"], 5), [round(z, 3) for z in v["err_frac"]]) for k, v in row.items()},
                  flush=True)
        agg = {}
        for part, pre in (("in_range", "test_in"), ("out_of_range", "test_out")):
            rows = [r for t, r in res.items() if t.startswith(pre)]
            if rows:
                agg[part] = {fld: dict(err_frac_median=np.median([r[fld]["err_frac"] for r in rows], 0).tolist(),
                                       ref_frac_median=np.median([r[fld]["ref_frac"] for r in rows], 0).tolist())
                             for fld in ("v", "psi")}
        out[d.name] = dict(bins_m=BINS.tolist(), aggregate=agg, per_member=res)
    write_json(HERE / "results" / "stage2_diag.json", out)
    print(json.dumps({k: v["aggregate"] for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
