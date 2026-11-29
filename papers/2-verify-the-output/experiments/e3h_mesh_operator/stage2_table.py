"""Stage 2 summary (any env): tables per variant from results/stage2/runs/, the criterion, and how the
energy loss tracks the certified width (log-log least squares over all evaluated rows).

    uv run --project ../../../.. python stage2_table.py      # writes results/stage2.json
"""

import json

import numpy as np

from stage2common import HERE, write_json

RUNS = HERE / "results" / "stage2" / "runs"
CG_PMG_1PCT_S = 1.20  # E3e / E3f: CG + p-multigrid from zero to 1 % on the tensor grid, median (1.16 - 1.29)


def mmm(x):
    x = np.asarray(x, float)
    return [float(x.min()), float(np.median(x)), float(x.max())]


def fit(x, y):
    lx, ly = np.log10(x), np.log10(y)
    A = np.stack([lx, np.ones_like(lx)], 1)
    (s, c), *_ = np.linalg.lstsq(A, ly, rcond=None)
    r = np.corrcoef(lx, ly)[0, 1]
    return dict(slope=float(s), intercept=float(c), r2=float(r**2), n=int(len(x)),
                ratio_width_over_loss=mmm(np.asarray(y) / np.asarray(x)))


def main():
    out, allrows = {}, []
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        rows = [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))]
        allrows += rows
        res = {}
        for part, pre in (("in_range", "test_in"), ("out_of_range", "test_out")):
            rs = [r for r in rows if r["member"].startswith(pre)]
            if not rs:
                continue
            w = [r["rigorous"]["width"] for r in rs]
            res[part] = dict(
                n=len(rs), below_1pct=int(sum(x < 0.01 for x in w)), width=mmm(w),
                width_per_member={r["member"]: r["rigorous"]["width"] for r in rs},
                eta=mmm([r["rigorous"]["eta"] for r in rs]),
                native_f64_width=mmm([r["native_f64"]["width"] for r in rs]),
                transfer_over_native=mmm([r["rigorous"]["width"] / r["native_f64"]["width"] for r in rs]),
                energy_v=mmm([r["energy_v"] for r in rs]), energy_psi=mmm([r["energy_psi"] for r in rs]),
                contains=int(sum(r["contains"] for r in rs)),
                net_s=mmm([r["net_s"] for r in rs]), head_s=mmm([r["head_s"] for r in rs]),
                forward_s=mmm([r["forward_s"] for r in rs]), transfer_s=mmm([r["transfer_s"] for r in rs]),
                check_s=mmm([r["check_s"] for r in rs]), fenicsx_s=mmm([r["fenicsx_s"] for r in rs]))
            if "max_diff_vs_e3c_predictions" in rs[0]:
                res[part]["max_diff_vs_e3c_predictions"] = max(r["max_diff_vs_e3c_predictions"] for r in rs)
        ir = res.get("in_range")
        if ir:
            res["criterion"] = dict(a_all_12_below_1pct=ir["below_1pct"] == 12 and ir["n"] == 12,
                                    b_forward_median_s=ir["forward_s"][1], b_forward_max_s=ir["forward_s"][2],
                                    cg_pmg_to_1pct_s=CG_PMG_1PCT_S, fenicsx_primal_dual_median_s=ir["fenicsx_s"][1])
        out[d.name] = res
        print(d.name, json.dumps(res, indent=1, default=float))
    track = {}
    for part, pre in (("all", "test"), ("in_range", "test_in"), ("out_of_range", "test_out")):
        rs = [r for r in allrows if r["member"].startswith(pre)]
        if len(rs) > 2:
            track[part] = fit([r["energy"] for r in rs], [r["rigorous"]["width"] for r in rs])
            track[part + "_native"] = fit([r["energy"] for r in rs], [r["native_f64"]["width"] for r in rs])
    print("width vs energy loss:", json.dumps(track, indent=1))
    write_json(HERE / "results" / "stage2.json", dict(variants=out, width_vs_energy_loss=track))


if __name__ == "__main__":
    main()
