"""Collect E3g's grid statistics and runs/*.json into results.json and print the tables.

    uv run --project ../../../.. python aggregate.py
"""

import json

import numpy as np

from gcommon import GRADINGS, HERE, cell_stats

PROXIES = ("fno_index", "fno_index_x0.1", "fno_index_x0.01", "fno_phys", "white", "white_x0.1", "white_x0.01")


def rng(xs):
    xs = np.asarray(xs, dtype=float)
    return dict(min=float(xs.min()), median=float(np.median(xs)), max=float(xs.max()))


def depth_ok(d, ref):
    """Two certified depth brackets [inner, outer] (outer None = unbounded) are consistent if they overlap."""
    hi1 = np.inf if d[1] is None else d[1]
    hi2 = np.inf if ref[1] is None else ref[1]
    return d[0] <= hi2 and ref[0] <= hi1


def main():
    runs = {}
    for f in sorted((HERE / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        runs[(r["tag"], r["set"], r["k"])] = r
    out = {"gradings": {}, "note": "widths relative to E3c's 1 nm reference impedance (midpoint of its certified "
                                   "interval, width ~1.5e-8)"}
    for tag in GRADINGS:
        g = {"grid": cell_stats(tag)}
        for s in ("test_in", "test_out"):
            rows = [runs[k] for k in sorted(runs) if k[0] == tag and k[1] == s]
            if not rows:
                continue
            ref = {r["k"]: runs.get(("1nm", s, r["k"])) for r in rows}
            sol = [r["solver"] for r in rows]
            e = dict(n=len(rows),
                     solve_s=rng([r["solve_s"] for r in rows]),
                     check_s=rng([r["solver"]["check_s"] for r in rows]),
                     solver_width=rng([x["rel_width"] for x in sol]),
                     solver_eta=rng([x["eta"] for x in sol]),
                     solver_contains_ref=sum(x["contains_ref"] for x in sol),
                     solver_overlaps_ref=sum(x["overlaps_ref"] for x in sol),
                     solver_tile_width_median=rng([x["tile_width_median"] for x in sol]),
                     solver_depth_bracketed=sum(x["depth"][0] > 0 and x["depth"][1] is not None for x in sol),
                     solver_depth_consistent_with_1nm=sum(
                         depth_ok(r["solver"]["depth"], ref[r["k"]]["solver"]["depth"]) for r in rows
                         if ref[r["k"]] is not None),
                     f32_width=rng([r["solver_f32"]["rel_width"] for r in rows]),
                     f32_eta=rng([r["solver_f32"]["eta"] for r in rows]),
                     f32_contains_ref=sum(r["solver_f32"]["contains_ref"] for r in rows),
                     fno_error_rms_v=rng([r["fno_error_rms"]["v"] for r in rows]),
                     fno_error_rms_psi=rng([r["fno_error_rms"]["psi"] for r in rows]),
                     proxy={})
            for p in PROXIES:
                ps = [r["proxy"][p] for r in rows if p in r["proxy"]]
                if ps:
                    e["proxy"][p] = dict(width=rng([x["rel_width"] for x in ps]), eta=rng([x["eta"] for x in ps]),
                                         contains_ref=sum(x["contains_ref"] for x in ps),
                                         overlaps_ref=sum(x["overlaps_ref"] for x in ps),
                                         depth_bracketed=sum(x["depth"][0] > 0 and x["depth"][1] is not None
                                                             for x in ps), n=len(ps))
            g[s] = e
        out["gradings"][tag] = g
    # all certified intervals for one member must overlap pairwise (all are rigorous)
    bad = []
    for s, n in (("test_in", 12), ("test_out", 8)):
        for k in range(n):
            ivs = [(t, runs[(t, s, k)]["solver"]["Z"]) for t in GRADINGS if (t, s, k) in runs]
            ivs += [(t + ":" + p, q["Z"]) for t in GRADINGS if (t, s, k) in runs
                    for p, q in runs[(t, s, k)]["proxy"].items()]
            lo = max(iv[1][0] for iv in ivs)
            hi = min(iv[1][1] for iv in ivs)
            if lo > hi:
                bad.append(dict(set=s, k=k, lo=lo, hi=hi))
    out["pairwise_overlap_failures"] = bad

    # reference data written by make_data.py, checked against E3c's 1 nm data for the same members
    out["data"] = {}
    for d in sorted(HERE.glob("data_*")):
        files = sorted(d.glob("*.npz"))
        if not files:
            continue
        rows = []
        for f in files:
            a, b = np.load(f), np.load(HERE.parent / "e3c_operator" / "data" / f.name)
            assert float(a["rho"]) == float(b["rho"]) and float(a["L"]) == float(b["L"])
            zr = 0.5 * (float(b["Z_lo"]) + float(b["Z_hi"]))
            rows.append(dict(w=(float(a["Z_hi"]) - float(a["Z_lo"])) / zr, eta=float(a["eta"]),
                             eta32=float(a["eta_f32"]), w32=(float(a["Z_f32_hi"]) - float(a["Z_f32_lo"])) / zr,
                             contains=float(a["Z_lo"]) <= zr <= float(a["Z_hi"]),
                             contains32=float(a["Z_f32_lo"]) <= zr <= float(a["Z_f32_hi"]),
                             solve_s=float(a["solve_s"]), shape=a["v"].shape))
        out["data"][d.name] = dict(
            n=len(rows), shape=list(rows[0]["shape"]),
            counts={s: sum(f.name.startswith(s) for f in files) for s in ("train", "calib", "test_in", "test_out")},
            width=rng([x["w"] for x in rows]), eta=rng([x["eta"] for x in rows]),
            width_f32=rng([x["w32"] for x in rows]), eta_f32=rng([x["eta32"] for x in rows]),
            contains_1nm_ref=sum(x["contains"] for x in rows), contains_1nm_ref_f32=sum(x["contains32"] for x in rows),
            solve_s=rng([x["solve_s"] for x in rows]))
    (HERE / "results.json").write_text(json.dumps(out, indent=1))

    print("| h_min | nodes | active cells | < 10 nm | < 100 nm | < 1 um | < 10 um | max aspect |")
    for tag, g in out["gradings"].items():
        c = g["grid"]
        print(f"| {tag} | {c['nodes'][0]} x {c['nodes'][1]} | {c['active_cells']} | {c['thinner_than_10nm']} | "
              f"{c['thinner_than_100nm']} | {c['thinner_than_1um']} | {c['thinner_than_10um']} | "
              f"{c['max_aspect_active']:.1e} |")
    for s in ("test_in", "test_out"):
        print(f"\n{s}: solver width / eta / f32 eta / tile median / depth bracketed / proxies (median width)")
        for tag, g in out["gradings"].items():
            if s not in g:
                continue
            e = g[s]
            pw = "  ".join(f"{p} {q['width']['median']:.1e}" for p, q in e["proxy"].items())
            print(f"{tag:6s} sol {e['solver_width']['min']:.1e}-{e['solver_width']['max']:.1e} "
                  f"eta {e['solver_eta']['median']:.1e} f32eta {e['f32_eta']['median']:.1e} "
                  f"f32w {e['f32_width']['median']:.1e} tile {e['solver_tile_width_median']['median']:.2f} "
                  f"depth {e['solver_depth_bracketed']}/{e['n']} cons {e['solver_depth_consistent_with_1nm']} "
                  f"contains {e['solver_contains_ref']} solve {e['solve_s']['median']:.1f}s | {pw}")
    print("pairwise overlap failures:", bad)
    print(json.dumps(out["data"], indent=1))


if __name__ == "__main__":
    main()
