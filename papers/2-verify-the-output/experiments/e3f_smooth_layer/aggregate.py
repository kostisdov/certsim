"""Collect runs/*.json (and E3e's runs for the CG control) into results.json and fig_layer.pdf (certsim env).

    uv run --project ../../../.. python aggregate.py
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E3E = HERE.parent / "e3e_correction"
INFORMATIVE = 1e-2
DIAG = ("ev", "es", "c1_v", "c1_s", "c8_v", "c8_s", "p20_v", "p20_s")


def rng(xs):
    xs = [x for x in xs if x is not None]
    return [float(min(xs)), float(np.median(xs)), float(max(xs))] if xs else None


def cg_control(group):
    """CG + two-level p-multigrid from zero (E3e): iterations, iteration time and time
    including setup to a certified width below 1%, per member."""
    out = []
    for f in sorted((E3E / "runs").glob(f"{group}_*.json")):
        r = json.loads(f.read_text())
        rows = sorted((x for x in r["rows"] if x["method"] == "pcg_pmg" and x["start"] == "zero"), key=lambda x: x["k"])
        hit = next((x for x in rows if x["rel_width"] < INFORMATIVE), None)
        out.append(dict(member=r["member"], k=hit and hit["k"], t_iter=hit and hit["t_iter"],
                        setup=r["setup"]["pcg_pmg"], total=hit and hit["t_iter"] + r["setup"]["pcg_pmg"],
                        width=hit and hit["rel_width"]))
    return out


def e3e_posthoc(member, k):
    r = json.loads((E3E / "runs" / f"{member}.json").read_text())
    for x in r["rows"]:
        if x["method"] == "lgs" and x["start"] == "nodal" and x["k"] == k:
            return x["rel_width"]
    return None


def main():
    runs = [json.loads(f.read_text()) for f in sorted((HERE / "runs").glob("*.json"))]
    variants = []
    for r in runs:
        for x in r["rows"]:
            if (x["net"], x["k"]) not in variants:
                variants.append((x["net"], x["k"]))
    summary = {}
    for group in ("test_in", "test_out"):
        ms = [r for r in runs if r["member"].startswith(group)]
        g = {"n": len(ms), "assemble_s": rng([r["assemble_s"] for r in ms]), "setup_s": rng([r["setup_s"] for r in ms])}
        for net, k in variants:
            rows = [(r, x) for r in ms for x in r["rows"] if x["net"] == net and x["k"] == k]
            if not rows:
                continue
            w = [x["rel_width"] for _, x in rows]
            total = [x["t_net"] + x["t_layer"] + (r["setup_s"] if k > 0 else 0.0) for r, x in rows]
            e = dict(n=len(rows), informative=sum(v < INFORMATIVE for v in w), width=rng(w),
                     eta=rng([x["eta"] for _, x in rows]), contains=sum(x["contains_truth"] for _, x in rows),
                     overlaps=sum(x["overlaps_ref"] for _, x in rows), t_net=rng([x["t_net"] for _, x in rows]),
                     t_layer=rng([x["t_layer"] for _, x in rows]), t_total=rng(total),
                     per_member_width={r["member"]: x["rel_width"] for r, x in rows})
            for key in DIAG:
                e[key] = rng([x[key] for _, x in rows])
            # absolute energies (relative to E*) of the error inside and outside each coarse space
            for f in ("v", "s"):
                for c in ("c1", "c8"):
                    e[f"{c}_abs_{f}"] = rng([x[f"{c}_{f}"] * x[f"e{f}"] for _, x in rows])
                    e[f"not{c}_abs_{f}"] = rng([(1 - x[f"{c}_{f}"]) * x[f"e{f}"] for _, x in rows])
            if net == "nodal":
                ref = [e3e_posthoc(r["member"], k) for r, _ in rows]
                e["e3e_width"] = rng(ref)
                e["max_rel_diff_vs_e3e"] = float(max(abs(a - b) / b for a, b in zip(w, ref)))
            g[f"{net}/k{k}"] = e
        cg = cg_control(group)
        g["cg_pmg_zero"] = dict(n=len(cg), informative=sum(c["k"] is not None for c in cg), k=rng([c["k"] for c in cg]),
                                t_iter=rng([c["t_iter"] for c in cg]), setup=rng([c["setup"] for c in cg]),
                                t_total=rng([c["total"] for c in cg]), width=rng([c["width"] for c in cg]))
        summary[group] = g

    # pre-registered criterion: (a) all 12 in-range widths < 1%; (b) network + layer + setup < CG time to 1%
    t_ref = summary["test_in"]["cg_pmg_zero"]["t_total"][1]
    crit = {}
    for key, e in summary["test_in"].items():
        if "/" not in key:
            continue
        a = e["informative"] == e["n"] == 12
        b = e["t_total"][1] < t_ref
        crit[key] = dict(a_all_in_range_below_1pct=a, b_median_time_below_cg=b, b_max_time_below_cg=e["t_total"][2] < t_ref,
                         useful=bool(a and b), t_total_median=e["t_total"][1], t_cg_reference=t_ref)

    # does the training loss track what the checker reports?  log width against log(ev + es)
    pts = np.array([(x["ev"] + x["es"], x["rel_width"], x["eta"]) for r in runs for x in r["rows"]])
    lw, le, leta = np.log10(pts[:, 1]), np.log10(pts[:, 0]), np.log10(pts[:, 2])
    fit = np.polyfit(le, lw, 1)
    loss_vs_width = dict(n=len(pts), slope=float(fit[0]), intercept=float(fit[1]),
                         spearman=float(np.corrcoef(np.argsort(np.argsort(le)), np.argsort(np.argsort(lw)))[0, 1]),
                         eta2_over_loss=rng(list(10 ** (2 * leta - le))))

    train = {}
    for f in sorted(HERE.glob("train_k*.json")):
        t = json.loads(f.read_text())
        train[f.stem] = dict(k=t["k"], epochs=t["epochs"], lr=t["lr"], train_seconds=t["train_seconds"],
                             first_epoch_mean=t["log"][0]["mean"], last_epoch_mean=t["log"][-1]["mean"],
                             last_epoch_max=t["log"][-1]["max"], per_step_seconds=t["per_step_seconds"])
    gc = json.loads((HERE / "gradcheck.json").read_text())
    res = dict(summary=summary, criterion=crit, loss_vs_width=loss_vs_width, training=train,
               gradcheck=dict(max_adjoint_rel=gc["max_adjoint_rel"], max_fd_rel=gc["max_fd_rel"],
                              to_dofs_vs_e3e=gc["to_dofs_vs_e3e"]))
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    for group, g in summary.items():
        print(group)
        for key, e in g.items():
            if "/" in key:
                print(f"  {key:10s} <1%: {e['informative']}/{e['n']}  width {e['width'][0]:.1e} {e['width'][1]:.1e} "
                      f"{e['width'][2]:.1e}  contains {e['contains']}  t {e['t_total'][1]:.2f} s  "
                      f"C1 {e['c1_v'][1]:.2f}/{e['c1_s'][1]:.2f}  C8 {e['c8_v'][1]:.2f}/{e['c8_s'][1]:.2f}  "
                      f"p20 {e['p20_v'][1]:.2f}/{e['p20_s'][1]:.2f}  ev {e['ev'][1]:.1e} es {e['es'][1]:.1e}")
        print("  cg", g["cg_pmg_zero"])
    print(json.dumps(crit, indent=1))
    print(json.dumps(loss_vs_width, indent=1))
    figure(summary, variants)


def figure(summary, variants):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, group in zip(axes, ("test_in", "test_out")):
        g = summary[group]
        keys = [f"{n}/k{k}" for n, k in variants if f"{n}/k{k}" in g]
        for i, key in enumerate(keys):
            w = list(g[key]["per_member_width"].values())
            ax.scatter(np.full(len(w), i) + np.linspace(-0.15, 0.15, len(w)), w, s=10, color="0.2")
        ax.axhline(INFORMATIVE, color="C3", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys, rotation=60, fontsize=7)
        ax.set_title("in range (12)" if group == "test_in" else "out of range (8)", fontsize=9)
    axes[0].set_ylabel("certified relative width")
    fig.tight_layout()
    fig.savefig(HERE / "fig_layer.pdf")


if __name__ == "__main__":
    main()
