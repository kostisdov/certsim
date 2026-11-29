"""Collect runs/*.json into results.json and fig_correction.pdf (certsim env).

    uv run --project ../../../.. python aggregate.py
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STARTS = ("zero", "nodal", "energy", "reduced")
METHODS = ("lgs", "pcg_pmg")
INFORMATIVE = 1e-2
REF_FACTOR = 2.0  # "reference width" reached when within this factor of the direct solve's certificate


def first(rows, pred):
    for r in rows:
        if pred(r):
            return r
    return None


def rng(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return [min(xs), float(np.median(xs)), max(xs)]


def main():
    runs = [json.loads(f.read_text()) for f in sorted((HERE / "runs").glob("*.json"))]
    per_member = []
    for run in runs:
        dw = run["direct"]["rel_width"]
        entry = dict(member=run["member"], rho=run["rho"], L=run["L"], direct_s=run["direct"]["times"]["total"],
                     direct_factor_s=run["direct"]["times"]["v_factor"] + run["direct"]["times"]["s_factor"],
                     direct_width=dw, setup=run["setup"], curves={})
        for meth in METHODS:
            for st in STARTS:
                rows = sorted((r for r in run["rows"] if r["method"] == meth and r["start"] == st), key=lambda r: r["k"])
                if not rows:
                    continue
                inf = first(rows, lambda r: r["rel_width"] < INFORMATIVE)
                ref = first(rows, lambda r: r["rel_width"] <= REF_FACTOR * dw)
                entry["curves"][f"{meth}/{st}"] = dict(
                    k=[r["k"] for r in rows], rel_width=[r["rel_width"] for r in rows], eta=[r["eta"] for r in rows],
                    t_iter=[r["t_iter"] for r in rows], v_energy_err=[r["v_energy_err"] for r in rows],
                    all_contain=all(r["contains_truth"] for r in rows), all_overlap=all(r["overlaps_ref"] for r in rows),
                    k_informative=inf and inf["k"], t_informative=inf and inf["t_iter"],
                    k_ref=ref and ref["k"], t_ref=ref and ref["t_iter"])
        per_member.append(entry)

    summary = {}
    for group in ("test_in", "test_out"):
        ms = [e for e in per_member if e["member"].startswith(group)]
        if not ms:
            continue
        g = dict(n=len(ms), direct_s=rng([e["direct_s"] for e in ms]), direct_factor_s=rng([e["direct_factor_s"] for e in ms]),
                 direct_width=rng([e["direct_width"] for e in ms]),
                 setup_s={m: rng([e["setup"][m] for e in ms]) for m in METHODS}, curves={})
        for key in ms[0]["curves"]:
            cs = [e["curves"][key] for e in ms]
            ks = sorted(set.intersection(*(set(c["k"]) for c in cs)))  # pilot members have more k
            cs = [{**c, **{f: [x for k, x in zip(c["k"], c[f]) if k in ks] for f in ("rel_width", "eta", "t_iter")}}
                  for c in cs]
            g["curves"][key] = dict(
                k=ks, width=[rng([c["rel_width"][i] for c in cs]) for i in range(len(ks))],
                eta=[rng([c["eta"][i] for c in cs]) for i in range(len(ks))],
                t_iter=[rng([c["t_iter"][i] for c in cs]) for i in range(len(ks))],
                contain=sum(c["all_contain"] for c in cs), overlap=sum(c["all_overlap"] for c in cs),
                reached_informative=sum(c["k_informative"] is not None for c in cs),
                k_informative=rng([c["k_informative"] for c in cs]), t_informative=rng([c["t_informative"] for c in cs]),
                reached_ref=sum(c["k_ref"] is not None for c in cs),
                k_ref=rng([c["k_ref"] for c in cs]), t_ref=rng([c["t_ref"] for c in cs]))
        summary[group] = g
    n_checks = sum(len(r["rows"]) for r in runs)
    n_contain = sum(r_["contains_truth"] for r in runs for r_ in r["rows"])
    n_overlap = sum(r_["overlaps_ref"] for r in runs for r_ in r["rows"])
    out = dict(informative=INFORMATIVE, ref_factor=REF_FACTOR, n_certificates=n_checks, n_contain_truth=n_contain,
               n_overlap_ref=n_overlap, summary=summary, members=per_member)
    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=lambda x: None))
    print(f"{n_checks} certificates, {n_contain} contain the reference midpoint, {n_overlap} overlap the reference interval")
    for group, g in summary.items():
        print(f"\n{group} (n={g['n']}): direct {g['direct_s']} s, width {g['direct_width']}, setup {g['setup_s']}")
        for key, c in g["curves"].items():
            w = "  ".join(f"k{k}:{x[1]:.1e}" for k, x in zip(c["k"], c["width"]))
            print(f"  {key:16s} informative {c['reached_informative']}/{g['n']} k {c['k_informative']} t {c['t_informative']}"
                  f" | ref {c['reached_ref']}/{g['n']} k {c['k_ref']} t {c['t_ref']}\n      median width {w}")
    plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = summary.get("test_in")
    if g is None:
        return
    colors = {"zero": "0.3", "nodal": "C0", "energy": "C1", "reduced": "C2"}
    labels = {"zero": "zero (boundary values)", "nodal": "FNO, nodal loss", "energy": "FNO, energy loss",
              "reduced": "reduced-order surrogate"}
    titles = {"lgs": "line Gauss-Seidel alone", "pcg_pmg": "CG + two-level p-multigrid"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, meth in zip(axes, METHODS):
        for st in STARTS:
            c = g["curves"].get(f"{meth}/{st}")
            if c is None:
                continue
            x = np.array(c["k"], float) + 1
            med = np.array([w[1] for w in c["width"]], float)
            lo = np.array([w[0] for w in c["width"]], float)
            hi = np.array([w[2] for w in c["width"]], float)
            fin = np.isfinite(med)
            ax.plot(x[fin], med[fin], "o-", color=colors[st], label=labels[st], ms=3)
            ax.fill_between(x[fin], lo[fin], np.where(np.isfinite(hi), hi, np.nan)[fin], color=colors[st], alpha=0.15, lw=0)
        ax.axhline(INFORMATIVE, color="k", ls=":", lw=0.8)
        ax.axhline(g["direct_width"][1], color="k", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("iterations + 1")
        ax.set_title(titles[meth], fontsize=10)
    axes[0].set_ylabel("certified impedance width / impedance")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "fig_correction.pdf")


if __name__ == "__main__":
    main()
