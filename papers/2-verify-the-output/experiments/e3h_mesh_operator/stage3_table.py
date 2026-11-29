"""Stage 3 summary: per training size (and the capacity variant) the in-range certified widths, out-of-range
widths, calibration loss and timings; the scaling exponent of width with training size; the figure.

Scaling fit: log10(width) = a_m + b log10(N) over the 12 in-range members and the base runs (N = 64, 128,
256), one common slope b, one intercept per member (least squares). Uncertainty of b: (i) the
least-squares standard error with member intercepts (23 degrees of freedom), (ii) a bootstrap over the
12 members (resampled with replacement, 10 000 draws, 2.5 - 97.5 percentiles). Neither includes
run-to-run (seed) variation, which was not measured (one run per size). Also: the slope of the median
and of the maximum width, the local slopes 64 -> 128 and 128 -> 256, and the same fit for the mean
calibration loss (24 members).

    uv run --project ../../../.. --with matplotlib python stage3_table.py
Writes results/stage3.json and results/stage3/width_vs_n.png.
"""

import json

import numpy as np

from stage2common import HERE, write_json

RUNS = HERE / "results" / "stage3" / "runs"
S2RUNS = HERE / "results" / "stage2" / "runs" / "trained"
BASE = {64: "n64", 128: "n128", 256: "n256"}
CAP = "n256_modes96"


def mmm(x):
    x = np.asarray(x, float)
    return [float(x.min()), float(np.median(x)), float(x.max())]


def load(name):
    d = RUNS / name
    if not (d / "calib.json").exists():
        return None
    rows = {r["member"]: r for r in (json.loads(f.read_text()) for f in sorted(d.glob("test_*.json")))}
    return dict(rows=rows, calib=json.loads((d / "calib.json").read_text()))


def train_meta(name):
    p = HERE / "results" / ("stage2/train_energy.json" if name == "n64" else f"stage3/train_{name}.json")
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    if name == "n64":
        return dict(source="Stage 2 run (train_tri.py, 140 epochs of 64)", best_block=m["best_epoch"], steps=140 * 32,
                    train_seconds=m["train_seconds"], best_calib_energy_training=m["best_calib_energy"],
                    n_parameters=2569378, final_train_energy=m["log"][-1]["train_energy"])
    return dict(source=f"train_stage3.py, {m['blocks']} blocks of {m['steps_per_block']} steps",
                best_block=m["best_block"], steps=m["log"][-1]["steps"], blocks_done=m["blocks_done"],
                train_seconds=m["train_seconds"], best_calib_energy_training=m["best_calib_energy"],
                n_parameters=m["n_parameters"], final_train_energy=m["log"][-1]["train_energy"],
                epochs_of_data=m["log"][-1]["epochs_of_data"])


def summarize(name, ev):
    rows = ev["rows"]
    out = {}
    for part, pre in (("in_range", "test_in"), ("out_of_range", "test_out")):
        rs = [rows[k] for k in sorted(rows) if k.startswith(pre)]
        w = [r["rigorous"]["width"] for r in rs]
        out[part] = dict(n=len(rs), below_1pct=int(sum(x < 0.01 for x in w)), width=mmm(w),
                         width_per_member={r["member"]: r["rigorous"]["width"] for r in rs},
                         eta=mmm([r["rigorous"]["eta"] for r in rs]),
                         native_f64_width=mmm([r["native_f64"]["width"] for r in rs]),
                         energy=mmm([r["energy"] for r in rs]), energy_v=mmm([r["energy_v"] for r in rs]),
                         energy_psi=mmm([r["energy_psi"] for r in rs]),
                         contains=int(sum(r["contains"] for r in rs)),
                         net_s=mmm([r["net_s"] for r in rs]), forward_s=mmm([r["forward_s"] for r in rs]),
                         transfer_s=mmm([r["transfer_s"] for r in rs]), check_s=mmm([r["check_s"] for r in rs]))
    out["calib_energy_mean"] = ev["calib"]["calib_energy_mean"]
    out["calib_energy_max"] = ev["calib"]["calib_energy_max"]
    out["all_12_in_range_below_1pct"] = out["in_range"]["below_1pct"] == 12
    out["training"] = train_meta(name)
    tl = HERE / "results" / "stage3" / f"trainloss_{name}.json"
    if tl.exists():
        out["loss_on_design_members"] = {k: v for k, v in json.loads(tl.read_text()).items() if k != "per_member"}
    return out


def slope_fit(N, W):
    """W: (n_sizes, n_members). Common slope, member intercepts."""
    ns, nm = W.shape
    y = np.log10(W).T.ravel()  # member-major
    x = np.tile(np.log10(N), nm)
    A = np.zeros((ns * nm, nm + 1))
    A[:, 0] = x
    for m in range(nm):
        A[m * ns:(m + 1) * ns, 1 + m] = 1.0
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    dof = len(y) - A.shape[1]
    se = float(np.sqrt(res @ res / dof * np.linalg.inv(A.T @ A)[0, 0])) if dof > 0 else float("nan")
    return float(coef[0]), se, dof


def main():
    evs = {n: load(n) for n in list(BASE.values()) + [CAP]}
    out = {name: summarize(name, ev) for name, ev in evs.items() if ev}
    for name, s in out.items():
        ir, orr = s["in_range"], s["out_of_range"]
        print(f"{name:13s} in-range width {ir['width'][0]:.4f} / {ir['width'][1]:.4f} / {ir['width'][2]:.4f}  "
              f"<1%: {ir['below_1pct']}/12  contains {ir['contains'] + orr['contains']}/20  calib mean "
              f"{s['calib_energy_mean']:.4e} max {s['calib_energy_max']:.4e}  forward {ir['forward_s'][1]:.3f} s")
    # n64 must reproduce Stage 2's evaluation of the same weights
    if "n64" in out and S2RUNS.exists():
        diffs = []
        for k, r in evs["n64"]["rows"].items():
            r2 = json.loads((S2RUNS / f"{k}.json").read_text())
            diffs.append(abs(r["rigorous"]["width"] / r2["rigorous"]["width"] - 1))
        out["n64_vs_stage2_max_rel_width_diff"] = float(max(diffs))
        print("n64 vs Stage 2 evaluation, max relative width difference:", max(diffs))
    sizes = [n for n in BASE if BASE[n] in out]
    fit = {}
    if len(sizes) >= 2:
        N = np.array(sizes, float)
        mem = sorted(out[BASE[sizes[0]]]["in_range"]["width_per_member"])
        W = np.array([[out[BASE[n]]["in_range"]["width_per_member"][m] for m in mem] for n in sizes])
        b, se, dof = slope_fit(N, W)
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(10000):
            idx = rng.integers(0, W.shape[1], W.shape[1])
            boot.append(slope_fit(N, W[:, idx])[0])
        per_member = [float(np.polyfit(np.log10(N), np.log10(W[:, j]), 1)[0]) for j in range(W.shape[1])]
        fit = dict(sizes=sizes, slope=b, slope_se=se, dof=dof,
                   slope_bootstrap_95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                   slope_per_member=mmm(per_member),
                   slope_median_width=float(np.polyfit(np.log10(N), np.log10(np.median(W, 1)), 1)[0]),
                   slope_max_width=float(np.polyfit(np.log10(N), np.log10(W.max(1)), 1)[0]),
                   local_slopes_median=[float(np.log10(np.median(W[i + 1]) / np.median(W[i])) / np.log10(N[i + 1] / N[i]))
                                        for i in range(len(sizes) - 1)],
                   local_slopes_per_member=[mmm(np.log10(W[i + 1] / W[i]) / np.log10(N[i + 1] / N[i]))
                                            for i in range(len(sizes) - 1)],
                   width_ratio_per_member=[mmm(W[i + 1] / W[i]) for i in range(len(sizes) - 1)])
        C = np.array([out[BASE[n]]["calib_energy_mean"] for n in sizes])
        fit["calib_slope"] = float(np.polyfit(np.log10(N), np.log10(C), 1)[0])
        cal_mem = np.array([[r["energy"] for r in evs[BASE[n]]["calib"]["per_member"]] for n in sizes])
        bc, sec, dofc = slope_fit(N, cal_mem)
        fit.update(calib_slope_member_intercepts=bc, calib_slope_se=sec, calib_dof=dofc)
        if b + 2 * se < 0:  # only when the slope is distinguishable from zero
            # N at which the widest member would reach 1 % if the fitted power law held (extrapolation)
            fit["extrapolated_N_for_max_below_1pct"] = float(N[-1] * (0.01 / W[-1].max()) ** (1 / b))
        else:
            fit["extrapolated_N_for_max_below_1pct"] = "not computed: slope not distinguishable from zero"
        print("scaling fit:", json.dumps(fit, indent=1))
    if CAP in out and "n256" in out:
        a, c = out["n256"]["in_range"]["width_per_member"], out[CAP]["in_range"]["width_per_member"]
        out["capacity_vs_n256_width_ratio"] = mmm([c[k] / a[k] for k in a])
        out["capacity_vs_n256_calib_ratio"] = out[CAP]["calib_energy_mean"] / out["n256"]["calib_energy_mean"]
        print("capacity / n256 width ratio:", out["capacity_vs_n256_width_ratio"], "calib ratio",
              out["capacity_vs_n256_calib_ratio"])
    write_json(HERE / "results" / "stage3.json", dict(variants=out, scaling=fit))
    figure(out, sizes)


def figure(out, sizes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#1f1f1e", "#8a8984"
    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=150)
    N = np.array(sizes, float)
    mem = sorted(out[BASE[sizes[0]]]["in_range"]["width_per_member"])
    W = 100 * np.array([[out[BASE[n]]["in_range"]["width_per_member"][m] for m in mem] for n in sizes])
    for j in range(W.shape[1]):
        ax.plot(N, W[:, j], color=blue, alpha=0.18, lw=1, zorder=1)
    med = np.median(W, 1)
    ax.fill_between(N, W.min(1), W.max(1), color=blue, alpha=0.12, lw=0, zorder=0)
    ax.plot(N, med, color=blue, lw=2, marker="o", ms=6, zorder=3, label="base FNO, median (band: min-max, lines: members)")
    if CAP in out:
        c = 100 * np.array(list(out[CAP]["in_range"]["width_per_member"].values()))
        x = 256 * 1.08
        ax.errorbar([x], [np.median(c)], yerr=[[np.median(c) - c.min()], [c.max() - np.median(c)]], color=orange,
                    marker="s", ms=6, lw=2, capsize=3, zorder=4, label="2x Fourier modes, N = 256 (median, min-max)")
    ax.axhline(1.0, color=muted, lw=1, ls="--", zorder=0)
    ax.text(46, 1.0, "1 %", color=muted, va="bottom", ha="left", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([64, 128, 256])
    ax.set_xticklabels(["64", "128", "256"])
    ax.minorticks_off()
    yt = [0.5, 0.7, 1.0, 1.5]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.set_xlim(45, 300)
    ax.set_xlabel("training members N", color=ink)
    ax.set_ylabel("certified width, in range (%)", color=ink)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    p = HERE / "results" / "stage3" / "width_vs_n.png"
    fig.savefig(p)
    print("figure:", p)


if __name__ == "__main__":
    main()
