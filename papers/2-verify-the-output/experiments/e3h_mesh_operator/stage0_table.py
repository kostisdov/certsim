"""Summarize results/stage0.json per case (ranges over members and seeds); writes results/stage0_summary.json.

    uv run --project ../../../.. python stage0_table.py
"""

import json
import re

from hcommon import HERE


def main():
    d = json.loads((HERE / "results" / "stage0.json").read_text())
    cases = {}
    for r in d["rows"]:
        key = re.sub(r" \(seed \d+\)", "", r["case"])
        cases.setdefault(key, []).append(r)
    out = {}
    print("| Case | n | Certified width (rel. to true Z), min - max | eta, min - max | float64 on triangles: width | contains truth |")
    print("|---|---|---|---|---|---|")
    for key, rows in cases.items():
        w = [x["rigorous"]["width"] for x in rows]
        e = [x["rigorous"]["eta"] for x in rows]
        nat = [x["native_f64"]["width"] for x in rows if "native_f64" in x]
        out[key] = dict(n=len(rows), width=[min(w), max(w)], eta=[min(e), max(e)],
                        native_width=[min(nat), max(nat)] if nat else None, contains=sum(x["contains"] for x in rows))
        ns = f"{min(nat):.2g} - {max(nat):.2g}" if nat else ""
        print(f"| {key} | {len(rows)} | {min(w):.2g} - {max(w):.2g} | {min(e):.2g} - {max(e):.2g} | {ns} | {out[key]['contains']} of {len(rows)} |")
    (HERE / "results" / "stage0_summary.json").write_text(json.dumps(dict(sigma_v=d["sigma_v"], sigma_psi=d["sigma_psi"],
                                                                          white_fraction=d["white_fraction"], cases=out), indent=1))


if __name__ == "__main__":
    main()
