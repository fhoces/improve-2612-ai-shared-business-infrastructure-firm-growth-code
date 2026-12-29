"""From the platform's firm-month records to Table II, Panel A (matched stacked difference in differences).

    python3 code/run_all.py <inputs folder> [--out <folder>] [--settings <file>]

Our code, written from NBER Working Paper 36003 (November 2026), never run on the authors' data.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sample import load, restrict, treatment, mi, ms  # noqa: E402
from match import Panels, match_cohort  # noqa: E402
from stack import stack  # noqa: E402
from hdfe import wls_fe  # noqa: E402


def build(inputs, cfg):
    d = load(inputs, cfg)
    firms, counts = restrict(d["firms"], d["transactions"], cfg)
    st = treatment(firms, d["ai_use"], cfg)
    P = Panels(firms, d["transactions"], d["operations"], cfg)
    never = st.loc[st["status"] == "never", "firm_id"].tolist()
    units, pairs, covs = [], [], {}
    for G in range(mi(cfg["cohort_first"]), mi(cfg["cohort_last"]) + 1):
        tr = st.loc[(st["status"] == "treated") & (st["G"] == G), "firm_id"].tolist()
        if not tr:
            continue
        u, p, c = match_cohort(G, tr, never, firms, P, cfg)
        units.append(u)
        pairs.append(p)
        covs[G] = c
    units = pd.concat(units, ignore_index=True)
    pairs = pd.concat(pairs, ignore_index=True)
    panel = stack(units, firms, P, cfg)
    return {"firms": firms, "counts": counts, "status": st, "units": units, "pairs": pairs, "covs": covs, "panel": panel, "data": d}


def pct_change(beta):
    """Percentage effect as in Table II notes: 100[exp(beta) - 1]."""
    return 100 * (np.exp(beta) - 1)


def estimate(panel, cfg, outcome):
    w = panel["weight"].to_numpy() if cfg["weights"] == "analytic" else np.ones(len(panel))
    return wls_fe(panel["y_" + outcome].to_numpy(), panel["treat_post"].to_numpy(),
                  [panel["unit"].to_numpy(), panel["cohort_month"].to_numpy()], w,
                  panel[cfg["cluster"]].to_numpy(), cfg["small_sample"], cfg["hdfe_tol"], cfg["hdfe_maxit"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "out"))
    ap.add_argument("--settings", default=os.path.join(HERE, "settings.json"))
    a = ap.parse_args(argv)
    cfg = json.load(open(a.settings))
    os.makedirs(a.out, exist_ok=True)
    b = build(a.inputs, cfg)
    res = {y: estimate(b["panel"], cfg, y) for y in cfg["outcomes"]}
    st, units = b["status"], b["units"]
    lines = ["Table II, Panel A by our code, never run on the authors' data. Inputs folder: " + os.path.basename(os.path.abspath(a.inputs)),
             "Numbers computed from made-up files are tests of the code, not results."]
    for k, v in b["counts"]:
        lines.append("%-45s %d" % (k, v))
    for s in ("treated", "never", "excluded", "outside_cohorts"):
        lines.append("%-45s %d" % ("firms, status " + s, int((st["status"] == s).sum())))
    lines.append("%-45s %d" % ("treated firms left unmatched (no score)", int((st["status"] == "treated").sum()) - len(b["pairs"])))
    lines.append("%-45s %d" % ("adopter-control pairs", len(b["pairs"])))
    lines.append("%-45s %d" % ("unique never-adopters used as controls", b["pairs"]["control"].nunique()))
    lines.append("%-45s %d" % ("firm-cohort units", len(units)))
    lines.append("")
    lines.append("outcome\tbeta\tse\tpct_change\tobservations\tr2\tclusters")
    for y, r in res.items():
        lines.append("%s\t%.4f\t%.5f\t%.1f\t%d\t%.3f\t%d" % (y, r["beta"], r["se"], pct_change(r["beta"]), r["n"], r["r2"], r["clusters"]))
    open(os.path.join(a.out, "main.txt"), "w").write("\n".join(lines) + "\n")
    coh = units.groupby(["G", "treat"]).agg(units=("firm_id", "size"), weight=("weight", "sum")).reset_index()
    coh["G"] = coh["G"].map(ms)
    coh.to_csv(os.path.join(a.out, "cohorts.tsv"), sep="\t", index=False)
    print("\n".join(lines))
    return b, res


if __name__ == "__main__":
    main()
