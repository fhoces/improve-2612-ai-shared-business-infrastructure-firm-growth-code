"""Tests of our code for study 2612. Made-up data only: no number here is a number of the paper, except T10, which checks
arithmetic on numbers the paper prints (test/targets.tsv).

    python3 test/run_tests.py [--code <code folder>] [--fake <made-up inputs>] [--write <checks file>]

Each check prints: passed/failed, name, ours, target. Exit code 1 when any check fails.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--code", default=os.path.join(ROOT, "code"))
ap.add_argument("--fake", default=os.path.join(HERE, "fake40k"))
ap.add_argument("--write", default=None)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.code))
for m in ("sample", "match", "stack", "hdfe", "run_all"):
    sys.modules.pop(m, None)
sample = importlib.import_module("sample")
run_all = importlib.import_module("run_all")
CFG = json.load(open(os.path.join(args.code, "settings.json")))
mi = sample.mi

results = []


def check(name, ok, ours, target):
    results.append(("passed" if ok else "failed", name, str(ours), str(target)))


def months(a, b):
    return ["%04d-%02d" % (m // 12, m % 12 + 1) for m in range(mi(a), mi(b) + 1)]


# ---------- T1 sample steps on hand-built records ----------
def t1():
    cfg = dict(CFG, draw_sample=False)
    panel = months("2023-10", "2025-07")
    pre = months("2023-04", "2023-09")
    rows, firms = [], []

    def firm(fid, goods="physical"):
        firms.append(dict(firm_id=fid, open_month="2015-01", province=11, level1_category="S01", level2_category="0101",
                          flagship=0, goods_type=goods))

    def add(fid, ms_, sales=100.0, orders=2):
        for m in ms_:
            rows.append(dict(firm_id=fid, month=mi(m), sales=sales, orders=orders, avg_order_price=sales / max(orders, 1)))
    firm("1"); add("1", pre + panel)                                      # keep
    firm("2"); add("2", panel[:5] + panel[6:])                             # one month missing: drop
    firm("3"); add("3", panel[:9]); add("3", panel[9:10], 0.0, 0); add("3", panel[10:])   # a month with no order: drop
    firm("4"); add("4", panel); add("4", ["2023-04"], 5_000_000 - 100.0 * 6, 2)          # exactly at the cap: keep
    firm("5"); add("5", panel); add("5", ["2023-04"], 5_000_000 - 100.0 * 6 + 1, 2)      # one RMB above: drop
    firm("6"); add("6", [m for m in panel if not ("2024-04" <= m <= "2024-09")])
    add("6", months("2024-04", "2024-09"), 2_000_000.0, 50)               # large sales after the window only: keep
    firm("7", "virtual"); add("7", panel)                                  # not physical goods: drop
    firm("8"); add("8", panel); add("8", ["2024-03"], 6_000_000.0, 3)      # large sales in March 2024 (in the window): drop
    f = pd.DataFrame(firms)
    f["open_month"] = f["open_month"].map(mi)
    tx = pd.DataFrame(rows).groupby(["firm_id", "month"], as_index=False).agg(sales=("sales", "sum"), orders=("orders", "sum"),
                                                                              avg_order_price=("avg_order_price", "first"))
    kept, _ = sample.restrict(f, tx, cfg)
    check("T1 hand-built sample: firms kept", sorted(kept["firm_id"]) == ["1", "4", "6"], sorted(kept["firm_id"]), ["1", "4", "6"])


# ---------- T2 treatment and cohorts on hand-built records ----------
def t2():
    f = pd.DataFrame({"firm_id": list("abcdefgh")})
    ai = [("a", "content_generation", "2024-07", 3), ("a", "business_operation", "2024-08", 1),     # treated, G July 2024
          ("b", "business_operation", "2024-07", 1), ("b", "content_generation", "2024-09", 5),     # two months apart: excluded
          ("c", "content_generation", "2024-05", 2),                                               # one function: excluded
          ("d", "content_generation", "2024-10", 0),                                               # no request: never
          ("e", "content_generation", "2024-06", 1), ("e", "business_operation", "2024-07", 1),     # G June 2024: outside
          ("f", "content_generation", "2025-02", 1), ("f", "business_operation", "2025-02", 9),     # same month: G Feb 2025
          ("g", "content_generation", "2024-03", 4),                                               # pilot user: excluded
          ("h", "business_operation", "2025-07", 1), ("h", "content_generation", "2025-06", 1)]    # G June 2025: treated
    ai = pd.DataFrame(ai, columns=["firm_id", "function", "month", "requests"])
    ai["month"] = ai["month"].map(mi)
    st = sample.treatment(f, ai, CFG).set_index("firm_id")
    want = {"a": ("treated", "2024-07"), "b": ("excluded", None), "c": ("excluded", None), "d": ("never", None),
            "e": ("outside_cohorts", "2024-06"), "f": ("treated", "2025-02"), "g": ("excluded", None), "h": ("treated", "2025-06")}
    got = {k: (st.loc[k, "status"], None if np.isnan(st.loc[k, "G"]) else "%04d-%02d" % (int(st.loc[k, "G"]) // 12, int(st.loc[k, "G"]) % 12 + 1))
           for k in want}
    check("T2 hand-built treatment and cohort", got == want, {k: v for k, v in got.items() if v != want[k]} or "all equal", "all equal")


# ---------- tests on the made-up platform ----------
def on_fake(cfg):
    return run_all.build(args.fake, cfg)


def t3_sample_vs_truth(b):
    """Sample and status against what the generator knows, recomputed here without our code."""
    truth = pd.read_csv(os.path.join(args.fake, "truth.csv"), dtype={"firm_id": str}, keep_default_na=False)
    tx = pd.read_csv(os.path.join(args.fake, "transactions.csv"), dtype={"firm_id": str})
    fr = pd.read_csv(os.path.join(args.fake, "firms.csv"), dtype={"firm_id": str})
    win = tx[(tx["month"] >= "2023-04") & (tx["month"] <= "2024-03")].groupby("firm_id")["sales_rmb"].sum()
    ok = tx[(tx["month"] >= "2023-10") & (tx["month"] <= "2025-07") & (tx["orders"] > 0) & (tx["sales_rmb"] > 0)]
    full = ok.groupby("firm_id")["month"].nunique() == 22
    want = set(fr.loc[(fr["goods_type"] == "physical"), "firm_id"]) & set(full.index[full]) & set(win.index[win <= 5e6])
    got = set(b["firms"]["firm_id"])
    check("T3 sample = firms recomputed from the raw files (no draw)", got == want, len(got ^ want), 0)
    t = truth.set_index("firm_id").loc[sorted(got)]
    cg = t["cg_first"].map(lambda s: mi(s) if s else np.nan)
    bo = t["bo_first"].map(lambda s: mi(s) if s else np.nan)
    G = np.fmin(cg, bo)
    exp_treated = (cg - bo).abs().le(1) & G.between(mi("2024-07"), mi("2025-06"))
    st = b["status"].set_index("firm_id").loc[sorted(got)]
    check("T3 treated firms = generator's joint adopters in cohorts", ((st["status"] == "treated") == exp_treated).all(),
          int(((st["status"] == "treated") != exp_treated).sum()), 0)
    check("T3 treatment month = earlier of the two first months", np.allclose(st.loc[exp_treated, "G"], G[exp_treated]),
          "", "")
    check("T3 never-adopters = generator's firms with no use", ((st["status"] == "never") == (t["kind"] == "never")).all(),
          int(((st["status"] == "never") != (t["kind"] == "never")).sum()), 0)


def t4_controls(b):
    ai = pd.read_csv(os.path.join(args.fake, "ai_use.csv"), dtype={"firm_id": str})
    used = set(ai.loc[(ai["requests"] > 0) & (ai["month"] >= "2023-10") & (ai["month"] <= "2025-07"), "firm_id"])
    ctrl = set(b["units"].loc[b["units"]["treat"] == 0, "firm_id"])
    check("T4 no control firm made any AI request in the sample period", not (ctrl & used), len(ctrl & used), 0)


def t5_matching(b):
    tx = pd.read_csv(os.path.join(args.fake, "transactions.csv"), dtype={"firm_id": str})
    tx["m"] = tx["month"].map(mi)
    bad = 0
    total = 0
    rng = np.random.default_rng(3)
    cov_bad = 0
    for G, c in b["covs"].items():
        ctrl = c[(c["treat"] == 0) & c["score"].notna()]
        pairs = b["pairs"][b["pairs"]["G"] == G]
        for _, r in pairs.iterrows():
            s = c.loc[r["treated"], "score"]
            d = (ctrl["score"] - s).abs()
            best = d.min()
            total += 1
            if abs(abs(c.loc[r["control"], "score"] - s) - best) > 1e-15:
                bad += 1
        # covariates recomputed from the raw file for 5 firms of this cohort
        for fid in rng.choice(c.index.to_numpy(), size=min(5, len(c)), replace=False):
            ms_ = range(mi("2023-10"), G)
            ser = tx[(tx["firm_id"] == fid)].set_index("m")["sales_rmb"].reindex(ms_).fillna(0)
            if abs(np.log1p(ser).mean() - c.loc[fid, "log1p_sales"]) > 1e-9:
                cov_bad += 1
    check("T5 each treated firm matched to a never-adopter at the smallest score distance (brute force)", bad == 0,
          "%d of %d not nearest" % (bad, total), 0)
    check("T5 pre-treatment mean of log(1+sales) recomputed from the raw file (5 firms a cohort)", cov_bad == 0, cov_bad, 0)
    u = b["units"]
    per = u.groupby(["G", "treat"])["weight"].sum().unstack()
    n_t = u[u["treat"] == 1].groupby("G").size()
    check("T6 control weights sum to the number of treated in each cohort", np.allclose(per[0], n_t), (per[0] - n_t).abs().max(), 0)
    check("T6 one unit per firm and cohort (repeated matches consolidated)", not u.duplicated(["G", "firm_id"]).any(),
          int(u.duplicated(["G", "firm_id"]).sum()), 0)
    check("T6 controls used more than once exist (matching with replacement)", (u.loc[u["treat"] == 0, "weight"] > 1).any(),
          int((u.loc[u["treat"] == 0, "weight"] > 1).sum()), "> 0")


def t7_stack(b):
    p = b["panel"]
    n_m = p.groupby("unit")["month"].agg(["nunique", "min", "max"])
    ok = (n_m["nunique"] == 22).all() and (n_m["min"] == mi("2023-10")).all() and (n_m["max"] == mi("2025-07")).all()
    check("T7 every firm-cohort unit observed October 2023 to July 2025 (22 months)", ok, n_m["nunique"].value_counts().to_dict(), {22: len(n_m)})
    want = ((p["treat"] == 1) & (p["month"] >= p["G"])).astype(int)
    check("T7 Treat x Post is 1 exactly for treated units from the treatment month", (p["treat_post"] == want).all(),
          int((p["treat_post"] != want).sum()), 0)
    check("T7 observations = 22 x firm-cohort units", len(p) == 22 * len(b["units"]), len(p), 22 * len(b["units"]))
    # added by the second check (29 December 2026): weights, outcome and control pool, recomputed outside the stacking code
    cnt = b["pairs"].groupby(["G", "control"]).size()
    pw = p.groupby("unit").agg(G=("G", "first"), firm_id=("firm_id", "first"), treat=("treat", "first"),
                                wmin=("weight", "min"), wmax=("weight", "max"))
    want_w = np.where(pw["treat"] == 1, 1.0, [cnt.get((g, f), 0) for g, f in zip(pw["G"], pw["firm_id"])])
    bad_w = int(((pw["wmin"] != want_w) | (pw["wmax"] != want_w)).sum())
    check("T7 panel weight of each unit = 1 for a treated firm, times matched in its cohort for a control", bad_w == 0, bad_w, 0)
    tx = pd.read_csv(os.path.join(args.fake, "transactions.csv"), dtype={"firm_id": str})
    tx["m"] = tx["month"].map(mi)
    raw = tx.groupby(["firm_id", "m"])["sales_rmb"].sum()
    rows = p.sample(n=min(2000, len(p)), random_state=5)
    want_y = np.log1p([raw.get((f, m), 0.0) for f, m in zip(rows["firm_id"], rows["month"])])
    bad_y = int((np.abs(rows["y_sales"].to_numpy() - want_y) > 1e-9).sum())
    check("T7 outcome = log(1 + sales) recomputed from the raw file (2,000 rows)", bad_y == 0, bad_y, 0)
    never = set(b["status"].loc[b["status"]["status"] == "never", "firm_id"])
    bad_pool = sum(set(c.index[c["treat"] == 0]) != never for c in b["covs"].values())
    check("T6 each cohort's control pool = every never-adopter of the sample", bad_pool == 0, bad_pool, 0)


def t8_regression(b):
    """Slope and clustered SE against a dummy-variable regression written here, on three cohorts of the made-up panel."""
    p = b["panel"]
    Gs = sorted(p["G"].unique())[:3]
    units = p.loc[p["G"].isin(Gs), "unit"].unique()
    sub = p[p["unit"].isin(units[::3])].copy()
    cfg = dict(CFG, small_sample="none")
    ours = run_all.estimate(sub, cfg, "sales")
    y = sub["y_sales"].to_numpy()
    x = sub["treat_post"].to_numpy(float)
    w = sub["weight"].to_numpy(float)
    D1 = pd.get_dummies(sub["unit"].astype(str), dtype=float).to_numpy()
    D2 = pd.get_dummies(sub["G"].astype(str) + "_" + sub["month"].astype(str), dtype=float).to_numpy()[:, 1:]
    X = np.column_stack([x, D1, D2])
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    e = y - X @ coef
    XtWX_inv = np.linalg.pinv((X * w[:, None]).T @ X)
    fr = pd.read_csv(os.path.join(args.fake, "firms.csv"), dtype={"firm_id": str, "level2_category": str})
    cl = sub["firm_id"].map(fr.set_index("firm_id")["level2_category"]).to_numpy()   # from the raw file, not from our panel
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cl):
        k = cl == c
        sc = (X[k] * (w[k] * e[k])[:, None]).sum(axis=0)
        meat += np.outer(sc, sc)
    se = np.sqrt((XtWX_inv @ meat @ XtWX_inv)[0, 0])
    check("T8 slope against dummy-variable WLS", abs(ours["beta"] - coef[0]) < 1e-8, "%.10f" % ours["beta"], "%.10f" % coef[0])
    check("T8 SE clustered by Level-2 category against the sandwich written here", abs(ours["se"] - se) < 1e-8,
          "%.10f" % ours["se"], "%.10f" % se)
    tss = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    r2 = 1 - np.sum(w * e * e) / tss
    check("T8 R-squared against dummy-variable WLS", abs(ours["r2"] - r2) < 1e-8, "%.8f" % ours["r2"], "%.8f" % r2)


def t9_estimate(b, label):
    """Estimate against the planted effect. Oracle computed here from the generator's effect path and the cohort sizes: in each
    cohort the stacked design gives the mean effect over its post months; cohorts are weighted by n_g * p_g * (1 - p_g)."""
    tj = json.load(open(os.path.join(args.fake, "truth.json")))
    u = b["units"]
    num = den = 0.0
    for G, n in u[u["treat"] == 1].groupby("G").size().items():
        e = np.arange(0, mi("2025-07") - G + 1)
        eff = tj["effect_a"] + tj["effect_b"] * np.minimum(e, tj["effect_cap"])
        pg = len(e) / 22
        num += n * pg * (1 - pg) * eff.mean()
        den += n * pg * (1 - pg)
    oracle = num / den
    r = run_all.estimate(b["panel"], CFG, "sales")
    z = (r["beta"] - oracle) / r["se"]
    check("T9 %s: estimate (SE) against planted effect, |z| < 4" % label, abs(z) < 4,
          "%.4f (%.4f), z=%.2f" % (r["beta"], r["se"], z), "%.4f" % oracle)
    rp = run_all.estimate(b["panel"], CFG, "avg_order_price")
    check("T9 %s: average order price (no planted effect), |z| < 4" % label, abs(rp["beta"] / rp["se"]) < 4,
          "%.4f (%.4f)" % (rp["beta"], rp["se"]), "0")


def t10_printed():
    t = pd.read_csv(os.path.join(HERE, "targets.tsv"), sep="\t").set_index("item")["value"]
    pc = run_all.pct_change(t["beta_sales"])
    check("T10 printed coefficient gives the printed percent (Table II, col 1)", round(pc, 1) == t["pct_sales"], "%.2f" % pc, t["pct_sales"])
    pc2 = run_all.pct_change(t["beta_orders"])
    check("T10 printed coefficient gives the printed percent (Table II, col 2)", round(pc2, 1) == t["pct_orders"], "%.2f" % pc2, t["pct_orders"])
    check("T10 printed N = 22 months x (pairs + consolidated control units)", t["n_obs"] % 22 == 0 and t["n_obs"] // 22 > t["pairs"],
          "%d / 22 = %d" % (t["n_obs"], t["n_obs"] // 22), "integer above the pairs")


t1()
t2()
b0 = on_fake(dict(CFG, draw_sample=False))
t3_sample_vs_truth(b0)
t4_controls(b0)
t5_matching(b0)
t7_stack(b0)
t8_regression(b0)
t9_estimate(b0, "no draw")
b1 = on_fake(CFG)
t9_estimate(b1, "80% draw")
t10_printed()

lines = ["\t".join(r) for r in results]
n_ok = sum(r[0] == "passed" for r in results)
lines.append("%d of %d checks passed. Made-up data: no number of the paper, except T10 (arithmetic on printed numbers)." % (n_ok, len(results)))
print("\n".join(lines))
if args.write:
    open(args.write, "w").write("\n".join(lines) + "\n")
sys.exit(0 if n_ok == len(results) else 1)
