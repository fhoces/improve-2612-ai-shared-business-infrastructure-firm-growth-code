"""Steps S1 to S6 of the paper (sections 3.1 and 3.2): the firm sample, the treatment month of each firm and the cohorts.

Months are handled as integers: year * 12 + (month - 1).
"""
import os
import sys

import numpy as np
import pandas as pd


def mi(s):
    """'YYYY-MM' -> month integer."""
    y, m = str(s)[:7].split("-")
    return int(y) * 12 + int(m) - 1


def ms(i):
    """month integer -> 'YYYY-MM'."""
    return "%04d-%02d" % (i // 12, i % 12 + 1)


def load(inputs, cfg):
    """Read the four files and rename their columns to the names used in this code."""
    out = {}
    for key, fname in cfg["files"].items():
        path = os.path.join(inputs, fname)
        if not os.path.exists(path):
            sys.exit("STOP: input file missing: %s (expected %s in the inputs folder)" % (key, fname))
        cols = cfg["columns"][key]
        df = pd.read_csv(path, dtype={cols["firm_id"]: str})
        missing = [c for c in cols.values() if c not in df.columns]
        if missing:
            sys.exit("STOP: %s lacks the columns %s; map them in code/settings.json" % (fname, missing))
        df = df.rename(columns={v: k for k, v in cols.items()})[list(cols)]
        if "month" in df.columns:
            df["month"] = df["month"].map(mi)
        if key == "firms":
            df["open_month"] = df["open_month"].map(mi)
            if df["firm_id"].duplicated().any():
                sys.exit("STOP: firms.csv has repeated firm_id")
        out[key] = df
    return out


def active_months(tx, cfg):
    """Firm-months with at least one transaction (S2). A month with no row has no transaction."""
    ok = tx["orders"].fillna(0) >= cfg["active_min_orders"]
    if cfg["active_needs_positive_sales"]:
        ok &= tx["sales"].fillna(0) > 0
    return tx.loc[ok, ["firm_id", "month"]].drop_duplicates()


def restrict(firms, tx, cfg, log=None):
    """S1 to S4. Returns the kept firms and a table of counts after each step."""
    counts = [("all firms", len(firms))]
    f = firms.sort_values("firm_id").reset_index(drop=True)
    if cfg["draw_sample"]:
        rng = np.random.default_rng(cfg["sample_seed"])
        k = int(round(cfg["sample_share"] * len(f)))
        f = f.iloc[np.sort(rng.choice(len(f), size=k, replace=False))]
        counts.append(("S1 random draw", len(f)))
    p0, p1 = mi(cfg["panel_first"]), mi(cfg["panel_last"])
    act = active_months(tx, cfg)
    act = act[(act["month"] >= p0) & (act["month"] <= p1)]
    n_act = act.groupby("firm_id")["month"].nunique()
    full = set(n_act.index[n_act == (p1 - p0 + 1)])
    f = f[f["firm_id"].isin(full)]
    counts.append(("S2 a transaction in every month", len(f)))
    s0, s1 = mi(cfg["size_window_first"]), mi(cfg["size_window_last"])
    pre = tx[(tx["month"] >= s0) & (tx["month"] <= s1)].groupby("firm_id")["sales"].sum()
    pre_sales = f["firm_id"].map(pre).fillna(0.0)
    f = f[pre_sales.values <= cfg["size_cap_rmb"]]
    counts.append(("S3 pre-launch annual sales at most the cap", len(f)))
    f = f[f["goods_type"].isin(cfg["goods_keep"])]
    counts.append(("S4 physical goods", len(f)))
    return f.reset_index(drop=True), counts


def treatment(firms, ai, cfg):
    """S5 and S6: status of each kept firm ('treated', 'never', 'excluded', 'outside_cohorts') and its treatment month G."""
    fn = cfg["function_names"]
    use = ai[(ai["requests"].fillna(0) > 0) & ai["firm_id"].isin(firms["firm_id"])]
    first = use.groupby(["firm_id", "function"])["month"].min().unstack()
    cg = first.get(fn["content_generation"], pd.Series(dtype=float)).reindex(firms["firm_id"])
    bo = first.get(fn["business_operation"], pd.Series(dtype=float)).reindex(firms["firm_id"])
    w0, w1 = mi(cfg["never_window_first"]), mi(cfg["never_window_last"])
    inwin = use[(use["month"] >= w0) & (use["month"] <= w1)]
    any_use = set(inwin["firm_id"])
    st = pd.DataFrame({"firm_id": firms["firm_id"].values, "cg": cg.values, "bo": bo.values})
    both = st["cg"].notna() & st["bo"].notna()
    close = both & ((st["cg"] - st["bo"]).abs() <= cfg["adoption_gap_max"])
    st["G"] = np.where(close, np.fmin(st["cg"], st["bo"]), np.nan)
    st["status"] = "excluded"
    st.loc[~st["firm_id"].isin(any_use), "status"] = "never"
    st.loc[close, "status"] = "treated"
    c0, c1 = mi(cfg["cohort_first"]), mi(cfg["cohort_last"])
    out = close & ((st["G"] < c0) | (st["G"] > c1))
    st.loc[out, "status"] = "outside_cohorts"
    return st
