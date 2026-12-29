"""Made-up platform records shaped as the paper describes them (sections 3.1 and 3.2, Table A.1). Made-up numbers only:
nothing here is a number of the paper, and no result of the paper is planted.

    python3 test/make_fake.py <out folder> [--firms N] [--seed S]

Writes firms.csv, transactions.csv, operations.csv, ai_use.csv, and truth.csv / truth.json (what the generator knows, for the
tests only). Shapes kept from the paper's description: a firm-month panel; many firms sell only in some months (a month with no
sale has no row); a thin upper tail of large firms; physical goods and other goods; content generation from April 2024 (a few
pilot users in March 2024), business operation from July 2024; staggered adoption, with one-function users and firms that adopt
the two functions months apart; larger firms adopt more often.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def mi(y, m):
    return y * 12 + m - 1


def ms(i):
    return "%04d-%02d" % (i // 12, i % 12 + 1)


M0, M1 = mi(2023, 4), mi(2025, 7)          # records from April 2023 (pre-sample) to July 2025
P0 = mi(2023, 10)                          # first month of the analysis panel
CG_LAUNCH, CG_PILOT, BO_LAUNCH = mi(2024, 4), mi(2024, 3), mi(2024, 7)


def tau(e, a, b):
    """Planted effect on log(1 + sales) e months after adoption (e >= 0): a + b * min(e, 6)."""
    return np.where(e >= 0, a + b * np.minimum(np.maximum(e, 0), 6), 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--firms", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--effect", type=float, nargs=2, default=[0.20, 0.03], help="a b of the planted effect a + b min(e, 6)")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    N = a.firms
    os.makedirs(a.out, exist_ok=True)
    months = np.arange(M0, M1 + 1)
    T = len(months)

    ids = rng.choice(np.arange(10_000_000, 99_999_999), size=N, replace=False).astype(str)
    goods = rng.choice(["physical", "virtual", "pharmaceutical", "services"], size=N, p=[0.84, 0.07, 0.03, 0.06])
    n1 = 24
    l1_share = rng.dirichlet(np.full(n1, 2.0))
    l1 = rng.choice(n1, size=N, p=l1_share)
    n2_per = rng.integers(3, 7, size=n1)
    l2_local = np.array([rng.integers(0, n2_per[c]) for c in l1])
    l2_code = np.array(["%02d%02d" % (c + 1, k + 1) for c, k in zip(l1, l2_local)])
    l1_code = np.array(["S%02d" % (c + 1) for c in l1])
    province = rng.integers(11, 66, size=N)
    tenure = rng.gamma(2.0, 3.2, size=N)
    open_month = P0 - np.maximum(1, np.round(12 * tenure)).astype(int)
    large = rng.random(N) < 0.015
    base = np.where(large, rng.normal(13.0, 0.5, N), rng.normal(7.7, 1.5, N))   # log monthly sales
    zs = (base - 7.7) / 1.5
    flagship = (rng.random(N) < 1 / (1 + np.exp(4.0 - 0.6 * zs))).astype(int)
    trend = -0.008 * zs + rng.normal(0, 0.004, N)            # smaller firms grow faster
    logp = rng.normal(4.4, 0.8, N)
    continuous = rng.random(N) < 0.25
    act_p = np.where(continuous, 1.0, rng.uniform(0.2, 0.85, N))

    # shocks by Level-2 category and month (AR(1)), and by Level-1 sector and month
    cats2, c2 = np.unique(l2_code, return_inverse=True)
    d2 = np.zeros((len(cats2), T))
    for t in range(1, T):
        d2[:, t] = 0.7 * d2[:, t - 1] + rng.normal(0, 0.08, len(cats2))
    d1 = rng.normal(0, 0.05, (n1, T))

    # adoption
    cat_eff = rng.normal(0, 0.3, n1)
    z = -0.3 + 0.45 * zs + 0.5 * flagship - 0.04 * (tenure - 6) + cat_eff[l1]
    adopt = rng.random(N) < 1 / (1 + np.exp(-z))
    kind = np.where(adopt, rng.choice(["both_close", "both_far", "cg_only", "bo_only"], size=N, p=[0.55, 0.10, 0.25, 0.10]), "never")
    cg = np.full(N, -1)
    bo = np.full(N, -1)
    gw = np.exp(-0.08 * np.arange(mi(2025, 7) - mi(2024, 6) + 1))
    for i in np.flatnonzero(kind == "both_close"):
        G = mi(2024, 6) + rng.choice(len(gw), p=gw / gw.sum())
        if G == mi(2024, 6):
            cg[i], bo[i] = G, G + 1
        else:
            order = rng.integers(0, 3)
            second = G + rng.integers(0, 2)
            cg[i], bo[i] = (G, second) if order == 0 else (second, G) if order == 1 else (G, G)
    for i in np.flatnonzero(kind == "both_far"):
        cg[i] = rng.integers(CG_LAUNCH, mi(2025, 3) + 1)
        bo[i] = max(BO_LAUNCH, cg[i] + rng.integers(2, 9))
    for i in np.flatnonzero(kind == "cg_only"):
        cg[i] = CG_PILOT if rng.random() < 0.05 else rng.integers(CG_LAUNCH, M1 + 1)
    for i in np.flatnonzero(kind == "bo_only"):
        bo[i] = rng.integers(BO_LAUNCH, M1 + 1)
    cg[cg > M1] = -1
    bo[bo > M1] = -1

    # outcomes
    tt = months[None, :] - P0
    first_use = np.where((cg >= 0) & (bo >= 0), np.minimum(cg, bo), np.maximum(cg, bo))
    e = months[None, :] - first_use[:, None]
    eff = tau(e, *a.effect) * np.where(kind == "both_close", 1.0, 0.5)[:, None] * (first_use >= 0)[:, None]
    ylog = (base[:, None] + trend[:, None] * tt + d2[c2] + d1[l1] + rng.normal(0, 0.45, (N, T)) + eff)
    sales = np.maximum(1.0, np.round(np.expm1(ylog), 2))
    price = np.exp(logp[:, None] + rng.normal(0, 0.15, (N, T)))
    orders = np.maximum(1, np.round(sales / price)).astype(int)
    alive = months[None, :] >= open_month[:, None]
    active = alive & (rng.random((N, T)) < act_p[:, None])
    gap = continuous & (rng.random(N) < 0.03)                 # some steady sellers miss one month in the panel
    for i in np.flatnonzero(gap):
        active[i, rng.integers(P0 - M0, T)] = False
    zero_row = alive & ~active & ~continuous[:, None] & (rng.random((N, T)) < 0.05)   # a record with no order
    fi, ti = np.nonzero(active | zero_row)
    zr = zero_row[fi, ti]
    tx = pd.DataFrame({
        "firm_id": ids[fi], "month": [ms(m) for m in months[ti]],
        "sales_rmb": np.where(zr, 0.0, sales[fi, ti]), "orders": np.where(zr, 0, orders[fi, ti]),
    })
    tx["avg_order_price"] = np.where(tx["orders"] > 0, (tx["sales_rmb"] / tx["orders"].clip(lower=1)).round(2), np.nan)
    prod_base = np.exp(2.3 + 0.4 * zs + rng.normal(0, 0.3, N))
    prod = np.maximum(1, rng.poisson(prod_base[:, None] * np.ones((1, T))))
    oi, oti = np.nonzero(alive)
    ops = pd.DataFrame({"firm_id": ids[oi], "month": [ms(m) for m in months[oti]], "active_products": prod[oi, oti]})

    rows = []
    for fn, first, launch in (("content_generation", cg, CG_PILOT), ("business_operation", bo, BO_LAUNCH)):
        for i in np.flatnonzero(first >= 0):
            for m in range(first[i], M1 + 1):
                if m == first[i] or rng.random() < 0.5:
                    rows.append((ids[i], fn, ms(m), int(rng.integers(1, 40))))
    for i in np.flatnonzero((kind == "never") & (rng.random(N) < 0.01)):   # a record with no request
        rows.append((ids[i], "content_generation", ms(int(rng.integers(CG_LAUNCH, M1 + 1))), 0))
    ai = pd.DataFrame(rows, columns=["firm_id", "function", "month", "requests"]).sample(frac=1, random_state=a.seed)

    firms = pd.DataFrame({"firm_id": ids, "open_month": [ms(m) for m in open_month], "province": province,
                          "level1_category": l1_code, "level2_category": l2_code, "flagship": flagship, "goods_type": goods})
    firms.to_csv(os.path.join(a.out, "firms.csv"), index=False)
    tx.to_csv(os.path.join(a.out, "transactions.csv"), index=False)
    ops.to_csv(os.path.join(a.out, "operations.csv"), index=False)
    ai.to_csv(os.path.join(a.out, "ai_use.csv"), index=False)
    truth = pd.DataFrame({"firm_id": ids, "kind": kind, "cg_first": [ms(m) if m >= 0 else "" for m in cg],
                          "bo_first": [ms(m) if m >= 0 else "" for m in bo], "continuous_no_gap": continuous & ~gap,
                          "large": large})
    truth.to_csv(os.path.join(a.out, "truth.csv"), index=False)
    json.dump({"effect_a": a.effect[0], "effect_b": a.effect[1], "effect_cap": 6, "firms": N, "seed": a.seed},
              open(os.path.join(a.out, "truth.json"), "w"), indent=1)
    print("made-up files in", a.out, "firms", N, "transaction rows", len(tx), "ai rows", len(ai))


if __name__ == "__main__":
    main()
