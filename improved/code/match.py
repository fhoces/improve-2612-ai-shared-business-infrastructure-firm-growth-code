"""Step S7 of the paper (section 3.2, note 10, Table A.2 notes): propensity scores by cohort and nearest-neighbour matching
with replacement, repeated matches consolidated into matching-frequency weights."""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

from sample import mi


def wide(df, col, firm_ids, m0, m1):
    """firm x month array of one variable, months m0..m1; a month with no row is 0."""
    d = df[df["firm_id"].isin(firm_ids) & (df["month"] >= m0) & (df["month"] <= m1)]
    piv = d.pivot_table(index="firm_id", columns="month", values=col, aggfunc="sum")
    piv = piv.reindex(index=firm_ids, columns=range(m0, m1 + 1)).fillna(0.0)
    return piv.to_numpy(dtype=float)


class Panels:
    """Monthly sales, orders and active products of the kept firms, from the first pre-period month to the panel's end."""

    def __init__(self, firms, tx, ops, cfg):
        self.ids = list(firms["firm_id"])
        self.pos = {f: i for i, f in enumerate(self.ids)}
        self.m0 = mi(cfg["pre_period_first"])
        self.m1 = mi(cfg["panel_last"])
        self.sales = wide(tx, "sales", self.ids, self.m0, self.m1)
        self.orders = wide(tx, "orders", self.ids, self.m0, self.m1)
        self.prod = wide(ops, "active_products", self.ids, self.m0, self.m1)


def cohort_covariates(firm_ids, G, firms, P, cfg):
    """Covariates of the propensity model for one cohort with treatment month G (Table A.2 notes)."""
    rows = np.array([P.pos[f] for f in firm_ids])
    cols = slice(0, G - P.m0)           # pre-treatment months: pre_period_first .. G-1
    out = {}
    for name, arr in (("sales", P.sales), ("orders", P.orders), ("active_products", P.prod)):
        a = arr[rows, cols]
        if cfg["ps_time_average"] == "mean_of_log1p":
            out["log1p_" + name] = np.log1p(a).mean(axis=1)
        elif cfg["ps_time_average"] == "log1p_of_mean":
            out["log1p_" + name] = np.log1p(a.mean(axis=1))
        else:
            raise ValueError(cfg["ps_time_average"])
    fi = firms.set_index("firm_id").loc[list(firm_ids)]
    out["tenure_years"] = (mi(cfg["tenure_reference"]) - fi["open_month"].to_numpy()) / 12.0
    out["flagship"] = fi["flagship"].to_numpy(dtype=float)
    out["level1_category"] = fi["level1_category"].astype(str).to_numpy()
    return pd.DataFrame(out, index=list(firm_ids))


def fit_index(X, y, model, maxit=100):
    """Logit or probit by Newton's method with step halving. Returns the linear index."""
    b = np.zeros(X.shape[1])

    def ll(b):
        xb = X @ b
        if model == "logit":
            return np.sum(y * xb - np.logaddexp(0, xb))
        p = np.clip(norm.cdf(xb), 1e-300, 1 - 1e-16)
        return np.sum(y * np.log(p) + (1 - y) * np.log1p(-p))

    cur = ll(b)
    for _ in range(maxit):
        xb = X @ b
        if model == "logit":
            p = expit(xb)
            g = X.T @ (y - p)
            H = (X * (p * (1 - p))[:, None]).T @ X
        else:
            p = np.clip(norm.cdf(xb), 1e-12, 1 - 1e-12)
            d = norm.pdf(xb)
            lam = np.where(y == 1, d / p, -d / (1 - p))
            g = X.T @ lam
            wgt = lam * (lam + xb)
            H = (X * wgt[:, None]).T @ X
        step = np.linalg.solve(H + 1e-10 * np.eye(len(b)), g)
        t = 1.0
        while True:
            nb = b + t * step
            new = ll(nb)
            if new >= cur - 1e-12 or t < 1e-8:
                break
            t /= 2
        b, done = nb, abs(new - cur) < 1e-10
        cur = new
        if done:
            break
    return X @ b


def propensity(cov, treat, cfg):
    """Scores for one cohort sample. Level-1 categories in which every firm is treated or every firm is a control predict
    the outcome perfectly; as in Stata's logit, those firms and their indicator leave the model and get no score."""
    keep = np.ones(len(cov), bool)
    cats = cov["level1_category"].to_numpy()
    if cfg["drop_perfect_predictors"]:
        share = pd.Series(treat).groupby(cats).mean()
        bad = set(share.index[(share == 0) | (share == 1)])
        keep = ~np.isin(cats, list(bad))
    c = cov[keep]
    num = c[["log1p_sales", "log1p_orders", "log1p_active_products", "tenure_years", "flagship"]].to_numpy(float)
    sd = num.std(axis=0)
    sd[sd == 0] = 1.0
    num = (num - num.mean(axis=0)) / sd
    dummies = pd.get_dummies(c["level1_category"], drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([np.ones(len(c)), num, dummies])
    xb = fit_index(X, treat[keep].astype(float), cfg["ps_model"])
    if cfg["score_scale"] == "probability":
        s = expit(xb) if cfg["ps_model"] == "logit" else norm.cdf(xb)
    elif cfg["score_scale"] == "index":
        s = xb
    else:
        raise ValueError(cfg["score_scale"])
    score = np.full(len(cov), np.nan)
    score[keep] = s
    return score


def nearest(t_scores, c_scores, c_ids, caliper=None):
    """For each treated score, the control with the closest score, with replacement; ties go to the smaller firm id.
    Returns positions in the control arrays (-1 when no control is within the caliper)."""
    order = np.lexsort((c_ids, c_scores))
    cs, ci = c_scores[order], c_ids[order]
    idx = np.searchsorted(cs, t_scores, side="left")
    res = np.empty(len(t_scores), dtype=int)
    for k, (s, j) in enumerate(zip(t_scores, idx)):
        cands = []
        if j < len(cs):
            cands.append(j)                                   # first control with score >= s: smallest id among equals
        if j > 0:
            cands.append(np.searchsorted(cs, cs[j - 1], side="left"))  # smallest id among the next lower score
        best = min(cands, key=lambda q: (abs(cs[q] - s), ci[q]))
        if caliper is not None and abs(cs[best] - s) > caliper:
            res[k] = -1
        else:
            res[k] = order[best]
    return res


def match_cohort(G, treated_ids, never_ids, firms, P, cfg):
    """Matched sample of one cohort: rows firm_id, treat, weight (Treat 1 weight 1; controls weight = times matched)."""
    ids = list(treated_ids) + list(never_ids)
    treat = np.r_[np.ones(len(treated_ids), int), np.zeros(len(never_ids), int)]
    cov = cohort_covariates(ids, G, firms, P, cfg)
    score = propensity(cov, treat, cfg)
    t_ok = (treat == 1) & ~np.isnan(score)
    c_ok = (treat == 0) & ~np.isnan(score)
    ids_arr = np.array(ids, dtype=object)
    c_ids = ids_arr[c_ok]
    sort_key = id_rank(c_ids)
    pos = nearest(score[t_ok], score[c_ok], sort_key, cfg["caliper"])
    t_ids = ids_arr[t_ok][pos >= 0]
    matched = c_ids[pos[pos >= 0]]
    pairs = pd.DataFrame({"G": G, "treated": t_ids, "control": matched})
    w = pairs.groupby("control").size()
    units = pd.concat([
        pd.DataFrame({"firm_id": t_ids, "treat": 1, "weight": 1.0}),
        pd.DataFrame({"firm_id": w.index.to_numpy(), "treat": 0, "weight": w.to_numpy(dtype=float)}),
    ], ignore_index=True)
    units["G"] = G
    return units, pairs, cov.assign(score=score, treat=treat)


def id_rank(ids):
    """Order of firm ids for ties: as numbers when every id is a number, else as text."""
    ids = [str(x) for x in ids]
    if all(x.isdigit() for x in ids):
        key = sorted(range(len(ids)), key=lambda k: int(ids[k]))
    else:
        key = sorted(range(len(ids)), key=lambda k: ids[k])
    r = np.empty(len(ids), dtype=float)
    r[key] = np.arange(len(ids))
    return r
