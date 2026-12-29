"""Step S9 (equation 1, Table II notes): weighted least squares with absorbed fixed effects and standard errors clustered by
one variable. The absorbed effects are removed by alternating weighted projections (the method of reghdfe)."""
import numpy as np
import pandas as pd


def demean(v, groups, w, tol, maxit):
    """Remove from v its weighted projection on the dummies of every grouping in `groups` (alternating projections)."""
    v = v.astype(float).copy()
    sw = [np.bincount(g, weights=w) for g in groups]
    for it in range(maxit):
        old = v.copy()
        for g, s in zip(groups, sw):
            v -= (np.bincount(g, weights=w * v) / s)[g]
        if np.max(np.abs(v - old)) < tol:
            return v, it + 1
    raise RuntimeError("fixed effects did not converge")


def connected_components(a, b):
    """Number of connected groups of the bipartite graph of two groupings (for the redundant effects)."""
    na, nb = a.max() + 1, b.max() + 1
    parent = np.arange(na + nb)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for x, y in set(zip(a.tolist(), (b + na).tolist())):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
    return len({find(x) for x in range(na + nb)})


def nested(fe, cl):
    """True when every level of fe lies within one cluster."""
    return bool((pd.Series(cl).groupby(fe).nunique() == 1).all())


def wls_fe(y, x, fes, w, cl, small_sample="reghdfe", tol=1e-12, maxit=10000):
    """y, x: arrays; fes: list of integer-coded fixed effects; w: weights; cl: cluster labels.
    Returns dict with beta, se, n, r2, number of clusters."""
    w = np.asarray(w, float)
    groups = [pd.factorize(f)[0] for f in fes]
    yt, _ = demean(y, groups, w, tol, maxit)
    xt, _ = demean(x, groups, w, tol, maxit)
    sxx = np.sum(w * xt * xt)
    beta = np.sum(w * xt * yt) / sxx
    e = yt - beta * xt
    clc = pd.factorize(cl)[0]
    score = np.bincount(clc, weights=w * xt * e)
    G = clc.max() + 1
    n = len(y)
    # degrees of freedom of the absorbed effects, as reghdfe counts them: effects nested in the clusters count 0;
    # the others count their levels less the redundant ones (one per connected group with an earlier set).
    df_a = 0
    counted = []
    for g in groups:
        if nested(g, clc):
            continue
        lv = g.max() + 1
        red = 1 if not counted else connected_components(counted[0], g)
        df_a += lv - red
        counted.append(g)
    k = 1 + df_a
    if small_sample == "reghdfe":
        q = (G / (G - 1)) * ((n - 1) / (n - k))
    elif small_sample == "none":
        q = 1.0
    else:
        raise ValueError(small_sample)
    se = np.sqrt(q * np.sum(score ** 2)) / sxx
    ybar = np.sum(w * y) / np.sum(w)
    r2 = 1 - np.sum(w * e * e) / np.sum(w * (y - ybar) ** 2)
    return {"beta": beta, "se": se, "n": n, "r2": r2, "clusters": int(G), "df_absorbed_not_nested": int(df_a)}
