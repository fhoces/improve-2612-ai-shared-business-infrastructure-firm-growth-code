"""Step S8 (section 3.2, last paragraph; equation 1): stack the cohort samples, each firm-cohort unit over every month of the
common window, with Treat x Post."""
import numpy as np
import pandas as pd

from sample import mi


def stack(units, firms, P, cfg):
    """units: firm_id, treat, weight, G (one row per firm-cohort unit). Returns the firm-cohort-month panel."""
    p0, p1 = mi(cfg["panel_first"]), mi(cfg["panel_last"])
    months = np.arange(p0, p1 + 1)
    T = len(months)
    u = units.reset_index(drop=True)
    rows = np.array([P.pos[f] for f in u["firm_id"]])
    c0 = p0 - P.m0
    sales = P.sales[rows, c0:c0 + T]
    orders = P.orders[rows, c0:c0 + T]
    with np.errstate(divide="ignore", invalid="ignore"):
        price = np.where(orders > 0, sales / orders, 0.0)
    n = len(u)
    panel = pd.DataFrame({
        "unit": np.repeat(np.arange(n), T),
        "firm_id": np.repeat(u["firm_id"].to_numpy(), T),
        "G": np.repeat(u["G"].to_numpy(), T),
        "month": np.tile(months, n),
        "treat": np.repeat(u["treat"].to_numpy(), T),
        "weight": np.repeat(u["weight"].to_numpy(), T),
        "sales": sales.ravel(),
        "orders": orders.ravel(),
        "avg_order_price": price.ravel(),
    })
    panel["post"] = (panel["month"] >= panel["G"]).astype(int)
    panel["treat_post"] = panel["treat"] * panel["post"]
    panel["cohort_month"] = panel["G"] * 10000 + panel["month"]
    panel["level2_category"] = panel["firm_id"].map(firms.set_index("firm_id")["level2_category"]).to_numpy()
    if cfg["cluster"] not in panel.columns:
        panel[cfg["cluster"]] = panel["firm_id"].map(firms.set_index("firm_id")[cfg["cluster"]]).to_numpy()
    for y in cfg["outcomes"]:
        panel["y_" + y] = np.log1p(panel[y])
    return panel
