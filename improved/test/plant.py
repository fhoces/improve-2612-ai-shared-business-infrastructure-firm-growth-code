"""Planted errors: each is a change of our code, applied to a copy; the tests must fail on every one.

    python3 test/plant.py [--write <file>]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")

GREEDY = '''
def _greedy(t_scores, c_scores, c_ids, caliper=None):
    taken = np.zeros(len(c_scores), bool)
    res = np.empty(len(t_scores), dtype=int)
    for k, s in enumerate(t_scores):
        d = np.where(taken, np.inf, np.abs(c_scores - s))
        j = int(np.argmin(d))
        res[k] = j
        taken[j] = True
    return res
'''

PLANTS = [
    ("P1 a control that already adopted: one-function users and far-apart adopters join the never-adopters", "sample.py",
     'st.loc[~st["firm_id"].isin(any_use), "status"] = "never"', 'st.loc[~close, "status"] = "never"'),
    ("P2 wrong event window: each stack trimmed to six months before and after adoption", "stack.py",
     '    panel["post"] = (panel["month"] >= panel["G"]).astype(int)',
     '    panel = panel[(panel["month"] >= panel["G"] - 6) & (panel["month"] <= panel["G"] + 6)].reset_index(drop=True)\n'
     '    panel["post"] = (panel["month"] >= panel["G"]).astype(int)'),
    ("P3 Post from the month after adoption", "stack.py",
     'panel["post"] = (panel["month"] >= panel["G"])', 'panel["post"] = (panel["month"] > panel["G"])'),
    ("P4 matching without replacement (greedy), where the paper says with replacement", "match.py",
     '    pos = nearest(score[t_ok], score[c_ok], sort_key, cfg["caliper"])',
     '    pos = _greedy(score[t_ok], score[c_ok], sort_key, cfg["caliper"])'),
    ("P5 matching-frequency weights dropped", "match.py",
     '"weight": w.to_numpy(dtype=float)', '"weight": 1.0'),
    ("P6 covariates averaged over the whole panel, post-treatment months included", "match.py",
     'cols = slice(0, G - P.m0)', 'cols = slice(0, None)'),
    ("P7 standard errors clustered by month", "run_all.py",
     'panel[cfg["cluster"]].to_numpy(), cfg["small_sample"]', 'panel["month"].to_numpy(), cfg["small_sample"]'),
    ("P8 month effects in place of cohort-by-month effects", "run_all.py",
     'panel["cohort_month"].to_numpy()]', 'panel["month"].to_numpy()]'),
    ("P9a activity filter counts the rows present (a row with no order passes)", "sample.py",
     '    act = active_months(tx, cfg)\n', '    act = tx[["firm_id", "month"]].drop_duplicates()\n'),
    ("P9b activity filter lets one missing month pass", "sample.py",
     'full = set(n_act.index[n_act == (p1 - p0 + 1)])', 'full = set(n_act.index[n_act >= (p1 - p0)])'),
    ("P10 size cap on the wrong window (October 2023 to September 2024)", "sample.py",
     'pre = tx[(tx["month"] >= s0) & (tx["month"] <= s1)]', 'pre = tx[(tx["month"] >= s0 + 6) & (tx["month"] <= s1 + 6)]'),
    ("P11 controls drawn from all firms still untreated at the cohort month (later adopters in the pool)", "run_all.py",
     '    never = st.loc[st["status"] == "never", "firm_id"].tolist()\n',
     '    never = None\n'),
    ("P12 the cluster variable taken from the Level-1 sector", "stack.py",
     '    panel["level2_category"] = panel["firm_id"].map(firms.set_index("firm_id")["level2_category"]).to_numpy()',
     '    panel["level2_category"] = panel["firm_id"].map(firms.set_index("firm_id")["level1_category"]).to_numpy()'),
    ("P13 matching weight applied twice in the stacked panel (second check)", "stack.py",
     '"weight": np.repeat(u["weight"].to_numpy(), T),', '"weight": np.repeat(u["weight"].to_numpy() ** 2, T),'),
    ("P14 a never-adopter matched in an earlier cohort leaves the control pool of later cohorts (second check)", "run_all.py",
     '    units, pairs, covs = [], [], {}\n', '    units, pairs, covs = [], [], {}\n    USED = set()\n'),
    ("P15 outcome log(sales) in place of log(1 + sales) (second check)", "stack.py",
     'panel["y_" + y] = np.log1p(panel[y])', 'panel["y_" + y] = np.log(panel[y].clip(lower=1e-9))'),
]
P14_LOOP = ('        u, p, c = match_cohort(G, tr, never, firms, P, cfg)\n',
            '        u, p, c = match_cohort(G, tr, [f for f in never if f not in USED], firms, P, cfg)\n'
            '        USED.update(p["control"])\n')
P11_LOOP = ('        u, p, c = match_cohort(G, tr, never, firms, P, cfg)',
            '        pool = st.loc[(st["status"] != "treated") | (st["G"] > G), "firm_id"]\n'
            '        pool = [f for f in pool if f not in set(tr)]\n'
            '        u, p, c = match_cohort(G, tr, pool, firms, P, cfg)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write")
    a = ap.parse_args()
    out = []
    for name, fname, old, new in PLANTS:
        tmp = tempfile.mkdtemp(prefix="plant2612-")
        dst = os.path.join(tmp, "code")
        shutil.copytree(CODE, dst, ignore=shutil.ignore_patterns("__pycache__"))
        path = os.path.join(dst, fname)
        s = open(path).read()
        if s.count(old) != 1:
            out.append("NOT APPLIED\t%s\t(text found %d times)" % (name, s.count(old)))
            continue
        s = s.replace(old, new)
        if name.startswith("P4"):
            s += GREEDY
        if name.startswith("P11"):
            assert s.count(P11_LOOP[0]) == 1
            s = s.replace(P11_LOOP[0], P11_LOOP[1])
        if name.startswith("P14"):
            assert s.count(P14_LOOP[0]) == 1
            s = s.replace(P14_LOOP[0], P14_LOOP[1])
        open(path, "w").write(s)
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "run_tests.py"), "--code", dst],
                           capture_output=True, text=True)
        failed = [ln.split("\t")[1] for ln in r.stdout.splitlines() if ln.startswith("failed")]
        crashed = r.returncode != 0 and not failed
        verdict = "CAUGHT" if failed or crashed else "MISSED"
        why = "; ".join(failed) if failed else ("the run stopped: " + (r.stderr.strip().splitlines() or ["?"])[-1] if crashed else "")
        out.append("%s\t%s\t%s" % (verdict, name, why))
        print(out[-1], flush=True)
        shutil.rmtree(tmp)
    n = sum(o.startswith("CAUGHT") for o in out)
    out.append("%d of %d planted errors caught by the tests." % (n, len(PLANTS)))
    print(out[-1])
    if a.write:
        open(a.write, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
