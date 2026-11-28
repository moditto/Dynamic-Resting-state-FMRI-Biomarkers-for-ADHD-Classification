"""Three additions to the main analysis.

1. Baseline + dynamic ALFF alone (two-stage), for the main table (per variant).
2. Random-effects (DerSimonian-Laird) pooling of per-COHORT gains from the leave-one-
   cohort-out predictions, with within-cohort bootstrap SEs, and a Higgins prediction
   interval for a new cohort.
3. Scan duration vs dynamic summaries (Spearman), overall and within site.

python -I extras.py --out-root output
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso import run_loso_stacked, auc_ci, SEED  # noqa: E402
from cvtools import auc, site_auc, boot  # noqa: E402
from posthoc import dl_meta  # noqa: E402

COMPS = [("M0_confounds", "M1_conf+static", "Static ALFF vs baseline"),
         ("M1_conf+static", "M2_conf+static+dynamic", "Dynamic ALFF added to static ALFF"),
         ("M0_confounds", "M2_conf+static+dynamic", "Static + dynamic ALFF vs baseline"),
         ("M0_confounds", "M_fc_conf+FC", "Static FC vs baseline"),
         ("M_fc_conf+FC", "M_dfc_conf+FC+dFC", "Dynamic FC added to static FC"),
         ("M0_confounds", "M_dfc_conf+FC+dFC", "Static + dynamic FC vs baseline")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    # 1. baseline + dynamic ALFF
    for v in ("GSR", "noGSR", "GSR_180s"):
        fd = os.path.join(a.out_root, v, "features")
        P = pd.read_csv(os.path.join(fd, "participants_qc.csv"))
        D = pd.read_csv(os.path.join(fd, "dynamic.csv"))
        D[D.columns[0]] = D[D.columns[0]].astype(str)
        X = D.set_index(D.columns[0]).loc[P.subject_id.astype(str)].to_numpy(float)
        y, g = P.dx.to_numpy(int), P.site.astype(str).to_numpy()
        C = P[["age", "sex", "mean_fd"]].to_numpy(float)
        _, p, _ = run_loso_stacked(C, X, y, g)
        O = pd.read_csv(os.path.join(a.out_root, v, "results", "oof_main.csv"))
        sites = np.unique(g)
        base = O["M0_confounds"].to_numpy()
        sa = site_auc(y, p, g, sites)
        bs = boot(y, g, sites, lambda i: (site_auc(y[i], p[i], g[i], sites) - site_auc(y[i], base[i], g[i], sites)).mean(), rng)
        pred = (p >= 0.5).astype(int)
        bal = np.mean([(pred[(g == s) & (y == 1)].mean() + 1 - pred[(g == s) & (y == 0)].mean()) / 2 for s in sites])
        r = dict(auc=sa.mean(), ci=auc_ci(y, p, g, 2000), pooled=float(auc(y, p)), bal=bal,
                 delta=float((sa - site_auc(y, base, g, sites)).mean()),
                 d_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], d_up95=float(np.percentile(bs, 95)))
        json.dump(r, open(os.path.join(a.out_root, v, "results", "conf_dynamic.json"), "w"), indent=1)
        print(v, "baseline + dynamic ALFF", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)

    # 2. random effects across 7 cohorts (leave-one-cohort-out predictions)
    for tag, f in [("full", "oof_cohort7.csv"), ("180s", "oof_cohort7_180.csv")]:
        path = os.path.join(a.out_root, "GSR", "bounds", f)
        if not os.path.exists(path):
            continue
        O = pd.read_csv(path)
        y, g = O.dx.to_numpy(int), O.group.to_numpy(str)
        rows = []
        for a_, b_, lab in COMPS:
            est, se = [], []
            for k in np.unique(g):
                m = g == k
                yy, pa, pb = y[m], O[a_].to_numpy()[m], O[b_].to_numpy()[m]
                st = [np.where(yy == c)[0] for c in (0, 1)]
                est.append(auc(yy, pb) - auc(yy, pa))
                bb = []
                for _ in range(2000):
                    i = np.concatenate([rng.choice(s, len(s)) for s in st])
                    bb.append(auc(yy[i], pb[i]) - auc(yy[i], pa[i]))
                se.append(max(np.std(bb, ddof=1), 0.002))
            r = dl_meta(np.array(est), np.array(se))
            rows.append(dict(data=tag, comparison=lab, pooled=r["pooled"], ci_lo=r["ci"][0], ci_hi=r["ci"][1],
                             tau2=r["tau2"], I2=r["I2"], pi_lo=r["pred_int"][0], pi_hi=r["pred_int"][1], k=r["k"]))
        pd.DataFrame(rows).to_csv(os.path.join(a.out_root, "GSR", "bounds", f"cohort7_random_effects_{tag}.csv"), index=False)
        print(pd.DataFrame(rows).round(4).to_string(), flush=True)

    # 3. duration vs dynamic summaries
    out = []
    for v in ("GSR", "GSR_180s"):
        fd = os.path.join(a.out_root, v, "features")
        P = pd.read_csv(os.path.join(fd, "participants_qc.csv"))
        Q = pd.read_csv(os.path.join(fd, "feature_qc.csv"))
        D = pd.read_csv(os.path.join(fd, "dynamic.csv")).iloc[:, 1:].to_numpy(float)
        z = np.load(os.path.join(fd, "dfc.npz"), allow_pickle=True)["X"]
        dur = Q.scan_s.to_numpy()
        for name, val in [("dALFF SD", D[:, 230:460].mean(1)), ("dFC SD", z.mean(1))]:
            rho, p = stats.spearmanr(dur, val) if np.ptp(dur) > 0 else (np.nan, np.nan)
            within = {s: stats.spearmanr(dur[P.site == s], val[P.site == s])[0] for s in P.site.unique()
                      if np.ptp(dur[P.site == s]) > 0}
            out.append(dict(data=v, measure=name, rho=rho, p=p, **{f"rho_{k}": w for k, w in within.items()},
                            dur_min=dur.min(), dur_max=dur.max()))
    pd.DataFrame(out).to_csv(os.path.join(a.out_root, "GSR", "duration_dynamic.csv"), index=False)
    print(pd.DataFrame(out).round(3).to_string())


if __name__ == "__main__":
    main()
