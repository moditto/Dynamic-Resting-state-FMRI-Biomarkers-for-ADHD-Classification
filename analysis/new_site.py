"""Gain at a new site or cohort with estimators suited to few units.

For each comparison, the per-unit gain and its within-unit bootstrap SE are pooled with:
  DL     DerSimonian-Laird tau^2, Higgins prediction interval (t, k-2 df)
  REML   restricted ML tau^2; modified HKSJ variance of the pooled mean; prediction interval
         mu +- t_{k-2} sqrt(tau^2 + var_HKSJ)  (Partlett & Riley 2017)
  Bayes  normal-normal hierarchical model, flat prior on mu, half-normal prior on tau
         (scale 0.025 and 0.05 AUC), posterior predictive for a new unit by grid integration;
         reports the 95% predictive interval, the 95% upper bound and P(gain > 0.02)
Units: 7 cohorts (leave-one-cohort-out predictions) and 5 sites (Peking cohorts merged,
leave-one-site-out predictions), full scan and first 180 s.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvtools import auc  # noqa: E402

COMPS = [("M0_confounds", "M1_conf+static", "Static ALFF vs baseline"),
         ("M1_conf+static", "M2_conf+static+dynamic", "Dynamic ALFF added to static ALFF"),
         ("M0_confounds", "M2_conf+static+dynamic", "Static + dynamic ALFF vs baseline"),
         ("M0_confounds", "M_fc_conf+FC", "Static FC vs baseline"),
         ("M_fc_conf+FC", "M_dfc_conf+FC+dFC", "Dynamic FC added to static FC"),
         ("M0_confounds", "M_dfc_conf+FC+dFC", "Static + dynamic FC vs baseline")]
from config import OUT as V2  # noqa: E402
rng = np.random.default_rng(20261117)


def unit_gains(O, y, g, a, b):
    est, se = [], []
    for k in np.unique(g):
        m = g == k
        yy, pa, pb = y[m], O[a].to_numpy()[m], O[b].to_numpy()[m]
        st = [np.where(yy == c)[0] for c in (0, 1)]
        est.append(auc(yy, pb) - auc(yy, pa))
        bb = np.empty(2000)
        for i in range(2000):
            j = np.concatenate([rng.choice(s, len(s)) for s in st])
            bb[i] = auc(yy[j], pb[j]) - auc(yy[j], pa[j])
        se.append(max(bb.std(ddof=1), 0.002))
    return np.array(est), np.array(se)


def dl(y, s):
    w = 1 / s ** 2
    mu = np.sum(w * y) / w.sum()
    Q = np.sum(w * (y - mu) ** 2)
    k = len(y)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (s ** 2 + t2)
    mu = np.sum(ws * y) / ws.sum()
    se = np.sqrt(1 / ws.sum())
    t = stats.t.ppf(0.975, k - 2)
    return t2, mu, (mu - t * np.sqrt(t2 + se ** 2), mu + t * np.sqrt(t2 + se ** 2))


def reml(y, s, it=200):
    t2 = max(0, np.var(y, ddof=1) - np.mean(s ** 2))
    for _ in range(it):
        w = 1 / (s ** 2 + t2)
        mu = np.sum(w * y) / w.sum()
        num = np.sum(w ** 2 * ((y - mu) ** 2 - s ** 2)) + np.sum(w ** 2) / w.sum()
        new = max(0, num / np.sum(w ** 2))
        if abs(new - t2) < 1e-10:
            break
        t2 = new
    w = 1 / (s ** 2 + t2)
    mu = np.sum(w * y) / w.sum()
    k = len(y)
    q = np.sum(w * (y - mu) ** 2) / (k - 1)
    var_hk = max(1.0, q) / w.sum()          # modified HKSJ (Roever et al. 2015): never narrower than the standard interval
    t = stats.t.ppf(0.975, k - 2)
    return t2, mu, (mu - t * np.sqrt(t2 + var_hk), mu + t * np.sqrt(t2 + var_hk)), \
        (mu - stats.t.ppf(0.975, k - 1) * np.sqrt(var_hk), mu + stats.t.ppf(0.975, k - 1) * np.sqrt(var_hk))


def bayes(y, s, scale):
    taus = np.linspace(0, 6 * scale, 1201)[1:]
    # marginal posterior of tau with mu integrated out (flat prior)
    lp = []
    for t in taus:
        v = s ** 2 + t ** 2
        w = 1 / v
        mu = np.sum(w * y) / w.sum()
        lp.append(-0.5 * np.sum(np.log(v)) - 0.5 * np.log(w.sum()) - 0.5 * np.sum(w * (y - mu) ** 2)
                  + stats.halfnorm.logpdf(t, scale=scale))
    lp = np.array(lp)
    pt = np.exp(lp - lp.max())
    pt /= pt.sum()
    # predictive: mixture over tau of N(mu_hat, 1/sum w + tau^2)
    grid = np.linspace(-0.3, 0.3, 6001)
    dens = np.zeros_like(grid)
    for t, p in zip(taus, pt):
        w = 1 / (s ** 2 + t ** 2)
        mu = np.sum(w * y) / w.sum()
        dens += p * stats.norm.pdf(grid, mu, np.sqrt(1 / w.sum() + t ** 2))
    cdf = np.cumsum(dens)
    cdf /= cdf[-1]
    q = lambda p: grid[np.searchsorted(cdf, p)]
    return (q(0.025), q(0.975)), q(0.95), 1 - cdf[np.searchsorted(grid, 0.02)], float(np.sum(pt * taus))


rows = []
for data, f, unit in [("full scan", "GSR/bounds/oof_cohort7.csv", "7 cohorts"),
                      ("first 180 s", "GSR/bounds/oof_cohort7_180.csv", "7 cohorts"),
                      ("full scan", "GSR/results/oof_main.csv", "5 sites (Peking merged)"),
                      ("first 180 s", "GSR_180s/results/oof_main.csv", "5 sites (Peking merged)")]:
    O = pd.read_csv(os.path.join(V2, f))
    y = O.dx.to_numpy(int)
    g = (O.group if "group" in O else O.site).astype(str).to_numpy()
    for a, b, lab in COMPS:
        e, s = unit_gains(O, y, g, a, b)
        t2d, mud, pid = dl(e, s)
        t2r, mur, pir, cir = reml(e, s)
        r = dict(data=data, units=unit, comparison=lab, k=len(e), dl_tau2=t2d, dl_mu=mud, dl_pi_lo=pid[0], dl_pi_hi=pid[1],
                 reml_tau2=t2r, reml_mu=mur, hksj_ci_lo=cir[0], hksj_ci_hi=cir[1], hksj_pi_lo=pir[0], hksj_pi_hi=pir[1])
        for sc in (0.025, 0.05):
            pi, up, pgt, tau_mean = bayes(e, s, sc)
            r.update({f"bayes{sc}_pi_lo": pi[0], f"bayes{sc}_pi_hi": pi[1], f"bayes{sc}_up95": up,
                      f"bayes{sc}_p_gt_0p02": pgt, f"bayes{sc}_tau_mean": tau_mean})
        rows.append(r)
        print(f"{data:11s} {unit:22s} {lab:36s} DL {pid[1]:+.3f} HKSJ {pir[1]:+.3f} "
              f"B.025 {r['bayes0.025_up95']:+.3f}/{r['bayes0.025_p_gt_0p02']:.2f} "
              f"B.05 {r['bayes0.05_up95']:+.3f}/{r['bayes0.05_p_gt_0p02']:.2f}", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(V2, "GSR", "bounds", "newsite_robust.csv"), index=False)
