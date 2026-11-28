"""How imaging is combined with the baseline, and harmonisation.

Jobs
  joint     one-stage model: age, sex, FD unpenalised + imaging L2-penalised (custom
            penalised logistic regression with a per-feature penalty), C tuned by inner LOSO
  interact  as joint, plus imaging x sex interaction terms (penalised); not run for
            static + dynamic FC
  harmon    (a) within-site standardisation of every feature (each site's own data,
                no labels), (b) ComBat with empirical Bayes, covariates age and sex,
                site parameters of the held-out site estimated from its own unlabelled
                data (transductive); then the standard two-stage model

python -I integration_harmonisation.py --real output/GSR --out output/GSR/integration --jobs joint,interact
python -I integration_harmonisation.py --real output/GSR --out output/GSR/harmonisation --jobs harmon
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso import run_loso, run_loso_stacked, SEED  # noqa: E402
from bounds_cohorts_regions import load_blocks  # noqa: E402
from cvtools import auc, site_auc  # noqa: E402

CS = np.logspace(-6, 3, 19)
SETS = [("static ALFF", ["static"]), ("static + dynamic ALFF", ["static", "dynamic"]),
        ("static FC", ["fc"]), ("static + dynamic FC", ["fc", "dfc"])]


# ----------------------------------------------------------- penalised logistic
def _fit(X, y, pen, C, w0=None):
    n, p = X.shape
    cw = np.where(y == 1, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    lam = pen / C

    def f(w):
        z = X @ w[1:] + w[0]
        l = np.logaddexp(0, z) - y * z
        r = 1 / (1 + np.exp(-z)) - y
        g = np.concatenate([[np.sum(cw * r)], X.T @ (cw * r) + lam * w[1:]])
        return np.sum(cw * l) + 0.5 * np.sum(lam * w[1:] ** 2), g
    w0 = np.zeros(p + 1) if w0 is None else w0
    res = minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
    return res.x


def _std(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    return (Xtr - mu) / sd, (Xte - mu) / sd


def joint_fit_predict(X, pen, y, g, tr, te):
    """Inner LOSO over the training sites for C (warm-started path), then refit."""
    inner = list(LeaveOneGroupOut().split(X[tr], y[tr], g[tr]))
    Xt, yt, gt = X[tr], y[tr], g[tr]
    scores = np.zeros(len(CS))
    for a, b in inner:
        A, B = _std(Xt[a], Xt[b])
        w = None
        for k, C in enumerate(CS[::-1]):                 # weak -> strong penalty, warm-started
            w = _fit(A, yt[a], pen, C, w)
            scores[len(CS) - 1 - k] += auc(yt[b], B @ w[1:] + w[0]) / len(inner)
    c = CS[int(np.argmax(scores))]
    A, B = _std(Xt, X[te])
    w = _fit(A, yt, pen, c)
    return B @ w[1:] + w[0], c


def run_joint(Xc, Xi, y, g, interact_sex=None):
    parts = [Xc, Xi]
    if interact_sex is not None:
        s = interact_sex - interact_sex.mean()
        parts.append(Xi * s[:, None])
    X = np.hstack(parts).astype(np.float64)
    pen = np.concatenate([np.zeros(Xc.shape[1]), np.ones(X.shape[1] - Xc.shape[1])])
    out, ch = np.full(len(y), np.nan), {}
    for s_ in np.unique(g):
        te = g == s_
        out[te], ch[s_] = joint_fit_predict(X, pen, y, g, ~te, te)
    return out, ch


# ----------------------------------------------------------------- harmonisation
def within_site_z(X, g):
    Z = np.empty_like(X, dtype=np.float64)
    for s in np.unique(g):
        m = g == s
        mu, sd = X[m].mean(0), X[m].std(0)
        sd[sd == 0] = 1
        Z[m] = (X[m] - mu) / sd
    return Z


def _eb(gh, d2, n, it=100):
    """Parametric empirical Bayes (Johnson et al. 2007) for one site."""
    g_bar, t2 = gh.mean(), gh.var(ddof=1)
    m, s2 = d2.mean(), d2.var(ddof=1)
    a = (2 * s2 + m ** 2) / s2
    b = (m * s2 + m ** 3) / s2
    g_old, d_old = gh.copy(), d2.copy()
    for _ in range(it):
        g_new = (t2 * n * gh + d_old * g_bar) / (t2 * n + d_old)
        d_new = (b + 0.5 * ((n - 1) * d2 + n * (gh - g_new) ** 2)) / (n / 2 + a - 1)
        if np.max(np.abs(g_new - g_old)) < 1e-6 and np.max(np.abs(d_new - d_old)) < 1e-6:
            break
        g_old, d_old = g_new, d_new
    return g_new, d_new


def combat_fold(X, cov, g, tr, te):
    """ComBat fitted on training sites (covariates age, sex); the held-out site's
    location/scale come from its own unlabelled data, covariate effects from training."""
    sites_tr = np.unique(g[tr])
    D = np.column_stack([np.ones(len(g)), cov])
    S = np.column_stack([(g == s).astype(float) for s in sites_tr])
    Dt = np.column_stack([D[tr], S[tr][:, 1:]])
    beta = np.linalg.lstsq(Dt, X[tr], rcond=None)[0]
    # grand mean per feature: intercept + site effects weighted by site size (training)
    nk = np.array([(g[tr] == s).sum() for s in sites_tr])
    site_eff = np.vstack([np.zeros(X.shape[1]), beta[D.shape[1]:]])
    alpha = beta[0] + (nk[:, None] * site_eff).sum(0) / nk.sum()
    covb = beta[1:D.shape[1]]
    fitted = alpha + cov @ covb
    res_tr = X[tr] - (alpha + cov[tr] @ covb)
    sigma = np.sqrt(np.mean((X[tr] - Dt @ beta) ** 2, 0))
    sigma[sigma == 0] = 1
    Z = (X - fitted) / sigma
    out = np.empty_like(X, dtype=np.float64)
    for s in np.unique(g):
        m = g == s
        zs = Z[m]
        gh, d2 = zs.mean(0), zs.var(0, ddof=1)
        gs, ds = _eb(gh, d2, m.sum())
        out[m] = sigma * (zs - gs) / np.sqrt(ds) + fitted[m]
    del res_tr
    return out


def stacked_with_transform(Xc, Xi, y, g, transform):
    """Two-stage model where the imaging features are transformed fold by fold."""
    from loso import fit_predict_stacked
    p_img, p_stk = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for s in np.unique(g):
        te = g == s
        Xt = transform(Xi, ~te, te)
        a, b, _ = fit_predict_stacked(Xc, Xt, y, g, ~te, te)
        p_img[te], p_stk[te] = a[:], b[:]
    return p_img, p_stk


# ------------------------------------------------------------------------ helpers
def boot_delta(y, g, pa, pb, rng, B=2000):
    sites = np.unique(g)
    st = [[np.where((g == s) & (y == c))[0] for c in (0, 1)] for s in sites]
    d0 = (site_auc(y, pb, g, sites) - site_auc(y, pa, g, sites)).mean()
    bs = np.empty(B)
    for i in range(B):
        idx = np.concatenate([rng.choice(x, len(x)) for s in st for x in s])
        bs[i] = (site_auc(y[idx], pb[idx], g[idx], sites) - site_auc(y[idx], pa[idx], g[idx], sites)).mean()
    return d0, np.percentile(bs, 2.5), np.percentile(bs, 97.5), np.percentile(bs, 95), np.percentile(bs, 100 * (1 - 0.05 / 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", default="joint,interact,harmon")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = a.jobs.split(",")
    rng = np.random.default_rng(SEED)
    P = pd.read_csv(os.path.join(a.real, "features", "participants_qc.csv"))
    P["subject_id"] = P.subject_id.astype(str)
    F = load_blocks(a.real, P)
    y, g = P.dx.to_numpy(int), P.site.astype(str).to_numpy()
    Xc = P[["age", "sex", "mean_fd"]].to_numpy(float)
    sites = np.unique(g)
    O = pd.read_csv(os.path.join(a.real, "results", "oof_main.csv"))
    base = O["M0_confounds"].to_numpy()

    def X_of(blocks):
        return np.hstack([F[b] for b in blocks]).astype(np.float64)

    rows = []
    for job in [j for j in ("joint", "interact", "harmon") if j in jobs]:
        for name, blocks in SETS:
            if job == "interact" and name == "static + dynamic FC":
                continue  # 52,670 features doubled by interactions: not computed
            t0 = time.time()
            Xi = X_of(blocks)
            if job == "joint":
                variants = [("joint (confounds unpenalised)", lambda: run_joint(Xc, Xi, y, g)[0])]
            elif job == "interact":
                variants = [("joint + imaging x sex", lambda: run_joint(Xc, Xi, y, g, interact_sex=P.sex.to_numpy(float))[0])]
            else:
                variants = [("within-site standardisation", lambda: stacked_with_transform(Xc, Xi, y, g, lambda X, tr, te: within_site_z(X, g))[1]),
                            ("ComBat (held-out site from own unlabelled data)",
                             lambda: stacked_with_transform(Xc, Xi, y, g,
                                                            lambda X, tr, te: combat_fold(X, P[["age", "sex"]].to_numpy(float), g, tr, te))[1])]
            for vname, fn in variants:
                p = fn()
                d0, lo, hi, up, ub = boot_delta(y, g, base, p, rng)
                rows.append(dict(job=job, method=vname, features=name, mean_site_auc=site_auc(y, p, g, sites).mean(),
                                 delta=d0, lo=lo, hi=hi, up95=up, up95_bonf=ub,
                                 **{f"auc_{s}": v for s, v in zip(sites, site_auc(y, p, g, sites))}))
                pd.DataFrame(rows).to_csv(os.path.join(a.out, "models.csv"), index=False)
                print(f"{job} | {vname} | {name}: AUC {rows[-1]['mean_site_auc']:.3f} delta {d0:+.4f} "
                      f"[{lo:+.3f},{hi:+.3f}] up95 {up:+.4f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
