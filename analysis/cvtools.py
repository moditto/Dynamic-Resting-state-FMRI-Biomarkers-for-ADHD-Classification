"""Shared helpers: AUC, mean site AUC, bootstrap, classifiers, two-stage (stacked) models.

Every analysis uses the same participants, the same leave-one-site-out folds, the
same baseline (age, sex, mean FD) and the same two-stage combination, so each model
is compared with the baseline on identical participants.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import dynamic_alff, alff_falff  # noqa: E402

SEED = 20261117
CS = np.logspace(-6, 3, 19)
N_BOOT = 2000


# ------------------------------------------------------------------ fast metrics
def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def site_auc(y, s, g, sites):
    return np.array([auc(y[g == k], s[g == k]) for k in sites])


def boot(y, g, sites, fn, rng, n=N_BOOT):
    st = [np.where((g == k) & (y == c))[0] for k in sites for c in (0, 1)]
    return np.array([fn(np.concatenate([rng.choice(s, len(s)) for s in st])) for _ in range(n)])


def summarise(y, g, sites, preds, base, rng, label):
    rows = []
    for name, s in preds.items():
        sa = site_auc(y, s, g, sites)
        bs = boot(y, g, sites, lambda i: site_auc(y[i], s[i], g[i], sites).mean(), rng)
        r = dict(job=label, model=name, mean_site_auc=sa.mean(),
                 lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                 **{f"auc_{k}": v for k, v in zip(sites, sa)})
        if name != "baseline" and not name.startswith("alone"):
            db = boot(y, g, sites, lambda i: (site_auc(y[i], s[i], g[i], sites) -
                                              site_auc(y[i], base[i], g[i], sites)).mean(), rng)
            r.update(delta=(sa - site_auc(y, base, g, sites)).mean(), d_lo=np.percentile(db, 2.5),
                     d_hi=np.percentile(db, 97.5), d_up95=np.percentile(db, 95))
        rows.append(r)
    return rows


# ------------------------------------------------------------------ models
def lr():
    return (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
            {"logisticregression__C": CS})


def svm():
    return (make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", max_iter=20000)),
            {"linearsvc__C": np.logspace(-7, 0, 8)})


def hgb():
    return (HistGradientBoostingClassifier(class_weight="balanced", max_iter=100, random_state=SEED),
            {"learning_rate": [0.05, 0.1], "max_depth": [3], "min_samples_leaf": [20]})


def pcalr():
    return (make_pipeline(StandardScaler(), PCA(random_state=SEED, svd_solver="randomized"),
                          LogisticRegression(class_weight="balanced", max_iter=5000)),
            {"pca__n_components": [10, 50, 100], "logisticregression__C": [1e-3, 1e-1, 10]})


def score(est, X):
    if hasattr(est, "decision_function"):
        return est.decision_function(X)
    p = np.clip(est.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def tune(model, X, y, g, idx):
    est, grid = model()
    cv = list(LeaveOneGroupOut().split(X[idx], y[idx], g[idx]))
    gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    gs.fit(X[idx], y[idx])
    return gs.best_estimator_, gs.best_params_


def stacked(Xc, feat, y, g, model, nested=False):
    """feat: array, or callable(train_idx) -> array for all participants (fold-specific features).
    Returns imaging-only scores and baseline+imaging probabilities for every held-out site."""
    s_img = np.full(len(y), np.nan)
    p_stk = np.full(len(y), np.nan)
    params = {}
    for site in np.unique(g):
        te = np.where(g == site)[0]
        tr = np.where(g != site)[0]
        X = feat(tr) if callable(feat) else feat
        best, bp = tune(model, X, y, g, tr)
        params[site] = bp
        s_img[te] = score(best, X[te])
        s_tr = np.full(len(y), np.nan)
        for j in np.unique(g[tr]):
            jj = tr[g[tr] == j]
            rest = tr[g[tr] != j]
            if nested:  # tune again on the remaining training sites only
                b2, _ = tune(model, X, y, g, rest)
            else:
                b2 = clone(best).fit(X[rest], y[rest])
            s_tr[jj] = score(b2, X[jj])
        meta = make_pipeline(StandardScaler(), LogisticRegression(C=1e4, class_weight="balanced", max_iter=5000))
        meta.fit(np.column_stack([Xc[tr], s_tr[tr]]), y[tr])
        p_stk[te] = meta.predict_proba(np.column_stack([Xc[te], s_img[te]]))[:, 1]
    return s_img, p_stk, params


def baseline(Xc, y, g):
    p = np.full(len(y), np.nan)
    for site in np.unique(g):
        te, tr = np.where(g == site)[0], np.where(g != site)[0]
        b, _ = tune(lr, Xc, y, g, tr)
        p[te] = b.predict_proba(Xc[te])[:, 1]
    return p


# ------------------------------------------------------------------ feature builders
def network_fc(ts, net):
    """Mean Fisher-z FC within each network and between each pair (7 + 21 = 28)."""
    z = np.arctanh(np.clip(np.corrcoef(ts, rowvar=False), -0.999999, 0.999999))
    nets = sorted(set(net))
    out = []
    for i, a in enumerate(nets):
        for b in nets[i:]:
            ia, ib = np.where(net == a)[0], np.where(net == b)[0]
            blk = z[np.ix_(ia, ib)]
            out.append(blk[np.triu_indices(len(ia), 1)].mean() if a == b else blk.mean())
    return np.array(out)


def windows(ts, tr, window_s, step_s=None):
    win = int(round(window_s / tr))
    step = max(1, int(round((step_s if step_s else tr) / tr)))
    return [ts[s:s + win] for s in range(0, ts.shape[0] - win + 1, step)]


def dfc_sd(ts, tr, window_s, step_s=None):
    iu = np.triu_indices(ts.shape[1], 1)
    zs = np.array([np.arctanh(np.clip(np.corrcoef(w, rowvar=False)[iu], -0.999999, 0.999999))
                   for w in windows(ts, tr, window_s, step_s)], dtype=np.float32)
    return zs.std(0, ddof=1), len(zs)


def tangent_feats(covs, tr_idx):
    """Tangent-space FC (log-Euclidean reference from TRAINING participants only)."""
    def logm(c):
        w, v = np.linalg.eigh(c)
        return (v * np.log(np.maximum(w, 1e-10))) @ v.T

    def powm(c, p):
        w, v = np.linalg.eigh(c)
        return (v * np.maximum(w, 1e-10) ** p) @ v.T
    L = np.mean([logm(covs[i]) for i in tr_idx], axis=0)
    w, v = np.linalg.eigh(L)
    ref = (v * np.exp(w)) @ v.T
    wh = powm(ref, -0.5)
    iu = np.triu_indices(covs.shape[1])
    return np.array([logm(wh @ c @ wh)[iu] for c in covs], dtype=np.float32)


# ------------------------------------------------------------------ main
