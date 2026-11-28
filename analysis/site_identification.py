"""Site identification after harmonisation, inductive evaluation.

Five-fold CV stratified by site. Harmonisation parameters (within-site mean/SD, or
ComBat with empirical Bayes, age and sex protected) are estimated from the TRAINING
fold only and applied to the test fold, so a test participant never contributes to
its own site's location/scale estimate (no centring artefact). A label-permutation
null (site labels shuffled, 20 permutations) gives the chance distribution.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from integration_harmonisation import _eb, load_blocks, SETS
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

from config import GSR as real  # noqa: E402
P = pd.read_csv(os.path.join(real, "features", "participants_qc.csv")); P["subject_id"] = P.subject_id.astype(str)
F = load_blocks(real, P); g = P.site.astype(str).to_numpy(); cov = P[["age", "sex"]].to_numpy(float)


def ws_fit(X, g):
    return {s: (X[g == s].mean(0), np.where(X[g == s].std(0) == 0, 1, X[g == s].std(0))) for s in np.unique(g)}


def ws_apply(X, g, prm):
    Z = np.empty_like(X)
    for s in np.unique(g):
        mu, sd = prm[s]; Z[g == s] = (X[g == s] - mu) / sd
    return Z


def cb_fit(X, cov, g):
    sites = np.unique(g); n = len(g)
    D = np.column_stack([np.ones(n), cov]); S = np.column_stack([(g == s).astype(float) for s in sites])
    beta = np.linalg.lstsq(np.column_stack([D, S[:, 1:]]), X, rcond=None)[0]
    nk = np.array([(g == s).sum() for s in sites])
    se = np.vstack([np.zeros(X.shape[1]), beta[D.shape[1]:]])
    alpha = beta[0] + (nk[:, None] * se).sum(0) / nk.sum(); covb = beta[1:D.shape[1]]
    fitted = alpha + cov @ covb
    sigma = np.sqrt(np.mean((X - np.column_stack([D, S[:, 1:]]) @ beta) ** 2, 0)); sigma[sigma == 0] = 1
    Z = (X - fitted) / sigma; prm = {}
    for s in sites:
        zs = Z[g == s]; prm[s] = _eb(zs.mean(0), zs.var(0, ddof=1), len(zs))
    return dict(alpha=alpha, covb=covb, sigma=sigma, site=prm)


def cb_apply(X, cov, g, m):
    fitted = m["alpha"] + cov @ m["covb"]; Z = (X - fitted) / m["sigma"]; out = np.empty_like(X)
    for s in np.unique(g):
        gs, ds = m["site"][s]; k = g == s; out[k] = m["sigma"] * (Z[k] - gs) / np.sqrt(ds) + fitted[k]
    return out


def cv_site_auc(X, labels, harm, seed=20261117):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    pr = np.zeros((len(labels), len(np.unique(labels))))
    for tr, te in cv.split(X, labels):
        if harm == "none":
            Xtr, Xte = X[tr], X[te]
        elif harm == "within-site":
            m = ws_fit(X[tr], g[tr]); Xtr, Xte = ws_apply(X[tr], g[tr], m), ws_apply(X[te], g[te], m)
        else:
            m = cb_fit(X[tr], cov[tr], g[tr]); Xtr, Xte = cb_apply(X[tr], cov[tr], g[tr], m), cb_apply(X[te], cov[te], g[te], m)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(Xtr, labels[tr])
        pr[te] = clf.predict_proba(Xte)
    return roc_auc_score(labels, pr, multi_class="ovr", average="macro")


rows = []; rng = np.random.default_rng(1)
for name, blocks in [SETS[0], SETS[2]]:
    X = np.hstack([F[b] for b in blocks]).astype(np.float64)
    for harm in ["none", "within-site", "ComBat"]:
        a = cv_site_auc(X, g, harm)
        null = [cv_site_auc(X, rng.permutation(g), "none", seed=k) for k in range(10)] if harm == "ComBat" else []
        rows.append(dict(features=name, harmonisation=harm, site_id_auc=a,
                         null_mean=np.mean(null) if null else np.nan, null_max=np.max(null) if null else np.nan))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(real, "harmonisation", "site_id_inductive.csv"), index=False)
