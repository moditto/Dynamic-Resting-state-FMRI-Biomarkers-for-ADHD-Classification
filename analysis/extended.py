"""Additional classifiers, feature representations, nested tuning, window settings and
the analysis in girls.

Series come from roi_signals.mat (--variant GSR/noGSR). FC-type features (network FC,
tangent space, states, dynamic FC) use the band-passed series and ALFF-type features
the unfiltered series; networks are the 7 cortical networks with the matching
cerebellar regions added, plus a subcortical network (8 networks, 36 values); the
female analysis keeps every site with both groups among girls.

Every job uses the same participants (participants_qc.csv), the same leave-one-site-out
folds, the same baseline (age, sex, mean FD) and the same two-stage combination as the
main analysis, so each new model is compared with the baseline on identical participants.

OMP_NUM_THREADS=1 python -I extended.py --export export --variant GSR --features output/GSR/features \
    --res output/GSR/results --atlas atlas/WholeBrain230_labels.csv --out output/GSR/extended \
    --jobs female,windows,repr,classifiers,nested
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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--variant", default="GSR")
    ap.add_argument("--features", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", default="nested,classifiers,repr,windows,female")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = a.jobs.split(",")
    rng = np.random.default_rng(SEED)

    P = pd.read_csv(os.path.join(a.features, "participants_qc.csv"))
    P["subject_id"] = P.subject_id.astype(str)
    m = loadmat(os.path.join(a.export, "roi_signals.mat"))
    ids = [str(np.asarray(x).ravel()[0]) for x in m["subject_id"].ravel()]
    cells = dict(zip(ids, m["roi_" + a.variant].ravel()))
    TR = P.tr.to_numpy(float)
    TSU = [np.asarray(cells[s], float) for s in P.subject_id]          # unfiltered (ALFF)
    from build_features import bandpass
    TS = [bandpass(t, tr_) for t, tr_ in zip(TSU, TR)]                 # band-passed (FC)
    y = P.dx.to_numpy(int)
    g = P.site.astype(str).to_numpy()
    sites = np.unique(g)
    Xc = P[["age", "sex", "mean_fd"]].to_numpy(float)
    O = pd.read_csv(os.path.join(a.res, "oof_main.csv"))
    assert list(O.subject_id.astype(str)) == list(P.subject_id)
    base = O["M0_confounds"].to_numpy()

    def block(name):
        if name in ("static", "dynamic"):
            d = pd.read_csv(os.path.join(a.features, f"{name}.csv"))
            d[d.columns[0]] = d[d.columns[0]].astype(str)
            return d.set_index(d.columns[0]).loc[P.subject_id].to_numpy(float)
        z = np.load(os.path.join(a.features, f"{name}.npz"), allow_pickle=True)
        idx = pd.Index(z["ids"].astype(str))
        return z["X"][idx.get_indexer(P.subject_id)].astype(np.float32)

    def run(label, specs, yy=y, gg=g, Xcc=Xc, bb=base, keep=None):
        t0 = time.time()
        preds, extra = {}, []
        for name, feat, model, nested in specs:
            s_img, p_stk, params = stacked(Xcc, feat, yy, gg, model, nested)
            preds[f"alone: {name}"] = s_img
            preds[f"+ {name}"] = p_stk
            extra.append(dict(job=label, model=name, params=str(params)))
            print(f"  [{label}] {name}: alone {site_auc(yy, s_img, gg, np.unique(gg)).mean():.3f}  "
                  f"+base {site_auc(yy, p_stk, gg, np.unique(gg)).mean():.3f}  ({time.time() - t0:.0f}s)", flush=True)
        ss = np.unique(gg) if keep is None else keep
        rows = summarise(yy, gg, ss, {"baseline": bb, **preds}, bb, rng, label)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{label}_summary.csv"), index=False)
        pd.DataFrame(extra).to_csv(os.path.join(a.out, f"{label}_params.csv"), index=False)
        pd.DataFrame(preds).assign(subject_id=P.subject_id if len(yy) == len(P) else None).to_csv(
            os.path.join(a.out, f"{label}_oof.csv"), index=False)

    if "nested" in jobs:
        S, D, F, DF = block("static"), block("dynamic"), block("fc"), block("dfc")
        run("nested", [("static ALFF", S, lr, True), ("dynamic ALFF", D, lr, True),
                       ("static + dynamic ALFF", np.hstack([S, D]), lr, True),
                       ("static FC", F, lr, True), ("static + dynamic FC", np.hstack([F, DF]), lr, True)])
        del F, DF

    lab = pd.read_csv(a.atlas)
    cmap = {f"Cerebellum_Net{i}": n for i, n in enumerate(["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"], 1)}
    net = lab.network.replace(cmap).to_numpy()
    if "repr" in jobs or "classifiers" in jobs:
        NF = np.array([network_fc(t, net) for t in TS])
    if "classifiers" in jobs:
        S, D = block("static"), block("dynamic")
        F = block("fc")
        SD_ = np.hstack([S, D])
        run("classifiers", [("static + dynamic ALFF, linear SVM", SD_, svm, False),
                            ("static + dynamic ALFF, gradient boosting", SD_, hgb, False),
                            ("network FC, gradient boosting", NF, hgb, False),
                            ("static FC, linear SVM", F, svm, False),
                            ("static FC, PCA + logistic", F, pcalr, False)])
        del F
    if "repr" in jobs:
        covs = np.array([LedoitWolf().fit(t).covariance_ for t in TS])
        # network-level dynamic FC and connectivity states, from 100-s windows
        WNF = [np.array([network_fc(w, net) for w in windows(t, tr_, 100.0)]) for t, tr_ in zip(TS, TR)]
        NDFC = np.array([w.std(0, ddof=1) for w in WNF])

        def states(tr_idx, k=4):
            km = KMeans(k, n_init=10, random_state=SEED).fit(np.vstack([WNF[i] for i in tr_idx]))
            out = []
            for w, trv in zip(WNF, TR):
                lab = km.predict(w)
                occ = np.bincount(lab, minlength=k) / len(lab)
                runs = np.split(lab, np.where(np.diff(lab) != 0)[0] + 1)
                dwell = [np.mean([len(r) for r in runs if r[0] == c]) * trv if np.any(lab == c) else 0.0
                         for c in range(k)]
                out.append(np.r_[occ, dwell, (len(runs) - 1) / len(lab)])
            return np.array(out)
        run("repr", [("tangent-space FC", lambda tr_idx: tangent_feats(covs, tr_idx), lr, False),
                     ("network FC", NF, lr, False),
                     ("network dynamic FC (SD)", NDFC, lr, False),
                     ("connectivity states (k=4)", states, lr, False)])
        # dependence of dynamic summaries on scan length
        D = block("dynamic")
        r8 = pd.DataFrame(dict(subject_id=P.subject_id, site=g, scan_s=[t.shape[0] * tr_ for t, tr_ in zip(TS, TR)],
                               n_windows=[len(w) for w in WNF], mean_dalff_sd=D[:, 230:460].mean(1),
                               mean_dfc_sd=block("dfc").mean(1), mean_net_dfc_sd=NDFC.mean(1)))
        r8.to_csv(os.path.join(a.out, "duration_vs_dynamic.csv"), index=False)

    if "windows" in jobs:
        specs = []
        cfg = [("60-s windows, 1-TR step", 60.0, None, None), ("150-s windows, 1-TR step", 150.0, None, None),
               ("100-s windows, 50-s step", 100.0, 50.0, None), ("100-s windows, first 180 s only", 100.0, None, 180.0)]
        S = block("static")
        for lab, ws, st, crop in cfg:
            dal, dfc = [], []
            for t, u, tr_ in zip(TS, TSU, TR):
                tt = t[:int(round(crop / tr_))] if crop else t
                tu = u[:int(round(crop / tr_))] if crop else u
                d_, _ = dynamic_alff(tu, tr_, window_s=ws, step_s=st, with_falff=True)
                f_, _ = dfc_sd(tt, tr_, ws, st)
                dal.append(d_)
                dfc.append(f_)
            dal, dfc = np.array(dal), np.array(dfc)
            if crop:  # static ALFF from the same cropped data, so all inputs are duration-matched
                Sc = np.array([np.concatenate(alff_falff(u[:int(round(crop / tr_))], tr_)) for u, tr_ in zip(TSU, TR)])
                specs.append((f"static + dynamic ALFF [{lab}]", np.hstack([Sc, dal]), lr, False))
            else:
                specs.append((f"static + dynamic ALFF [{lab}]", np.hstack([S, dal]), lr, False))
            specs.append((f"dynamic FC [{lab}]", dfc, lr, False))
        run("windows", specs)

    if "female" in jobs:
        # NeuroImage has no female participants with ADHD, so it is left out entirely
        # (a single-class site cannot be scored in the inner model-selection loop).
        f = (P.sex == 0).to_numpy()
        both = P[f].groupby("site").dx.nunique()
        f = f & P.site.isin(both[both == 2].index).to_numpy()
        yf, gf = y[f], g[f]
        Xf = P.loc[f, ["age", "mean_fd"]].to_numpy(float)
        bf = baseline(Xf, yf, gf)
        keep = np.array([s for s in np.unique(gf) if min((yf[gf == s] == 1).sum(), (yf[gf == s] == 0).sum()) >= 5])
        S, D = block("static")[f], block("dynamic")[f]
        F = block("fc")[f]
        run("female", [("static ALFF", S, lr, False), ("static + dynamic ALFF", np.hstack([S, D]), lr, False),
                       ("static FC", F, lr, False)], yy=yf, gg=gf, Xcc=Xf, bb=bf, keep=keep)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
