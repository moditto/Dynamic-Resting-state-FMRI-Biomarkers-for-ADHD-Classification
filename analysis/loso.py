"""Leave-one-site-out (LOSO) evaluation: does rs-fMRI add to age, sex and motion?

One classifier (L2 logistic regression, balanced class weights) is fitted to
nested feature sets on exactly the same participants:

    M0  confounds only          (age, sex[, mean FD])
    M1  confounds + static      (+ mALFF, fALFF)
    M2  confounds + static + dynamic summary (+ dALFF/dfALFF mean and SD)
    I_static, I_dynamic         imaging only, for reference
    M_fc                        confounds + static functional connectivity (optional)
    M_dfc                       confounds + static FC + dynamic FC variability (optional)

A sex-prediction check (imaging features only, same LOSO protocol, target =
sex instead of diagnosis) quantifies how much sex information the features
carry, to address the sex imbalance between groups.

Each site is held out in turn. The regularisation strength C is chosen by an
inner leave-one-site-out loop over the TRAINING sites only, and feature scaling
is fitted inside every training fold, so the held-out site never influences
model fitting. Paired differences in AUC between models are bootstrapped by
resampling participants within each site and diagnosis.

Usage
-----
python loso.py --participants participants.csv \
    --static static.csv --dynamic dynamic.csv [--fc fc.npz] [--dfc dfc.npz] --out results/

participants.csv columns: subject_id, site, dx (1=ADHD, 0=TD), age, sex
(1=male, 0=female), mean_fd.  Feature files: CSV whose first column is
subject_id, or NPZ with arrays `ids` and `X`.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = np.logspace(-6, 3, 19)
SEED = 20261117


# --------------------------------------------------------------------- loading
def load_block(path):
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=True)
        return pd.DataFrame(z["X"], index=pd.Index(z["ids"].astype(str), name="subject_id"))
    df = pd.read_csv(path)
    df[df.columns[0]] = df[df.columns[0]].astype(str)
    return df.set_index(df.columns[0])


def assemble(participants, blocks):
    """Inner-join all blocks on subject_id; report anyone dropped."""
    p = participants.copy()
    p["subject_id"] = p["subject_id"].astype(str)
    p = p.set_index("subject_id")
    keep = p.index
    for name, b in blocks.items():
        missing = keep.difference(b.index)
        if len(missing):
            print(f"[warn] {len(missing)} participants lack '{name}' features; dropped.")
        keep = keep.intersection(b.index)
    p = p.loc[keep]
    return p, {k: v.loc[keep].to_numpy(float) for k, v in blocks.items()}


# --------------------------------------------------------------------- model
def fit_predict(X, y, groups, train, test):
    """Fit on train sites (inner LOSO for C), return held-out probabilities."""
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=5000))
    inner = LeaveOneGroupOut().split(X[train], y[train], groups[train])
    gs = GridSearchCV(pipe, {"logisticregression__C": CS}, scoring="roc_auc",
                      cv=list(inner), n_jobs=-1)
    gs.fit(X[train], y[train])
    return gs.predict_proba(X[test])[:, 1], gs.best_params_["logisticregression__C"]


def fit_predict_stacked(Xc, Xi, y, groups, train, test):
    """Two-stage model for confounds + imaging, fitted on training sites only.

    Stage 1: imaging-only L2 logistic regression, C tuned by inner LOSO; its
    out-of-fold decision scores on the training sites come from a second inner
    LOSO pass at that C, and its score on the held-out site from a fit on all
    training sites. Stage 2: logistic regression (effectively unpenalised) on
    [confounds, imaging score]. This keeps the confounds from being shrunk by the
    penalty that the many imaging columns need.
    Returns (imaging-only probability, stacked probability, chosen C).
    """
    from sklearn.model_selection import cross_val_predict
    p_img, c = fit_predict(Xi, y, groups, train, test)
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
    inner = list(LeaveOneGroupOut().split(Xi[train], y[train], groups[train]))
    s_tr = cross_val_predict(pipe, Xi[train], y[train], cv=inner,
                             method="decision_function", n_jobs=-1)
    s_te = pipe.fit(Xi[train], y[train]).decision_function(Xi[test])
    meta = make_pipeline(StandardScaler(),
                         LogisticRegression(C=1e4, class_weight="balanced", max_iter=5000))
    meta.fit(np.column_stack([Xc[train], s_tr]), y[train])
    p_stack = meta.predict_proba(np.column_stack([Xc[test], s_te]))[:, 1]
    return p_img, p_stack, c


def run_loso_stacked(Xc, Xi, y, groups):
    p_img = np.full(len(y), np.nan)
    p_stk = np.full(len(y), np.nan)
    chosen = {}
    for site in np.unique(groups):
        test = groups == site
        p_img[test], p_stk[test], chosen[site] = fit_predict_stacked(Xc, Xi, y, groups, ~test, test)
    return p_img, p_stk, chosen


def run_loso(X, y, groups):
    oof = np.full(len(y), np.nan)
    chosen = {}
    for site in np.unique(groups):
        test = groups == site
        train = ~test
        oof[test], chosen[site] = fit_predict(X, y, groups, train, test)
    return oof, chosen


# --------------------------------------------------------------------- metrics
def site_metrics(y, p, groups):
    rows = []
    for site in np.unique(groups):
        m = groups == site
        yt, pt = y[m], p[m]
        pred = (pt >= 0.5).astype(int)
        rows.append(dict(site=site, n=int(m.sum()), n_adhd=int(yt.sum()),
                         auc=roc_auc_score(yt, pt),
                         bal_acc=balanced_accuracy_score(yt, pred),
                         sens=pred[yt == 1].mean(), spec=1 - pred[yt == 0].mean()))
    return pd.DataFrame(rows)


def _strata_index(y, groups):
    return [np.where((groups == s) & (y == c))[0]
            for s in np.unique(groups) for c in (0, 1)]


def paired_bootstrap(y, pa, pb, groups, n_boot=2000, seed=SEED):
    """Delta = model B minus model A. Returns point estimates and 95% CIs for the
    mean of per-site AUCs and for the pooled AUC."""
    rng = np.random.default_rng(seed)
    strata = _strata_index(y, groups)
    sites = np.unique(groups)

    def stats(idx):
        yy, ga, gb, gg = y[idx], pa[idx], pb[idx], groups[idx]
        per_site = [roc_auc_score(yy[gg == s], gb[gg == s]) - roc_auc_score(yy[gg == s], ga[gg == s])
                    for s in sites]
        return np.mean(per_site), roc_auc_score(yy, gb) - roc_auc_score(yy, ga)

    point = stats(np.arange(len(y)))
    boots = np.array([stats(np.concatenate([rng.choice(s, len(s), replace=True) for s in strata]))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return dict(delta_mean_site_auc=float(point[0]), ci_mean_site=[float(lo[0]), float(hi[0])],
                p_le_0_mean_site=float((boots[:, 0] <= 0).mean()),
                delta_pooled_auc=float(point[1]), ci_pooled=[float(lo[1]), float(hi[1])])


def auc_ci(y, p, groups, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    strata = _strata_index(y, groups)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        vals.append(np.mean([roc_auc_score(y[idx][groups[idx] == s], p[idx][groups[idx] == s])
                             for s in np.unique(groups)]))
    return [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])]


# --------------------------------------------------------------------- sex check
def sex_check(P, F, outdir):
    """How well do the imaging features predict SEX under the same LOSO protocol?"""
    y = P["sex"].to_numpy(int)
    g = P["site"].astype(str).to_numpy()
    rows = []
    for name, X in F.items():
        p, _ = run_loso(X, y, g)
        sm = site_metrics(y, p, g)
        rows.append(dict(features=name, n=len(y), n_features=X.shape[1],
                         mean_site_auc=sm.auc.mean(), ci=auc_ci(y, p, g, 1000),
                         pooled_auc=roc_auc_score(y, p), mean_site_bal_acc=sm.bal_acc.mean()))
        print(f"  sex check      {name:24s} mean-site AUC {sm.auc.mean():.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "sex_check.csv"), index=False)


# --------------------------------------------------------------------- driver
def build_sets(P, F, use_fd):
    """Returns (confound matrix, {imaging block name: matrix}, {stacked model: block})."""
    conf_cols = ["age", "sex"] + (["mean_fd"] if use_fd else [])
    C = P[conf_cols].to_numpy(float)
    blocks, stacked = {}, {}
    if "static" in F:
        blocks["I_static"] = F["static"]
        stacked["M1_conf+static"] = "I_static"
    if "dynamic" in F:
        blocks["I_dynamic"] = F["dynamic"]
    if "static" in F and "dynamic" in F:
        blocks["I_static+dynamic"] = np.hstack([F["static"], F["dynamic"]])
        stacked["M2_conf+static+dynamic"] = "I_static+dynamic"
    if "fc" in F:
        blocks["I_fc"] = F["fc"]
        stacked["M_fc_conf+FC"] = "I_fc"
    if "fc" in F and "dfc" in F:
        blocks["I_fc+dfc"] = np.hstack([F["fc"], F["dfc"]])
        stacked["M_dfc_conf+FC+dFC"] = "I_fc+dfc"
    return C, blocks, stacked


COMPARISONS = [("M0_confounds", "M1_conf+static"),
               ("M1_conf+static", "M2_conf+static+dynamic"),
               ("M0_confounds", "M2_conf+static+dynamic"),
               ("M0_confounds", "M_fc_conf+FC"),
               ("M_fc_conf+FC", "M_dfc_conf+FC+dFC"),
               ("M0_confounds", "M_dfc_conf+FC+dFC")]


def analyse(P, F, label, outdir, n_boot):
    y = P["dx"].to_numpy(int)
    g = P["site"].astype(str).to_numpy()
    C, blocks, stacked = build_sets(P, F, use_fd=("nofd" not in label))
    preds, chosen_all, nfeat = {}, {}, {}
    p, chosen_all["M0_confounds"] = run_loso(C, y, g)
    preds["M0_confounds"], nfeat["M0_confounds"] = p, C.shape[1]
    need = {b: m for m, b in stacked.items()}
    for bname, Xi in blocks.items():
        if bname in need:
            p_img, p_stk, ch = run_loso_stacked(C, Xi, y, g)
            preds[need[bname]], chosen_all[need[bname]] = p_stk, ch
            nfeat[need[bname]] = C.shape[1] + Xi.shape[1]
        else:
            p_img, ch = run_loso(Xi, y, g)
        preds[bname], chosen_all[bname], nfeat[bname] = p_img, ch, Xi.shape[1]
    per_site, summary = [], []
    for name, p in preds.items():
        sm = site_metrics(y, p, g).assign(model=name, analysis=label)
        per_site.append(sm)
        summary.append(dict(analysis=label, model=name, n=len(y), n_features=nfeat[name],
                            mean_site_auc=sm.auc.mean(), ci=auc_ci(y, p, g, n_boot),
                            pooled_auc=roc_auc_score(y, p),
                            mean_site_bal_acc=sm.bal_acc.mean(), chosen_C=chosen_all[name]))
        print(f"  {label:14s} {name:24s} mean-site AUC {sm.auc.mean():.3f}", flush=True)
    deltas = []
    for a, b in COMPARISONS:
        if a in preds and b in preds:
            d = paired_bootstrap(y, preds[a], preds[b], g, n_boot)
            deltas.append(dict(analysis=label, comparison=f"{b} - {a}", **d))
    pd.DataFrame(preds).assign(subject_id=P.index, site=g, dx=y).to_csv(
        os.path.join(outdir, f"oof_{label}.csv"), index=False)
    return pd.concat(per_site), summary, deltas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", required=True)
    ap.add_argument("--static")
    ap.add_argument("--dynamic")
    ap.add_argument("--fc")
    ap.add_argument("--dfc")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    blocks = {k: load_block(v) for k, v in
              {"static": a.static, "dynamic": a.dynamic, "fc": a.fc, "dfc": a.dfc}.items() if v}
    P, F = assemble(pd.read_csv(a.participants), blocks)

    cohort = (P.groupby(["site", "dx"]).size().unstack(fill_value=0)
                .rename(columns={0: "TD", 1: "ADHD"}))
    cohort.to_csv(os.path.join(a.out, "cohort_by_site.csv"))
    print(cohort, flush=True)

    analyses = {"main": (P, F), "main_nofd": (P, F)}
    male = (P["sex"] == 1).to_numpy()
    analyses["male_only"] = (P[male], {k: v[male] for k, v in F.items()})

    all_site, all_sum, all_delta = [], [], []
    for label, (PP, FF) in analyses.items():
        s, m, d = analyse(PP, FF, label, a.out, a.n_boot)
        all_site.append(s)
        all_sum += m
        all_delta += d
    sex_check(P, F, a.out)
    pd.concat(all_site).to_csv(os.path.join(a.out, "per_site_metrics.csv"), index=False)
    pd.DataFrame(all_sum).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    pd.DataFrame(all_delta).to_csv(os.path.join(a.out, "paired_deltas.csv"), index=False)
    with open(os.path.join(a.out, "run_info.json"), "w") as fh:
        json.dump(dict(seed=SEED, Cs=CS.tolist(), n_boot=a.n_boot, n=len(P)), fh, indent=2)


if __name__ == "__main__":
    main()
