"""Upper bounds, leave-one-cohort-out, regions, regularisation and pooled-vs-LOSO checks.

Jobs (comma-separated --jobs):
  margin       one-sided and Bonferroni-adjusted upper bounds of every paired gain, the
               bound at each reference margin, and the bootstrap probability that the
               gain exceeds 0.02 (from saved out-of-site predictions; --extra adds rows
               for other analysis versions, label=path/to/oof_main.csv)
  cohort7      leave-one-COHORT-out (KKI, NYU, NeuroImage, OHSU, Peking 1, 2, 3 held out
               separately): out-of-cohort predictions and per-cohort gains
  cohort7_180  the same with features from the first 180 s (--dur180)
  regions      cortical (Schaefer-200) versus subcortical + cerebellar (Tian S1 + Buckner)
               features
  reg          regularisation: wide C grid, convergence, alternative penalties (L1, elastic
               net, shrinkage LDA)
  dur180       duration-matched analysis: every feature from the first 180 s
  inflate      pooled stratified 5-fold CV versus leave-one-site-out, identification of
               site and prediction of scan duration from each feature set

python -I bounds_cohorts_regions.py --real output/GSR --dur180 output/GSR_180s/features \
    --out output/GSR/bounds --jobs margin,cohort7,cohort7_180,regions,reg,inflate \
    --extra "first 180 s=output/GSR_180s/results/oof_main.csv" "no GSR=output/noGSR/results/oof_main.csv"
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso import run_loso, run_loso_stacked  # noqa: E402
from cvtools import auc, site_auc, boot, dfc_sd  # noqa: E402
from features import alff_falff, dynamic_alff, static_fc  # noqa: E402

SEED = 20261117
COMPS = [("M0_confounds", "M1_conf+static", "Static ALFF vs baseline"),
         ("M1_conf+static", "M2_conf+static+dynamic", "Dynamic ALFF added to static ALFF"),
         ("M0_confounds", "M2_conf+static+dynamic", "Static + dynamic ALFF vs baseline"),
         ("M0_confounds", "M_fc_conf+FC", "Static FC vs baseline"),
         ("M_fc_conf+FC", "M_dfc_conf+FC+dFC", "Dynamic FC added to static FC"),
         ("M0_confounds", "M_dfc_conf+FC+dFC", "Static + dynamic FC vs baseline")]


def strata_boot(y, g, units, rng):
    st = [np.where((g == k) & (y == c))[0] for k in units for c in (0, 1)]
    return np.concatenate([rng.choice(s, len(s)) for s in st])


def delta_dist(O, y, g, units, a, b, rng, n=2000):
    pa, pb = O[a].to_numpy(), O[b].to_numpy()
    f = lambda i: (site_auc(y[i], pb[i], g[i], units) - site_auc(y[i], pa[i], g[i], units)).mean()  # noqa: E731
    return f(np.concatenate([np.where(g == k)[0] for k in units])), np.array([f(strata_boot(y, g, units, rng)) for _ in range(n)])


def load_blocks(real, P, fdir=None):
    fdir = fdir or os.path.join(real, "features")

    def blk(name):
        if name in ("static", "dynamic"):
            d = pd.read_csv(os.path.join(fdir, f"{name}.csv"))
            d[d.columns[0]] = d[d.columns[0]].astype(str)
            return d.set_index(d.columns[0]).loc[P.subject_id].to_numpy(float)
        z = np.load(os.path.join(fdir, f"{name}.npz"), allow_pickle=True)
        idx = pd.Index(z["ids"].astype(str))
        return z["X"][idx.get_indexer(P.subject_id)].astype(np.float32)
    return {k: blk(k) for k in ("static", "dynamic", "fc", "dfc")}


def run_models(P, F, groups, label, out):
    """Main model set under leave-one-group-out with the given grouping."""
    y = P.dx.to_numpy(int)
    C = P[["age", "sex", "mean_fd"]].to_numpy(float)
    preds = {}
    t0 = time.time()
    preds["M0_confounds"], _ = run_loso(C, y, groups)
    for name, Xi, stk in [("static", F["static"], "M1_conf+static"),
                          ("static+dynamic", np.hstack([F["static"], F["dynamic"]]), "M2_conf+static+dynamic"),
                          ("fc", F["fc"], "M_fc_conf+FC"),
                          ("fc+dfc", np.hstack([F["fc"], F["dfc"]]), "M_dfc_conf+FC+dFC")]:
        pi, ps, _ = run_loso_stacked(C, Xi, y, groups)
        preds["I_" + name], preds[stk] = pi, ps
        print(f"  [{label}] {name}: alone {site_auc(y, pi, groups, np.unique(groups)).mean():.3f} "
              f"+base {site_auc(y, ps, groups, np.unique(groups)).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    pi, _ = run_loso(F["dynamic"], y, groups)
    preds["I_dynamic"] = pi
    O = pd.DataFrame(preds).assign(subject_id=P.subject_id.values, group=groups, dx=y)
    O.to_csv(os.path.join(out, f"oof_{label}.csv"), index=False)
    return O


def summarise_units(O, y, g, units, label, rng):
    rows, per = [], []
    for a, b, lab in COMPS:
        d0, bs = delta_dist(O, y, g, units, a, b, rng)
        rows.append(dict(analysis=label, comparison=lab, delta=d0, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         up95=np.percentile(bs, 95)))
        for k in units:
            m = g == k
            per.append(dict(analysis=label, comparison=lab, unit=k, n=int(m.sum()),
                            delta=auc(y[m], O[b].to_numpy()[m]) - auc(y[m], O[a].to_numpy()[m])))
    return rows, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", default="margin,cohort7,reg,dur180,inflate")
    ap.add_argument("--dur180", help="features dir of the 180-s build")
    ap.add_argument("--extra", nargs="*", default=[], help="label=path/to/oof_main.csv for extra margin rows")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = a.jobs.split(",")
    rng = np.random.default_rng(SEED)
    P = pd.read_csv(os.path.join(a.real, "features", "participants_qc.csv"))
    P["subject_id"] = P.subject_id.astype(str)
    P["cohort"] = P.subject_id.str.replace(r"_sub-.*$", "", regex=True)
    y = P.dx.to_numpy(int)
    site = P.site.astype(str).to_numpy()

    # ------------------------------------------------------------------ margin
    if "margin" in jobs:
        rows = []
        specs = [("main", os.path.join(a.real, "results", "oof_main.csv"), None),
                 ("excl. NeuroImage", os.path.join(a.real, "results", "oof_main.csv"), "exNI"),
                 ("male only", os.path.join(a.real, "results", "oof_male_only.csv"), "exNI")]
        specs += [(e.split("=", 1)[0], e.split("=", 1)[1], None) for e in a.extra]
        for label, f, keep in specs:
            O = pd.read_csv(f)
            yy, gg = O.dx.to_numpy(int), O.site.to_numpy(str)
            units = np.unique(gg) if keep is None else np.array([s for s in np.unique(gg) if s != "NeuroImage"])
            k = len(COMPS)
            for a_, b_, lab in COMPS:
                d0, bs = delta_dist(O, yy, gg, units, a_, b_, rng)
                up = np.percentile(bs, 95)
                up_bonf = np.percentile(bs, 100 * (1 - 0.05 / k))
                r = dict(analysis=label, comparison=lab, delta=d0, upper95=up, upper95_bonferroni=up_bonf,
                         p_gain_gt_0p02=float((bs > 0.02).mean()), p_gain_gt_0p01=float((bs > 0.01).mean()),
                         p_gain_gt_0=float((bs > 0).mean()))
                for mgn in (0.01, 0.015, 0.02, 0.03, 0.05):
                    r[f"nonsup_{mgn}"] = bool(up < mgn)
                    r[f"nonsup_bonf_{mgn}"] = bool(up_bonf < mgn)
                rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "margin_sensitivity.csv"), index=False)
        print("margin done", flush=True)

    F = load_blocks(a.real, P) if any(j in jobs for j in ("cohort7", "reg", "inflate", "regions")) else None

    # ------------------------------------------------------------------ cohort7
    if "cohort7" in jobs:
        g7 = P.cohort.to_numpy(str)
        O = run_models(P, F, g7, "cohort7", a.out)
        units = np.unique(g7)
        rows, per = summarise_units(O, y, g7, units, "7 cohorts", rng)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "cohort7_deltas.csv"), index=False)
        PE = pd.DataFrame(per)
        PE.to_csv(os.path.join(a.out, "cohort7_per_cohort.csv"), index=False)
        # t prediction interval over cohorts and a two-level bootstrap
        sm = []
        idx_by = {k: [np.where((g7 == k) & (y == c))[0] for c in (0, 1)] for k in units}
        for a_, b_, lab in COMPS:
            v = PE[PE.comparison == lab].delta.to_numpy()
            kk, mu, sd = len(v), v.mean(), v.std(ddof=1)
            t = stats.t.ppf(0.975, kk - 1)
            pa, pb = O[a_].to_numpy(), O[b_].to_numpy()
            hb = []
            for _ in range(2000):
                ks = rng.choice(units, len(units), replace=True)
                vals = []
                for kx in ks:
                    i = np.concatenate([rng.choice(s, len(s)) for s in idx_by[kx]])
                    vals.append(auc(y[i], pb[i]) - auc(y[i], pa[i]))
                hb.append(np.mean(vals))
            hb = np.array(hb)
            sm.append(dict(comparison=lab, k=kk, mean=mu, sd_between=sd, t_ci=[mu - t * sd / np.sqrt(kk), mu + t * sd / np.sqrt(kk)],
                           t_pi=[mu - t * sd * np.sqrt(1 + 1 / kk), mu + t * sd * np.sqrt(1 + 1 / kk)],
                           twolevel_ci=[np.percentile(hb, 2.5), np.percentile(hb, 97.5)],
                           twolevel_up95=np.percentile(hb, 95), p_new_cohort_gain_gt_0p02=float((v > 0.02).mean()),
                           max_cohort_gain=v.max()))
        pd.DataFrame(sm).to_csv(os.path.join(a.out, "cohort7_newsite.csv"), index=False)
        print("cohort7 done", flush=True)

    # ------------------------------------------------------------------ reg
    if "reg" in jobs:
        out = []
        C_WIDE = np.logspace(-9, 6, 31)
        for name, X in [("static ALFF", F["static"]), ("static + dynamic ALFF", np.hstack([F["static"], F["dynamic"]])),
                        ("static FC", F["fc"])]:
            for model, est, grid in [
                ("L2, wide grid", make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=20000)),
                 {"logisticregression__C": C_WIDE}),
                ("L1", make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", max_iter=20000)),
                 {"logisticregression__C": np.logspace(-4, 2, 13)}),
                ("elastic net (l1 ratio 0.5)", make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", l1_ratio=0.5, solver="saga", class_weight="balanced", max_iter=5000, tol=1e-3)),
                 {"logisticregression__C": np.logspace(-4, 1, 6)}),
                ("shrinkage LDA (Ledoit-Wolf)", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")), {})]:
                if name == "static FC" and (model.startswith("elastic") or model.startswith("shrinkage")):
                    continue  # 19,900 features: saga too slow, LDA needs a 19,900 x 19,900 covariance
                t0 = time.time()
                sc = np.full(len(y), np.nan)
                info = []
                for s in np.unique(site):
                    te, tr = site == s, site != s
                    if grid:
                        cv = list(LeaveOneGroupOut().split(X[tr], y[tr], site[tr]))
                        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(X[tr], y[tr])
                        best = gs.best_estimator_
                        c = list(gs.best_params_.values())[0]
                        lr = best[-1]
                        conv = bool(np.all(lr.n_iter_ < lr.max_iter)) if hasattr(lr, "n_iter_") else True
                        edge = bool(np.isclose(c, min(grid[list(grid)[0]])) or np.isclose(c, max(grid[list(grid)[0]])))
                    else:
                        best = est.fit(X[tr], y[tr]); c, conv, edge = np.nan, True, False
                    sc[te] = best.decision_function(X[te])
                    info.append(dict(site=s, C=c, converged=conv, at_edge=edge, score_sd=float(np.std(sc[te]))))
                I = pd.DataFrame(info)
                out.append(dict(features=name, model=model, mean_site_auc=site_auc(y, sc, site, np.unique(site)).mean(),
                                n_edge=int(I.at_edge.sum()), all_converged=bool(I.converged.all()),
                                log10C=";".join(f"{np.log10(v):.1f}" if np.isfinite(v) else "-" for v in I.C),
                                score_sd=";".join(f"{v:.3g}" for v in I.score_sd), seconds=round(time.time() - t0)))
                print(f"  [reg] {name} / {model}: AUC {out[-1]['mean_site_auc']:.3f}, edge {out[-1]['n_edge']}, conv {out[-1]['all_converged']}", flush=True)
                pd.DataFrame(out).to_csv(os.path.join(a.out, "regularisation.csv"), index=False)
        pd.DataFrame(out).to_csv(os.path.join(a.out, "regularisation.csv"), index=False)

    # ------------------------------------------------------------------ dur180
    if "dur180" in jobs:
        F180 = load_blocks(a.real, P, a.dur180)
        O = run_models(P, F180, site, "dur180", a.out)
        rows, per = summarise_units(O, y, site, np.unique(site), "first 180 s", rng)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "dur180_deltas.csv"), index=False)
        pd.DataFrame(per).to_csv(os.path.join(a.out, "dur180_per_site.csv"), index=False)
        summ = [dict(model=c, mean_site_auc=site_auc(y, O[c].to_numpy(), site, np.unique(site)).mean())
                for c in O.columns if c not in ("subject_id", "group", "dx")]
        pd.DataFrame(summ).to_csv(os.path.join(a.out, "dur180_summary.csv"), index=False)
        print("dur180 done", flush=True)

    # ------------------------------------------------------------------ cohort7_180
    if "cohort7_180" in jobs:
        F180 = load_blocks(a.real, P, a.dur180)
        g7 = P.cohort.to_numpy(str)
        O = run_models(P, F180, g7, "cohort7_180", a.out)
        units = np.unique(g7)
        rows, per = summarise_units(O, y, g7, units, "7 cohorts, first 180 s", rng)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "cohort7_180_deltas.csv"), index=False)
        PE = pd.DataFrame(per)
        PE.to_csv(os.path.join(a.out, "cohort7_180_per_cohort.csv"), index=False)
        sm = []
        idx_by = {k: [np.where((g7 == k) & (y == c))[0] for c in (0, 1)] for k in units}
        for a_, b_, lab in COMPS:
            v = PE[PE.comparison == lab].delta.to_numpy()
            kk, mu, sd = len(v), v.mean(), v.std(ddof=1)
            t = stats.t.ppf(0.975, kk - 1)
            pa, pb = O[a_].to_numpy(), O[b_].to_numpy()
            hb = []
            for _ in range(2000):
                ks = rng.choice(units, len(units), replace=True)
                vals = []
                for kx in ks:
                    i = np.concatenate([rng.choice(s_, len(s_)) for s_ in idx_by[kx]])
                    vals.append(auc(y[i], pb[i]) - auc(y[i], pa[i]))
                hb.append(np.mean(vals))
            hb = np.array(hb)
            sm.append(dict(comparison=lab, k=kk, mean=mu, sd_between=sd,
                           t_pi=[mu - t * sd * np.sqrt(1 + 1 / kk), mu + t * sd * np.sqrt(1 + 1 / kk)],
                           twolevel_ci=[np.percentile(hb, 2.5), np.percentile(hb, 97.5)],
                           twolevel_up95=np.percentile(hb, 95), max_cohort_gain=v.max()))
        pd.DataFrame(sm).to_csv(os.path.join(a.out, "cohort7_180_newsite.csv"), index=False)
        print("cohort7_180 done", flush=True)

    # ------------------------------------------------------------------ regions
    if "regions" in jobs:
        F = F if F is not None else load_blocks(a.real, P)
        n = 230
        ctx = np.arange(200)
        sub = np.arange(200, 230)
        iu = np.triu_indices(n, 1)
        e_ctx = (iu[0] < 200) & (iu[1] < 200)
        e_sub = (iu[0] >= 200) | (iu[1] >= 200)       # every edge touching subcortex/cerebellum
        def cols_static(r):                              # mALFF r, fALFF r
            return np.concatenate([r, n + r])
        def cols_dyn(r):
            return np.concatenate([r, n + r, 2 * n + r, 3 * n + r])
        rows = []
        for setname, rr, ee in [("cortex (Schaefer 200)", ctx, e_ctx), ("subcortex + cerebellum (30)", sub, e_sub)]:
            FF = {"static": F["static"][:, cols_static(rr)], "dynamic": F["dynamic"][:, cols_dyn(rr)],
                  "fc": F["fc"][:, ee], "dfc": F["dfc"][:, ee]}
            O = run_models(P, FF, site, "regions_" + setname.split()[0], a.out)
            r_, _ = summarise_units(O, y, site, np.unique(site), setname, rng)
            for r in r_:
                r["alone_static"] = site_auc(y, O["I_static"].to_numpy(), site, np.unique(site)).mean()
                r["alone_fc"] = site_auc(y, O["I_fc"].to_numpy(), site, np.unique(site)).mean()
            rows += r_
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "regions_deltas.csv"), index=False)
        print("regions done", flush=True)

    # ------------------------------------------------------------------ inflate
    if "inflate" in jobs:
        F = F if F is not None else load_blocks(a.real, P)
        sets = {"full scan": F}
        if a.dur180:
            sets["first 180 s"] = load_blocks(a.real, P, a.dur180)
        dur = P.n_volumes.to_numpy(float) * P.tr.to_numpy(float)
        rows = []
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        for setname, FF in sets.items():
            for fname, X in [("static ALFF", FF["static"]), ("dynamic ALFF", FF["dynamic"]), ("static FC", FF["fc"]), ("dynamic FC", FF["dfc"])]:
                t0 = time.time()
                est = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
                grid = {"logisticregression__C": np.logspace(-6, 3, 10)}
                # pooled CV: random folds that mix sites (the design used by most published classifiers)
                pp = cross_val_predict(GridSearchCV(est, grid, scoring="roc_auc", cv=StratifiedKFold(4, shuffle=True, random_state=1), n_jobs=-1),
                                       X, y, cv=skf, method="decision_function")
                pooled = roc_auc_score(y, pp)
                lo, _ = run_loso(X, y, site)
                loso = site_auc(y, lo, site, np.unique(site)).mean()
                # site identification (macro one-vs-rest AUC) and scan-duration prediction, pooled CV
                ps = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1e-2, max_iter=5000)), X, site,
                                       cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")
                site_auc_macro = roc_auc_score(pd.get_dummies(site).to_numpy(), ps, average="macro")
                pd_ = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 6, 17))), X, dur, cv=KFold(5, shuffle=True, random_state=SEED))
                r2 = 1 - np.sum((dur - pd_) ** 2) / np.sum((dur - dur.mean()) ** 2)
                rows.append(dict(data=setname, features=fname, pooled_cv_auc=pooled, loso_mean_site_auc=loso,
                                 inflation=pooled - loso, site_identification_auc=site_auc_macro, duration_r2=r2,
                                 seconds=round(time.time() - t0)))
                print(f"  [inflate] {setname} {fname}: pooled {pooled:.3f} LOSO {loso:.3f} site-ID {site_auc_macro:.3f} dur R2 {r2:.2f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "inflation.csv"), index=False)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
