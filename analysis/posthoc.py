"""Analyses computed from saved out-of-site predictions (no refitting unless stated):
baseline ablation, within-site univariate tests, association of imaging scores with
diagnosis after adjustment, chosen penalties, decision thresholds, drop-one-site and
site-level intervals, random-effects pooling of site gains, weighting, and included
versus excluded participants.

python -I posthoc.py --res output/GSR/results --features output/GSR/features \
    --motion output/motion.csv --out output/GSR/posthoc
"""
import argparse
import ast
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso import run_loso, SEED  # noqa: E402

N_BOOT = 2000
SE_FLOOR = 0.002  # sites where both models rank identically have bootstrap SE 0
DELTA = 0.02  # smallest gain in mean-site AUC regarded as meaningful (non-superiority margin)
COMPS = [("M0_confounds", "M1_conf+static", "Static ALFF vs baseline"),
         ("M1_conf+static", "M2_conf+static+dynamic", "Dynamic ALFF added to static ALFF"),
         ("M0_confounds", "M2_conf+static+dynamic", "Static + dynamic ALFF vs baseline"),
         ("M0_confounds", "M_fc_conf+FC", "Static FC vs baseline"),
         ("M_fc_conf+FC", "M_dfc_conf+FC+dFC", "Dynamic FC added to static FC"),
         ("M0_confounds", "M_dfc_conf+FC+dFC", "Static + dynamic FC vs baseline")]


def strata(y, g, sites):
    return [np.where((g == s) & (y == c))[0] for s in sites for c in (0, 1)]


def boot_idx(rng, st):
    return np.concatenate([rng.choice(s, len(s), replace=True) for s in st])


def site_aucs(y, p, g, sites):
    return np.array([roc_auc_score(y[g == s], p[g == s]) for s in sites])


def dl_meta(est, se):
    """DerSimonian-Laird random-effects pooling with a 95% prediction interval (t, k-2 df)."""
    est, se = np.asarray(est, float), np.maximum(np.asarray(se, float), SE_FLOOR)
    w = 1 / se ** 2
    fe = np.sum(w * est) / w.sum()
    q = np.sum(w * (est - fe) ** 2)
    k = len(est)
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c)
    wr = 1 / (se ** 2 + tau2)
    mu = np.sum(wr * est) / wr.sum()
    se_mu = np.sqrt(1 / wr.sum())
    tcrit = stats.t.ppf(0.975, k - 2)
    pi = (mu - tcrit * np.sqrt(tau2 + se_mu ** 2), mu + tcrit * np.sqrt(tau2 + se_mu ** 2))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return dict(pooled=mu, ci=(mu - 1.96 * se_mu, mu + 1.96 * se_mu), tau2=tau2, I2=i2,
                pred_int=pi, Q=q, k=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)

    ap.add_argument("--features", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    out = {}

    P = pd.read_csv(os.path.join(a.features, "participants_qc.csv"))
    O = pd.read_csv(os.path.join(a.res, "oof_main.csv"))
    assert list(O.subject_id) == list(P.subject_id)
    y, g = O.dx.to_numpy(int), O.site.to_numpy(str)
    sites = np.unique(g)
    n_site = np.array([(g == s).sum() for s in sites])

    # ---- per-site paired differences with within-site bootstrap CIs ----------
    rows = []
    boot_store = {}
    for a_, b_, lab in COMPS:
        for s in sites:
            m = g == s
            ys, pa, pb = y[m], O[a_].to_numpy()[m], O[b_].to_numpy()[m]
            st = [np.where(ys == c)[0] for c in (0, 1)]
            d0 = roc_auc_score(ys, pb) - roc_auc_score(ys, pa)
            bs = []
            for _ in range(N_BOOT):
                i = boot_idx(rng, st)
                bs.append(roc_auc_score(ys[i], pb[i]) - roc_auc_score(ys[i], pa[i]))
            bs = np.array(bs)
            boot_store[(lab, s)] = bs
            rows.append(dict(comparison=lab, site=s, n=int(m.sum()), delta=d0,
                             lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), se=bs.std(ddof=1)))
    SD = pd.DataFrame(rows)
    SD.to_csv(os.path.join(a.out, "site_deltas.csv"), index=False)

    # ---- random-effects pooling across sites, prediction interval for a new site ----
    meta = []
    for lab, sub in SD.groupby("comparison", sort=False):
        r = dl_meta(sub.delta.values, sub.se.values)
        meta.append(dict(quantity=f"dAUC: {lab}", **{k: v for k, v in r.items()}))
    for mod in ["M0_confounds", "M1_conf+static", "M2_conf+static+dynamic", "M_fc_conf+FC",
                "M_dfc_conf+FC+dFC", "I_static", "I_dynamic", "I_fc", "I_fc+dfc"]:
        p = O[mod].to_numpy()
        est, se = [], []
        for s in sites:
            m = g == s
            ys, ps = y[m], p[m]
            st = [np.where(ys == c)[0] for c in (0, 1)]
            est.append(roc_auc_score(ys, ps))
            se.append(np.std([roc_auc_score(ys[i], ps[i]) for i in
                              (boot_idx(rng, st) for _ in range(N_BOOT))], ddof=1))
        est, se = np.array(est), np.array(se)
        lg = np.log(est / (1 - est))           # pool on the logit scale (delta-method SE)
        r = dl_meta(lg, se / (est * (1 - est)))
        inv = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
        r.update(pooled=inv(r["pooled"]), ci=tuple(inv(np.array(r["ci"]))),
                 pred_int=tuple(inv(np.array(r["pred_int"]))), scale="logit, back-transformed")
        meta.append(dict(quantity=f"AUC: {mod}", **r))
    M = pd.DataFrame(meta)
    M.to_csv(os.path.join(a.out, "random_effects.csv"), index=False)

    # ---- leave-one-site-out of the SUMMARY (influence of each site) -------------------
    infl = []
    for lab, sub in SD.groupby("comparison", sort=False):
        for s in sites:
            infl.append(dict(comparison=lab, dropped=s, mean_delta=sub[sub.site != s].delta.mean()))
    m0 = site_aucs(y, O["M0_confounds"].to_numpy(), g, sites)
    for i, s in enumerate(sites):
        infl.append(dict(comparison="Baseline AUC", dropped=s, mean_delta=np.delete(m0, i).mean()))
    pd.DataFrame(infl).to_csv(os.path.join(a.out, "drop_one_site.csv"), index=False)

    # ---- participant-weighted mean and pooled AUC --------------------------------------
    w = []
    for mod in [c for c in O.columns if c not in ("subject_id", "site", "dx")]:
        sa = site_aucs(y, O[mod].to_numpy(), g, sites)
        w.append(dict(model=mod, mean_site_auc=sa.mean(), weighted_auc=np.average(sa, weights=n_site),
                      pooled_auc=roc_auc_score(y, O[mod]), **{f"auc_{s}": v for s, v in zip(sites, sa)}))
    pd.DataFrame(w).to_csv(os.path.join(a.out, "weighting.csv"), index=False)

    # ---- baseline ablation (refits 3-feature models only; cheap) ---------------------
    abl = []
    combos = {"age": ["age"], "sex": ["sex"], "FD": ["mean_fd"], "age+sex": ["age", "sex"],
              "age+FD": ["age", "mean_fd"], "sex+FD": ["sex", "mean_fd"],
              "age+sex+FD": ["age", "sex", "mean_fd"]}
    oof_abl = {}
    for name, cols in combos.items():
        p, _ = run_loso(P[cols].to_numpy(float), y, g)
        oof_abl[name] = p
        sa = site_aucs(y, p, g, sites)
        abl.append(dict(baseline=name, mean_site_auc=sa.mean(), pooled_auc=roc_auc_score(y, p),
                        **{f"auc_{s}": v for s, v in zip(sites, sa)}))
    pd.DataFrame(abl).to_csv(os.path.join(a.out, "baseline_ablation.csv"), index=False)
    # within-site univariate associations of the baseline variables with diagnosis
    uni = []
    for s in sites:
        d = P[P.site == s]
        for v in ["age", "sex", "mean_fd"]:
            x = d[v].to_numpy(float)
            auc = roc_auc_score(d.dx, x) if d[v].nunique() > 1 else np.nan
            uni.append(dict(site=s, variable=v, auc_univariate=auc,
                            adhd_mean=d[d.dx == 1][v].mean(), td_mean=d[d.dx == 0][v].mean()))
    pd.DataFrame(uni).to_csv(os.path.join(a.out, "within_site_univariate.csv"), index=False)

    # ---- does the out-of-site imaging score predict ADHD after adjustment? ------------
    import statsmodels.formula.api as smf
    D = P[["subject_id", "site", "dx", "age", "sex", "mean_fd"]].copy()
    adj = []
    for mod in ["I_static", "I_dynamic", "I_static+dynamic", "I_fc", "I_fc+dfc"]:
        p = np.clip(O[mod].to_numpy(), 1e-6, 1 - 1e-6)
        sc = np.log(p / (1 - p))
        D["score"] = (sc - sc.mean()) / sc.std()
        for subset, dd in [("all", D), ("male", D[D.sex == 1]), ("female", D[D.sex == 0])]:
            f = "dx ~ score + age + mean_fd + C(site)" + (" + sex" if subset == "all" else "")
            dd = dd[dd.groupby("site").dx.transform("nunique") == 2]
            try:
                r = smf.logit(f, data=dd).fit(disp=0)
                b, ci = r.params["score"], r.conf_int().loc["score"]
                adj.append(dict(imaging=mod, subset=subset, n=len(dd), n_adhd=int(dd.dx.sum()),
                                OR_per_SD=np.exp(b), OR_lo=np.exp(ci[0]), OR_hi=np.exp(ci[1]),
                                p=r.pvalues["score"]))
            except Exception as e:  # noqa: BLE001
                adj.append(dict(imaging=mod, subset=subset, n=len(dd), error=str(e)))
    pd.DataFrame(adj).to_csv(os.path.join(a.out, "adjusted_score_association.csv"), index=False)

    # ---- non-superiority (one-sided 95% upper bound vs +DELTA) --------------------------
    def nonsup(Oo, yy, gg, keep_sites, label):
        st = strata(yy, gg, keep_sites)
        res = []
        for a_, b_, lab in COMPS:
            pa, pb = Oo[a_].to_numpy(), Oo[b_].to_numpy()

            def f(i):
                return np.mean([roc_auc_score(yy[i][gg[i] == s], pb[i][gg[i] == s]) -
                                roc_auc_score(yy[i][gg[i] == s], pa[i][gg[i] == s]) for s in keep_sites])
            idx_all = np.concatenate(st)
            d0 = f(idx_all)
            bs = np.array([f(boot_idx(rng, st)) for _ in range(N_BOOT)])
            up = np.percentile(bs, 95)
            res.append(dict(analysis=label, comparison=lab, delta=d0, ci90_lo=np.percentile(bs, 5),
                            upper95_one_sided=up, margin=DELTA,
                            conclusion="gain < margin (non-superiority shown)" if up < DELTA
                            else "inconclusive at this margin"))
        return res
    ns = nonsup(O, y, g, sites, "main (5 sites)")
    ns += nonsup(O, y, g, sites[sites != "NeuroImage"], "excl. NeuroImage (4 sites)")
    Om = pd.read_csv(os.path.join(a.res, "oof_male_only.csv"))
    ym, gm = Om.dx.to_numpy(int), Om.site.to_numpy(str)
    ns += nonsup(Om, ym, gm, np.array([s for s in np.unique(gm) if s != "NeuroImage"]), "male only (4 sites)")
    pd.DataFrame(ns).to_csv(os.path.join(a.out, "nonsuperiority.csv"), index=False)

    # ---- threshold choice --------------------------------------------------------------
    th = []
    for mod in ["M0_confounds", "M1_conf+static", "M2_conf+static+dynamic", "M_fc_conf+FC",
                "M_dfc_conf+FC+dFC"]:
        p = O[mod].to_numpy()
        ba05, bay, bap = [], [], []
        for s in sites:
            m, o = g == s, g != s
            fpr, tpr, t = roc_curve(y[o], p[o])  # Youden threshold from the OTHER sites' predictions
            ty = t[np.argmax(tpr - fpr)]
            tp = np.quantile(p[o], 1 - y[o].mean())  # threshold matching training prevalence
            ba05.append(balanced_accuracy_score(y[m], p[m] >= 0.5))
            bay.append(balanced_accuracy_score(y[m], p[m] >= ty))
            bap.append(balanced_accuracy_score(y[m], p[m] >= tp))
        th.append(dict(model=mod, bal_acc_0p5=np.mean(ba05), bal_acc_youden_other_sites=np.mean(bay),
                       bal_acc_prevalence_matched=np.mean(bap)))
    pd.DataFrame(th).to_csv(os.path.join(a.out, "thresholds.csv"), index=False)

    # ---- regularisation chosen per held-out site --------------------------------------
    S = pd.read_csv(os.path.join(a.res, "summary.csv"))
    cr = []
    for _, r in S[S.analysis == "main"].iterrows():
        d = ast.literal_eval(r.chosen_C.replace("np.float64(", "").replace(")", ""))
        v = np.log10(list(d.values()))
        cr.append(dict(model=r.model, n_features=r.n_features, **{f"log10C_{k}": round(x, 2) for k, x in zip(d, v)},
                       range_orders=round(v.max() - v.min(), 2),
                       at_grid_edge=bool(np.any(np.isclose(v, -6)) or np.any(np.isclose(v, 3)))))
    pd.DataFrame(cr).to_csv(os.path.join(a.out, "chosen_C.csv"), index=False)

    # ---- included vs excluded ------------------------------------------------------------
    C = pd.read_csv(a.motion).rename(columns={"dx": "diagnosis"})
    C["status"] = np.where(C.excluded_motion == 1, "excluded: motion",
                           np.where(C.n_flat_rois > 0, "excluded: coverage", "included"))
    C["female"] = 1 - C.sex
    grp = C.groupby(["site", "status"]).agg(n=("subject_id", "size"), adhd=("diagnosis", "sum"),
                                            female=("female", "sum"), age=("age", "mean"),
                                            mean_fd=("mean_fd", "mean")).reset_index()
    grp.to_csv(os.path.join(a.out, "included_vs_excluded_by_site.csv"), index=False)
    tests = []
    C["excl"] = (C.status != "included").astype(int)
    for scope, d in [("all sites", C), ("NeuroImage", C[C.site == "NeuroImage"])]:
        for v, kind in [("diagnosis", "cat"), ("female", "cat"), ("age", "cont"), ("mean_fd", "cont")]:
            dd = d.dropna(subset=[v])
            if kind == "cat":
                tab = pd.crosstab(dd.excl, dd[v])
                p = stats.fisher_exact(tab)[1] if tab.shape == (2, 2) else np.nan
            else:
                p = stats.mannwhitneyu(dd[dd.excl == 1][v], dd[dd.excl == 0][v]).pvalue
            tests.append(dict(scope=scope, variable=v, included=dd[dd.excl == 0][v].mean(),
                              excluded=dd[dd.excl == 1][v].mean(), n_incl=int((dd.excl == 0).sum()),
                              n_excl=int((dd.excl == 1).sum()), p=p))
    pd.DataFrame(tests).to_csv(os.path.join(a.out, "included_vs_excluded_tests.csv"), index=False)

    # ---- Table 1 by site and diagnosis --------------------------------------------------
    t1 = P.assign(female=1 - P.sex).groupby(["site", "dx"]).agg(
        n=("subject_id", "size"), age_mean=("age", "mean"), age_sd=("age", "std"),
        female_pct=("female", lambda x: 100 * x.mean()), fd_mean=("mean_fd", "mean"),
        fd_sd=("mean_fd", "std"), tr=("tr", "first"), volumes=("n_volumes", "median")).reset_index()
    t1.to_csv(os.path.join(a.out, "table1_by_dx.csv"), index=False)

    # ---- figure of paired changes ---------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = ["Static ALFF vs baseline", "Static + dynamic ALFF vs baseline",
            "Static FC vs baseline", "Static + dynamic FC vs baseline"]
    D0 = pd.read_csv(os.path.join(a.res, "paired_deltas.csv"))
    D0 = D0[D0.analysis == "main"]
    key = {"Static ALFF vs baseline": "M1_conf+static - M0_confounds",
           "Static + dynamic ALFF vs baseline": "M2_conf+static+dynamic - M0_confounds",
           "Static FC vs baseline": "M_fc_conf+FC - M0_confounds",
           "Static + dynamic FC vs baseline": "M_dfc_conf+FC+dFC - M0_confounds"}
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    cols = {"KKI": "#4c72b0", "NYU": "#dd8452", "NeuroImage": "#55a868", "OHSU": "#c44e52", "Peking": "#8172b3"}
    for i, lab in enumerate(labs):
        sub = SD[SD.comparison == lab]
        for j, (_, r) in enumerate(sub.iterrows()):
            yy = i + 0.12 * (j - 2) - 0.1
            ax.errorbar(r.delta, yy, xerr=[[r.delta - r.lo], [r.hi - r.delta]], fmt="o", ms=3,
                        color=cols[r.site], lw=0.8, label=r.site if i == 0 else None)
        rr = D0[D0.comparison == key[lab]].iloc[0]
        lo, hi = ast.literal_eval(rr.ci_mean_site)
        ax.errorbar(rr.delta_mean_site_auc, i + 0.32, xerr=[[rr.delta_mean_site_auc - lo], [hi - rr.delta_mean_site_auc]],
                    fmt="D", ms=5, color="black", lw=1.4, label="Mean of sites" if i == 0 else None)
    ax.axvline(0, color="grey", lw=0.8)
    ax.axvspan(-DELTA, DELTA, color="grey", alpha=0.12, lw=0)
    ax.set_yticks(range(len(labs)), labs)
    ax.invert_yaxis()
    ax.set_xlabel("Change in AUC relative to age + sex + motion")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=6, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_delta_auc.png"), dpi=200)
    fig.savefig(os.path.join(a.out, "fig_delta_auc.pdf"))
    json.dump(dict(seed=SEED, n_boot=N_BOOT, margin=DELTA), open(os.path.join(a.out, "run_info.json"), "w"))
    site_level_intervals(a.out)
    print("done")



def site_level_intervals(outdir):
    """Between-site uncertainty: the per-site values treated as a sample of sites
    (t-based 95% CI for the mean and 95% prediction interval for a new site)."""
    SD = pd.read_csv(os.path.join(outdir, "site_deltas.csv"))
    W = pd.read_csv(os.path.join(outdir, "weighting.csv"))
    rows = []

    def add(v, label, kind):
        v = np.asarray(v, float)
        k, m, s = len(v), v.mean(), v.std(ddof=1)
        t = stats.t.ppf(0.975, k - 1)
        rows.append(dict(quantity=label, kind=kind, k=k, mean=m, sd_between_sites=s,
                         ci_lo=m - t * s / np.sqrt(k), ci_hi=m + t * s / np.sqrt(k),
                         pi_lo=m - t * s * np.sqrt(1 + 1 / k), pi_hi=m + t * s * np.sqrt(1 + 1 / k),
                         min=v.min(), max=v.max()))
    for lab, sub in SD.groupby("comparison", sort=False):
        add(sub.delta, lab, "dAUC, 5 sites")
        add(sub[sub.site != "NeuroImage"].delta, lab, "dAUC, 4 sites excl. NeuroImage")
    for _, r in W.iterrows():
        cols = [c for c in W.columns if c.startswith("auc_")]
        v = r[cols].to_numpy(float)
        add(v, r.model, "AUC, 5 sites")
        add(v[[c != "auc_NeuroImage" for c in cols]], r.model, "AUC, 4 sites excl. NeuroImage")
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "site_level_intervals.csv"), index=False)


if __name__ == "__main__":
    main()
