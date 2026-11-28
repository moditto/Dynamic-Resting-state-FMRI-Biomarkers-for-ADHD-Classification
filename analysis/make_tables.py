"""LaTeX table rows, macros and figures for the article, from result files only.

python -I make_tables.py --out-root output --out paper/tables --fig paper/figures
"""
import argparse
import ast
import json
import os

import numpy as np
import pandas as pd

SITES = ["KKI", "NYU", "NeuroImage", "OHSU", "Peking"]
COMPS = ["Static ALFF vs baseline", "Dynamic ALFF added to static ALFF", "Static + dynamic ALFF vs baseline",
         "Static FC vs baseline", "Dynamic FC added to static FC", "Static + dynamic FC vs baseline"]
KEY = {"M1_conf+static - M0_confounds": COMPS[0], "M2_conf+static+dynamic - M1_conf+static": COMPS[1],
       "M2_conf+static+dynamic - M0_confounds": COMPS[2], "M_fc_conf+FC - M0_confounds": COMPS[3],
       "M_dfc_conf+FC+dFC - M_fc_conf+FC": COMPS[4], "M_dfc_conf+FC+dFC - M0_confounds": COMPS[5]}
SHORT = {COMPS[0]: "Static ALFF", COMPS[1]: "Dynamic ALFF added to static", COMPS[2]: "Static + dynamic ALFF",
         COMPS[3]: "Static FC", COMPS[4]: "Dynamic FC added to static", COMPS[5]: "Static + dynamic FC"}


def f3(x):
    return f"{x:.3f}"


def sg(x):
    if abs(x) < 0.0005:
        return "0.000"
    s = f"{x:+.3f}"
    return s.replace("-", "\\textminus{}") if s.startswith("-") else s


def ci(lo, hi):
    return f"[{f3(lo)}, {f3(hi)}]".replace("-", "\\textminus{}")


def sci(lo, hi):
    return f"[{sg(lo)}, {sg(hi)}]"


def lit(x):
    return [float(v) for v in ast.literal_eval(str(x).replace("np.float64(", "").replace(")", ""))]


def write(path, lines):
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    V = a.out_root
    G, G180, NG = (os.path.join(V, x) for x in ("GSR", "GSR_180s", "noGSR"))
    PH, TA, EX = os.path.join(G, "posthoc"), os.path.join(G, "bounds"), os.path.join(G, "extended")
    P = pd.read_csv(os.path.join(G, "features", "participants_qc.csv"))
    macros = {}

    # ---- sample ----------------------------------------------------------------------
    t = []
    for s, g in P.groupby("site"):
        for dx, lab in ((0, "TD"), (1, "ADHD")):
            d = g[g.dx == dx]
            t.append(f"{s if dx == 0 else ''} & {lab} & {len(d)} & {d.age.mean():.1f} $\\pm$ {d.age.std():.1f} & "
                     f"{100 * (d.sex == 0).mean():.0f} & {d.mean_fd.mean():.3f} $\\pm$ {d.mean_fd.std():.3f} & "
                     f"{g.tr.iloc[0]:.2f} & {int(g.n_volumes.median())} \\\\")
        t.append("\\addlinespace")
    for dx, lab in ((0, "TD"), (1, "ADHD")):
        d = P[P.dx == dx]
        t.append(f"{'Total' if dx == 0 else ''} & {lab} & {len(d)} & {d.age.mean():.1f} $\\pm$ {d.age.std():.1f} & "
                 f"{100 * (d.sex == 0).mean():.0f} & {d.mean_fd.mean():.3f} $\\pm$ {d.mean_fd.std():.3f} & -- & -- \\\\")
    write(os.path.join(a.out, "tab_sample_rows.tex"), t)

    # ---- main table: three analyses side by side --------------------------------------
    S = {k: pd.read_csv(os.path.join(d, "results", "summary.csv")).query("analysis == 'main'").set_index("model")
         for k, d in (("full", G), ("180", G180), ("nogsr", NG))}
    DY = {k: json.load(open(os.path.join(d, "results", "conf_dynamic.json")))
          for k, d in (("full", G), ("180", G180), ("nogsr", NG))}
    lab = [("M0_confounds", "Age + sex + motion"), ("M1_conf+static", "\\quad + static ALFF"),
           ("DYN", "\\quad + dynamic ALFF"), ("M2_conf+static+dynamic", "\\quad + static and dynamic ALFF"),
           ("M_fc_conf+FC", "\\quad + static FC"), ("M_dfc_conf+FC+dFC", "\\quad + static and dynamic FC")]
    nfeat = {"M0_confounds": 3, "M1_conf+static": 463, "DYN": 923, "M2_conf+static+dynamic": 1383,
             "M_fc_conf+FC": 26338, "M_dfc_conf+FC+dFC": 52673, "I_static": 460, "I_dynamic": 920,
             "I_static+dynamic": 1380, "I_fc": 26335, "I_fc+dfc": 52670}
    t = ["\\multicolumn{5}{l}{\\textit{Baseline and baseline plus imaging}} \\\\"]

    def cell(k, m):
        if m == "DYN":
            return f"{f3(DY[k]['auc'])} {ci(*DY[k]['ci'])}"
        r = S[k].loc[m]
        return f"{f3(r.mean_site_auc)} {ci(*lit(r.ci))}"
    for m, l in lab:
        t.append(f"{l} & {nfeat[m]:,} & {cell('full', m)} & {cell('180', m)} & {cell('nogsr', m)} \\\\")
    t.append("\\addlinespace\\multicolumn{5}{l}{\\textit{Imaging features alone}} \\\\")
    for m, l in [("I_static", "Static ALFF"), ("I_dynamic", "Dynamic ALFF"), ("I_static+dynamic", "Static and dynamic ALFF"),
                 ("I_fc", "Static FC"), ("I_fc+dfc", "Static and dynamic FC")]:
        t.append(f"{l} & {nfeat[m]:,} & {cell('full', m)} & {cell('180', m)} & {cell('nogsr', m)} \\\\")
    write(os.path.join(a.out, "tab_main_rows.tex"), t)
    for k in S:
        macros[f"base{k}"] = f3(S[k].loc["M0_confounds"].mean_site_auc)
        macros[f"baseci{k}"] = ci(*lit(S[k].loc["M0_confounds"].ci))

    # ---- sensitivity: without FD and male only (full scan, GSR) ------------------------
    SS = pd.read_csv(os.path.join(G, "results", "summary.csv")).set_index(["analysis", "model"])
    t = []
    for an, lab0, base in [("main_nofd", "Without FD", "Age + sex"), ("male_only", "Male only", "Age + motion")]:
        first = True
        for m, l in [("M0_confounds", base), ("M1_conf+static", "\\quad + static ALFF"),
                     ("M2_conf+static+dynamic", "\\quad + static and dynamic ALFF"), ("M_fc_conf+FC", "\\quad + static FC"),
                     ("M_dfc_conf+FC+dFC", "\\quad + static and dynamic FC")] + ([("I_static", "Static ALFF alone"),
                     ("I_static+dynamic", "Static and dynamic ALFF alone"), ("I_fc", "Static FC alone"),
                     ("I_fc+dfc", "Static and dynamic FC alone")] if an == "male_only" else []):
            r = SS.loc[(an, m)]
            t.append(f"{lab0 if first else ''} & {l} & {f3(r.mean_site_auc)} {ci(*lit(r.ci))} \\\\")
            first = False
        t.append("\\addlinespace")
        macros[f"sens{an.replace('_', '')}base"] = f3(SS.loc[(an, "M0_confounds")].mean_site_auc)
    write(os.path.join(a.out, "tabS_sens_rows.tex"), t[:-1])

    # ---- deltas table: Δ [95% CI] per analysis ---------------------------------------
    D = {k: pd.read_csv(os.path.join(d, "results", "paired_deltas.csv")) for k, d in (("full", G), ("180", G180), ("nogsr", NG))}
    t = []
    for comp in COMPS:
        row = [comp]
        for k, an in [("full", "main"), ("180", "main"), ("nogsr", "main"), ("full", "main_nofd"), ("full", "male_only")]:
            d = D[k][D[k].analysis == an]
            r = d[d.comparison.map(KEY) == comp].iloc[0]
            row.append(f"{sg(r.delta_mean_site_auc)} {sci(*lit(r.ci_mean_site))}")
        t.append(" & ".join(row) + " \\\\")
    write(os.path.join(a.out, "tab_delta_rows.tex"), t)

    # ---- non-superiority: one-sided and Bonferroni upper bounds ------------------------
    M = pd.read_csv(os.path.join(TA, "margin_sensitivity.csv"))
    t = []
    for comp in COMPS:
        row = [SHORT[comp]]
        for an in ["main", "first 180 s", "no GSR", "excl. NeuroImage", "male only (5 sites)"]:
            r = M[(M.analysis == an) & (M.comparison == comp)].iloc[0]
            u, ub = r.upper95, r.upper95_bonferroni
            mk = "" if u < 0.02 else "$^{\\dagger}$"
            mkb = "" if ub < 0.02 else "$^{\\dagger}$"
            row.append(f"{sg(u)}{mk} / {sg(ub)}{mkb}")
        t.append(" & ".join(row) + " \\\\")
    write(os.path.join(a.out, "tab_nonsup_rows.tex"), t)
    for an, k in [("main", "full"), ("first 180 s", "180"), ("no GSR", "nogsr"), ("male only (5 sites)", "male"), ("excl. NeuroImage", "exni")]:
        sub = M[M.analysis == an]
        macros[f"maxup{k}"] = sg(sub.upper95.max())
        macros[f"maxupb{k}"] = sg(sub.upper95_bonferroni.max())
        macros[f"npass{k}"] = str(int((sub.upper95 < 0.02).sum()))
        macros[f"npassb{k}"] = str(int((sub.upper95_bonferroni < 0.02).sum()))
        macros[f"maxpgt{k}"] = f"{100 * sub.p_gain_gt_0p02.max():.1f}"

    # ---- new site / new cohort (robust estimators) ---------------------------------------
    NR = pd.read_csv(os.path.join(TA, "newsite_robust.csv"))
    t = []
    for comp in COMPS:
        row = [SHORT[comp]]
        for data, units in [("full scan", "5 sites (Peking merged)"), ("full scan", "7 cohorts"), ("first 180 s", "7 cohorts")]:
            r = NR[(NR.data == data) & (NR.units == units) & (NR.comparison == comp)].iloc[0]
            row += [sci(r.hksj_pi_lo, r.hksj_pi_hi), sci(r["bayes0.05_pi_lo"], r["bayes0.05_pi_hi"]),
                    f"{100 * r['bayes0.05_p_gt_0p02']:.0f}"]
        t.append(" & ".join(row) + " \\\\")
    write(os.path.join(a.out, "tab_newsite_rows.tex"), t)
    macros["bayesupmax"] = sg(NR["bayes0.05_up95"].max())
    macros["bayespmax"] = f"{100 * NR['bayes0.05_p_gt_0p02'].max():.0f}"
    RE = {k: pd.read_csv(os.path.join(TA, f"cohort7_random_effects_{k}.csv")).set_index("comparison") for k in ("full", "180s")}

    # ---- alternative explanations: integration, motion, harmonisation ---------------------
    R4 = os.path.join(G, "integration", "models.csv")
    MO = os.path.join(G, "motion", "motion_models.csv")
    R4h = os.path.join(G, "harmonisation", "models.csv")
    if os.path.exists(R4) and os.path.exists(MO):
        A4 = pd.concat([pd.read_csv(f) for f in (R4, R4h) if os.path.exists(f)], ignore_index=True)
        AM = pd.read_csv(MO)
        FS = ["static ALFF", "static + dynamic ALFF", "static FC", "static + dynamic FC"]
        t = []
        def cellx(d):
            return f"{sg(d.delta)} {sci(d.lo, d.hi)}" if d is not None else "--"
        def pick(D, col, val, f):
            q = D[(D[col] == val) & (D.features == f)]
            return q.iloc[0] if len(q) else None
        groups = [("\\textit{Integration}", [("One-stage, baseline unpenalised", A4, "method", "joint (confounds unpenalised)"),
                                             ("One-stage + imaging $\\times$ sex", A4, "method", "joint + imaging x sex")]),
                  ("\\textit{Harmonisation}", [("Within-site standardisation", A4, "method", "within-site standardisation"),
                                               ("ComBat", A4, "method", "ComBat (held-out site from own unlabelled data)")]),
                  ("\\textit{Motion}", [("24-parameter motion model", AM, "variant", "24-parameter motion model"),
                                        ("24-parameter + censoring", AM, "variant", "24-parameter + censoring (FD > 0.5 mm)"),
                                        ("Low-motion subsample", AM, "variant", "low-motion subsample (mean FD < 0.2 mm)")])]
        allup = []
        for gl, items in groups:
            t.append(f"\\multicolumn{{5}}{{l}}{{{gl}}} \\\\")
            for lab_, D_, col, val in items:
                cells = []
                for f in FS:
                    d = pick(D_, col, val, f)
                    cells.append(cellx(d))
                    if d is not None:
                        allup.append(d.up95)
                t.append(f"\\quad {lab_} & " + " & ".join(cells) + " \\\\")
            t.append("\\addlinespace")
        write(os.path.join(a.out, "tab_alt_rows.tex"), t[:-1])
        macros["altmaxup"] = sg(max(allup))
        macros["altn"] = str(len(allup))

    # ---- regions ---------------------------------------------------------------------------
    R = pd.read_csv(os.path.join(TA, "regions_deltas.csv"))
    t = []
    for comp in COMPS:
        row = [SHORT[comp]]
        for an in ["cortex (Schaefer 200)", "subcortex + cerebellum (30)"]:
            r = R[(R.analysis == an) & (R.comparison == comp)].iloc[0]
            row.append(f"{sg(r.delta)} {sci(r.lo, r.hi)}; {sg(r.up95)}")
        t.append(" & ".join(row) + " \\\\")
    for an, l in [("cortex (Schaefer 200)", "cortex"), ("subcortex + cerebellum (30)", "sub")]:
        r = R[R.analysis == an].iloc[0]
        macros[f"reg{l}static"] = f3(r.alone_static)
        macros[f"reg{l}fc"] = f3(r.alone_fc)
        macros[f"reg{l}maxup"] = sg(R[R.analysis == an].up95.max())
    write(os.path.join(a.out, "tab_regions_rows.tex"), t)

    # ---- inflation ---------------------------------------------------------------------------
    I = pd.read_csv(os.path.join(TA, "inflation.csv"))
    t = []
    for data in ["full scan", "first 180 s"]:
        first = True
        for _, r in I[I.data == data].iterrows():
            r2 = max(r.duration_r2, 0.0)
            t.append(f"{'Full scan' if data == 'full scan' and first else ('First 180 s' if first else '')} & {r.features[0].upper() + r.features[1:]} & "
                     f"{f3(r.pooled_cv_auc)} & {f3(r.loso_mean_site_auc)} & {sg(r.inflation)} & {f3(r.site_identification_auc)} & {r2:.2f} \\\\")
            first = False
        t.append("\\addlinespace")
    write(os.path.join(a.out, "tab_inflation_rows.tex"), t[:-1])

    # ---- regularisation ---------------------------------------------------------------------
    RG = pd.read_csv(os.path.join(TA, "regularisation.csv"))
    t = []
    for _, r in RG.iterrows():
        t.append(f"{r.features[0].upper() + r.features[1:]} & {r.model} & {f3(r.mean_site_auc)} & {int(r.n_edge)} of 5 & "
                 f"{'yes' if r.all_converged else 'no'} \\\\")
    fw = os.path.join(TA, "regularisation_fcdfc_wide.csv")
    if os.path.exists(fw):
        Wd = pd.read_csv(fw)
        t.append(f"Static + dynamic FC & L2, wide grid ($10^{{-10}}$--$10^{{4}}$) & {f3(Wd.mean_site_auc.iloc[0])} & "
                 f"{int(Wd.at_edge.sum())} of 5$^{{*}}$ & {'yes' if Wd.converged.all() else 'no'} \\\\")
    write(os.path.join(a.out, "tabS_reg_rows.tex"), t)

    # ---- sex check, adjusted associations -------------------------------------------------------
    X = pd.read_csv(os.path.join(G, "results", "sex_check.csv"))
    FN = {"static": "Static ALFF, fALFF", "dynamic": "Dynamic ALFF, fALFF", "fc": "Static FC", "dfc": "Dynamic FC"}
    t = [f"{FN[r.features]} & {r.n_features:,} & {f3(r.mean_site_auc)} {ci(*lit(r.ci))} & {f3(r.mean_site_bal_acc)} \\\\"
         for _, r in X.iterrows()]
    write(os.path.join(a.out, "tab_sex_rows.tex"), t)
    macros["sexfc"] = f3(X.set_index("features").loc["fc"].mean_site_auc)
    macros["sexfcci"] = ci(*lit(X.set_index("features").loc["fc"].ci))
    A = pd.read_csv(os.path.join(PH, "adjusted_score_association.csv"))
    IN = {"I_static": "Static ALFF", "I_dynamic": "Dynamic ALFF", "I_static+dynamic": "Static + dynamic ALFF",
          "I_fc": "Static FC", "I_fc+dfc": "Static + dynamic FC"}
    t = []
    for m, l in IN.items():
        row = [l]
        for sub in ["all", "male", "female"]:
            r = A[(A.imaging == m) & (A.subset == sub)].iloc[0]
            row.append(f"{r.OR_per_SD:.2f} [{r.OR_lo:.2f}, {r.OR_hi:.2f}]; {r.p:.2f}")
        t.append(" & ".join(row) + " \\\\")
    write(os.path.join(a.out, "tab_adjusted_rows.tex"), t)
    for sub in ["all", "male", "female"]:
        d = A[A.subset == sub]
        macros[f"or{sub}"] = f"{d.OR_per_SD.min():.2f}--{d.OR_per_SD.max():.2f}"
        macros[f"pmin{sub}"] = f"{d.p.min():.2f}"
        macros[f"n{sub}"] = str(int(d.n.iloc[0]))
        macros[f"nadhd{sub}"] = str(int(d.n_adhd.iloc[0]))

    # ---- supplementary: exclusions, site deltas, site-level, ablation, thresholds, C ---------------
    E = pd.read_csv(os.path.join(PH, "included_vs_excluded_by_site.csv"))
    st = {"included": "Included", "excluded: motion": "Excluded: motion"}
    t = []
    for s, g in E.groupby("site"):
        first = True
        for key in ["included", "excluded: motion"]:
            r = g[g.status == key]
            if not len(r):
                continue
            r = r.iloc[0]
            t.append(f"{s if first else ''} & {st[key]} & {int(r.n)} & {int(r.adhd)} & {int(r.female)} & {r.age:.1f} & {r.mean_fd:.3f} \\\\")
            first = False
    write(os.path.join(a.out, "tabS_exclusion_rows.tex"), t)
    SD = pd.read_csv(os.path.join(PH, "site_deltas.csv"))
    t = []
    for c in COMPS:
        row = [SHORT[c]]
        for s in SITES:
            r = SD[(SD.comparison == c) & (SD.site == s)].iloc[0]
            row.append(f"{sg(r.delta)} {sci(r.lo, r.hi)}")
        t.append(" & ".join(row) + " \\\\")
    write(os.path.join(a.out, "tabS_sitedelta_rows.tex"), t)
    macros["maxsitegain"] = sg(SD.delta.max())
    B = pd.read_csv(os.path.join(PH, "baseline_ablation.csv"))
    nm = {"age": "Age", "sex": "Sex", "FD": "FD", "age+sex": "Age + sex", "age+FD": "Age + FD",
          "sex+FD": "Sex + FD", "age+sex+FD": "Age + sex + FD"}
    t = [f"{nm[r.baseline]} & {f3(r.mean_site_auc)} & " + " & ".join(f3(r[f'auc_{s}']) for s in SITES) + " \\\\"
         for _, r in B.iterrows()]
    write(os.path.join(a.out, "tabS_ablation_rows.tex"), t)
    for _, r in B.iterrows():
        macros["abl" + r.baseline.replace("+", "")] = f3(r.mean_site_auc)
    T = pd.read_csv(os.path.join(PH, "thresholds.csv"))
    ml = dict(lab)
    t = [f"{ml[r.model].replace(chr(92) + 'quad ', '')} & {f3(r.bal_acc_0p5)} & {f3(r.bal_acc_youden_other_sites)} & "
         f"{f3(r.bal_acc_prevalence_matched)} \\\\" for _, r in T.iterrows()]
    write(os.path.join(a.out, "tabS_threshold_rows.tex"), t)
    W = pd.read_csv(os.path.join(PH, "weighting.csv")).set_index("model")
    t = []
    for m, l in [("M0_confounds", "Age + sex + motion"), ("M1_conf+static", "\\quad + static ALFF"),
                 ("M2_conf+static+dynamic", "\\quad + static and dynamic ALFF"), ("M_fc_conf+FC", "\\quad + static FC"),
                 ("M_dfc_conf+FC+dFC", "\\quad + static and dynamic FC")]:
        r = W.loc[m]
        t.append(f"{l} & " + " & ".join(f3(r[f'auc_{s}']) for s in SITES) + f" & {f3(r.weighted_auc)} & {f3(r.pooled_auc)} \\\\")
    write(os.path.join(a.out, "tabS_siteauc_rows.tex"), t)
    for s in SITES:
        macros[f"baseauc{s}"] = f3(W.loc["M0_confounds"][f"auc_{s}"])
    macros["baseweighted"] = f3(W.loc["M0_confounds"].weighted_auc)
    macros["basepooled"] = f3(W.loc["M0_confounds"].pooled_auc)

    # ---- extended (when finished) -------------------------------------------------------------
    def rows_from(file, names):
        d = pd.read_csv(os.path.join(EX, file)).set_index("model")
        out = []
        for key, label in names:
            al, pl = d.loc[f"alone: {key}"], d.loc[f"+ {key}"]
            out.append(f"{label} & {f3(al.mean_site_auc)} {ci(al.lo, al.hi)} & {f3(pl.mean_site_auc)} & "
                       f"{sg(pl.delta)} {sci(pl.d_lo, pl.d_hi)} & {sg(pl.d_up95)} \\\\")
        return out
    have = {f: os.path.exists(os.path.join(EX, f)) for f in ("classifiers_summary.csv", "repr_summary.csv", "nested_summary.csv",
                                                              "windows_summary.csv", "female_summary.csv")}
    t = []
    if have["classifiers_summary.csv"]:
        t += ["\\multicolumn{5}{l}{\\textit{Other classifiers}} \\\\"]
        t += rows_from("classifiers_summary.csv", [
            ("static + dynamic ALFF, linear SVM", "Static + dynamic ALFF, linear SVM"),
            ("static + dynamic ALFF, gradient boosting", "Static + dynamic ALFF, gradient boosting"),
            ("network FC, gradient boosting", "Network FC, gradient boosting"),
            ("static FC, linear SVM", "Static FC, linear SVM"),
            ("static FC, PCA + logistic", "Static FC, PCA + logistic regression")])
    if have["repr_summary.csv"]:
        t += ["\\addlinespace\\multicolumn{5}{l}{\\textit{Other representations (logistic regression)}} \\\\"]
        t += rows_from("repr_summary.csv", [
            ("tangent-space FC", "Tangent-space FC"), ("network FC", "Network FC"),
            ("network dynamic FC (SD)", "Network dynamic FC (SD)"),
            ("connectivity states (k=4)", "Connectivity states ($k = 4$)")])
    if have["nested_summary.csv"]:
        t += ["\\addlinespace\\multicolumn{5}{l}{\\textit{Main feature sets, fully nested tuning}} \\\\"]
        t += rows_from("nested_summary.csv", [
            ("static ALFF", "Static ALFF"), ("dynamic ALFF", "Dynamic ALFF"),
            ("static + dynamic ALFF", "Static + dynamic ALFF"), ("static FC", "Static FC"),
            ("static + dynamic FC", "Static + dynamic FC")])
    if t:
        write(os.path.join(a.out, "tab_extended_rows.tex"), t)
        ups = []
        for f in ("classifiers_summary.csv", "repr_summary.csv", "nested_summary.csv"):
            if have[f]:
                d = pd.read_csv(os.path.join(EX, f))
                ups += list(d[d.model.str.startswith("+ ")].d_up95)
        macros["extmaxup"] = sg(max(ups))
        macros["extn"] = str(len(ups))
    if have["windows_summary.csv"]:
        d = pd.read_csv(os.path.join(EX, "windows_summary.csv")).set_index("model")
        t = []
        for cfg, label in [("60-s windows, 1-TR step", "60 s, 1-TR step"), ("150-s windows, 1-TR step", "150 s, 1-TR step"),
                           ("100-s windows, 50-s step", "100 s, 50-s step"),
                           ("100-s windows, first 180 s only", "100 s, first 180 s")]:
            a1, p1 = d.loc[f"alone: static + dynamic ALFF [{cfg}]"], d.loc[f"+ static + dynamic ALFF [{cfg}]"]
            a2, p2 = d.loc[f"alone: dynamic FC [{cfg}]"], d.loc[f"+ dynamic FC [{cfg}]"]
            t.append(f"{label} & {f3(a1.mean_site_auc)} & {sg(p1.delta)} {sci(p1.d_lo, p1.d_hi)} & "
                     f"{f3(a2.mean_site_auc)} & {sg(p2.delta)} {sci(p2.d_lo, p2.d_hi)} \\\\")
        write(os.path.join(a.out, "tab_windows_rows.tex"), t)
    if have["female_summary.csv"]:
        F = pd.read_csv(os.path.join(EX, "female_summary.csv")).set_index("model")
        t = []
        for m, l in [("baseline", "Age + motion"), ("+ static ALFF", "\\quad + static ALFF"),
                     ("+ static + dynamic ALFF", "\\quad + static and dynamic ALFF"), ("+ static FC", "\\quad + static FC"),
                     ("alone: static ALFF", "Static ALFF alone"), ("alone: static + dynamic ALFF", "Static and dynamic ALFF alone"),
                     ("alone: static FC", "Static FC alone")]:
            r = F.loc[m]
            dl = f"{sg(r.delta)} {sci(r.d_lo, r.d_hi)}" if not np.isnan(r.get("delta", np.nan)) else "--"
            t.append(f"{l} & {f3(r.mean_site_auc)} {ci(r.lo, r.hi)} & {dl} \\\\")
        write(os.path.join(a.out, "tab_female_rows.tex"), t)

    # ---- duration -------------------------------------------------------------------------------
    DU = pd.read_csv(os.path.join(G, "duration_dynamic.csv"))
    for _, r in DU.iterrows():
        k = ("full" if r.data == "GSR" else "short") + ("dalff" if r.measure.startswith("dALFF") else "dfc")
        macros[f"rho{k}"] = f"{r.rho:.2f}"
        if r.data == "GSR":
            macros[f"rhokki{k}"] = f"{r.rho_KKI:.2f}"

    # ---- macros ------------------------------------------------------------------------------------
    with open(os.path.join(a.out, "macros.tex"), "w") as fh:
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\V{k.replace('_', '')}}}{{{v}}}\n")

    # ---- figures ----------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.fig, exist_ok=True)
    LBL = {"M0_confounds": "Age + sex + motion", "M1_conf+static": "+ static ALFF",
           "M2_conf+static+dynamic": "+ static and dynamic ALFF", "M_fc_conf+FC": "+ static FC",
           "M_dfc_conf+FC+dFC": "+ static and dynamic FC"}
    ps = pd.read_csv(os.path.join(G, "results", "per_site_metrics.csv"))
    m = ps[ps.analysis == "main"]
    cols = ["#7a7a7a", "#2b6cb0", "#c05621", "#2f855a", "#6b46c1"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    w = 0.8 / len(LBL)
    for i, (mod, col) in enumerate(zip(LBL, cols)):
        vals = [m[(m.model == mod) & (m.site == s)].auc.iloc[0] for s in SITES]
        ax.bar(np.arange(len(SITES)) + (i - 2) * w, vals, w, label=LBL[mod], color=col)
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(SITES)), [f"{s}\n(n={int(m[m.site == s].n.iloc[0])})" for s in SITES])
    ax.set_ylabel("AUC on held-out site")
    ax.set_ylim(0.3, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "fig2_site_auc.pdf"))
    plt.close(fig)

    # Figure 3: mean gain with 95% CI and one-sided bound in three analyses + RE prediction interval
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    labs = COMPS
    spec = [("Full scan", "main", "#2b6cb0", -0.24), ("First 180 s", "first 180 s", "#c05621", -0.08),
            ("Without GSR", "no GSR", "#2f855a", 0.08)]
    Dd = {"main": D["full"][D["full"].analysis == "main"], "first 180 s": D["180"][D["180"].analysis == "main"],
          "no GSR": D["nogsr"][D["nogsr"].analysis == "main"]}
    for name, an, col, off in spec:
        for i, comp in enumerate(labs):
            r = Dd[an][Dd[an].comparison.map(KEY) == comp].iloc[0]
            lo, hi = lit(r.ci_mean_site)
            ax.errorbar(r.delta_mean_site_auc, i + off, xerr=[[r.delta_mean_site_auc - lo], [hi - r.delta_mean_site_auc]],
                        fmt="o", ms=4, color=col, lw=1.1, label=name if i == 0 else None)
    for i, comp in enumerate(labs):
        r = NR[(NR.data == "full scan") & (NR.units == "7 cohorts") & (NR.comparison == comp)].iloc[0]
        mid = r.reml_mu
        ax.errorbar(mid, i + 0.24, xerr=[[mid - r["bayes0.05_pi_lo"]], [r["bayes0.05_pi_hi"] - mid]], fmt="D", ms=4,
                    color="black", lw=1.1, label="New cohort, 95% Bayesian predictive interval" if i == 0 else None)
    ax.axvline(0, color="grey", lw=0.8)
    ax.axvline(0.02, color="grey", lw=0.8, ls=":")
    ax.axvspan(-0.02, 0.02, color="grey", alpha=0.10, lw=0)
    ax.set_yticks(range(len(labs)), [SHORT[c] for c in labs])
    ax.invert_yaxis()
    ax.set_xlabel("Paired change in mean held-out-site AUC (model minus its comparison model)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "fig3_delta_auc.pdf"))
    plt.close(fig)
    print("written:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
