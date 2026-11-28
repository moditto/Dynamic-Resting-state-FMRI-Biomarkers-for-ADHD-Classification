"""Motion control beyond the six realignment parameters.

1. 24-parameter model (Friston 1996). The 18 regressors beyond the 6 realignment
   parameters (temporal derivatives, squares, squared derivatives) are orthogonalised
   against the COMPLETE original nuisance design (constant, trend, 6 realignment
   parameters, WM, CSF, global signal) and regressed from the cleaned series. By the
   Frisch-Waugh-Lovell theorem this equals one regression of the uncleaned series on
   all 35 regressors (see checks/check_fwl.py). The original design is read from the
   saved Nuisance/GlobalSignal (ROISignals_seg_GSR.mat under ADHD_SUBJECTS) when
   available, and otherwise recovered exactly as the left null space of the cleaned
   230-region series, whose rank is T - 11 when T < 242 (checks/check_nuisance_basis.py).
   All four feature sets are rebuilt.
2. Censoring: for static FC, volumes with FD > 0.5 mm and the volume after are removed
   after band-pass filtering, and correlations use the retained volumes.
3. Low-motion subsample: participants with mean FD < 0.2 mm and fewer than 20% of
   volumes with FD > 0.5 mm, analysed with the main features.
Each variant: baseline and two-stage models refitted by leave-one-site-out; paired
differences from the baseline fitted in the same participants.

ADHD_SUBJECTS=<subjects dir> python -I motion.py --export export --out-root output --out output/GSR/motion
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso import run_loso, run_loso_stacked, SEED  # noqa: E402
from build_features import bandpass, features, power_fd  # noqa: E402
from features import static_fc  # noqa: E402
from bounds_cohorts_regions import load_blocks  # noqa: E402
from cvtools import site_auc  # noqa: E402
from integration_harmonisation import boot_delta  # noqa: E402


def friston18(rp):
    d = np.vstack([np.zeros((1, 6)), np.diff(rp, axis=0)])
    return np.hstack([d, rp ** 2, d ** 2])


from config import SUBJECTS as NUIS_DIR  # noqa: E402


def nuisance_basis(sid, ts):
    f = os.path.join(NUIS_DIR, sid, "ROISignals_seg_GSR.mat")
    if os.path.exists(f):
        s = loadmat(f)
        if "Nuisance" in s and "GlobalSignal" in s:
            N = np.column_stack([s["Nuisance"], s["GlobalSignal"]]).astype(float)
            return np.linalg.qr(N)[0], "saved"
    U, sv, _ = np.linalg.svd(ts, full_matrices=True)
    r = int((sv > sv[0] * 1e-8).sum())
    if ts.shape[0] - r != 11:
        raise ValueError(f"{sid}: null space has {ts.shape[0] - r} dimensions, not 11")
    return U[:, r:], "null space"


def clean24(ts, rp, Q):
    """Residual of the joint model [original nuisance, Friston 18] (FWL)."""
    E = friston18(rp)
    E = E - Q @ (Q.T @ E)
    E = E[:, E.std(0) > 1e-12]
    return ts - E @ np.linalg.lstsq(E, ts, rcond=None)[0]


def evaluate(P, F, sets, rng, tag, rows):
    y, g = P.dx.to_numpy(int), P.site.astype(str).to_numpy()
    sites = np.unique(g)
    Xc = P[["age", "sex", "mean_fd"]].to_numpy(float)
    p0, _ = run_loso(Xc, y, g)
    b_auc = site_auc(y, p0, g, sites).mean()
    for name, blocks in sets:
        Xi = np.hstack([F[b] for b in blocks]).astype(np.float64)
        pi, p1, _ = run_loso_stacked(Xc, Xi, y, g)
        d0, lo, hi, up, ub = boot_delta(y, g, p0, p1, rng)
        rows.append(dict(variant=tag, features=name, n=len(y), n_adhd=int(y.sum()), baseline_auc=b_auc,
                         imaging_alone_auc=site_auc(y, pi, g, sites).mean(),
                         combined_auc=site_auc(y, p1, g, sites).mean(), delta=d0, lo=lo, hi=hi, up95=up, up95_bonf=ub))
        print(f"{tag} | {name}: base {b_auc:.3f} alone {rows[-1]['imaging_alone_auc']:.3f} "
              f"comb {rows[-1]['combined_auc']:.3f} delta {d0:+.4f} [{lo:+.3f},{hi:+.3f}] up {up:+.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    real = os.path.join(a.out_root, "GSR")
    P = pd.read_csv(os.path.join(real, "features", "participants_qc.csv"))
    P["subject_id"] = P.subject_id.astype(str)
    m = loadmat(os.path.join(a.export, "roi_signals.mat"))
    ids = [str(np.asarray(x).ravel()[0]) for x in m["subject_id"].ravel()]
    ser = dict(zip(ids, m["roi_GSR"].ravel()))
    rps = dict(zip(ids, m["rp"].ravel()))
    sets = [("static ALFF", ["static"]), ("static + dynamic ALFF", ["static", "dynamic"]),
            ("static FC", ["fc"]), ("static + dynamic FC", ["fc", "dfc"])]
    rows = []

    # 1 + 2: rebuild features
    S, D, FC, DF, FCs, kept, src = [], [], [], [], [], [], []
    for s, tr in zip(P.subject_id, P.tr):
        ts = np.asarray(ser[s], float)
        rp = np.asarray(rps[s], float)
        Q, how = nuisance_basis(s, ts); src.append(how)
        c = clean24(ts, rp, Q)
        st, dy, fc, dfc, _, _ = features(c, tr)
        S.append(st); D.append(dy); FC.append(fc); DF.append(dfc)
        fd = power_fd(rp)
        bad = fd > 0.5
        bad = bad | np.concatenate([[False], bad[:-1]])
        fts = bandpass(c, tr)
        keep = ~bad
        FCs.append(static_fc(fts[keep]).astype(np.float32))
        kept.append(dict(subject_id=s, retained_frac=keep.mean(), retained_s=keep.sum() * tr))
    print("nuisance basis:", pd.Series(src).value_counts().to_dict(), flush=True)
    K = pd.DataFrame(kept)
    K.to_csv(os.path.join(a.out, "censoring.csv"), index=False)
    print(f"censoring: median retained {K.retained_frac.median():.3f}, min {K.retained_frac.min():.3f}, "
          f"min seconds {K.retained_s.min():.0f}", flush=True)
    F24 = {"static": np.array(S), "dynamic": np.array(D), "fc": np.array(FC), "dfc": np.array(DF)}
    evaluate(P, F24, sets, rng, "24-parameter motion model", rows)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "motion_models.csv"), index=False)
    Fs = {"fc": np.array(FCs)}
    evaluate(P, Fs, [("static FC", ["fc"])], rng, "24-parameter + censoring (FD > 0.5 mm)", rows)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "motion_models.csv"), index=False)

    # 3: low-motion subsample with the main features
    low = ((P.mean_fd < 0.2) & (P.pct_fd_gt_0p5 < 0.2)).to_numpy()
    F = load_blocks(real, P)
    Fl = {k: v[low] for k, v in F.items()}
    Pl = P[low].reset_index(drop=True)
    print("low-motion subsample:", len(Pl), Pl.groupby(["site", "dx"]).size().to_dict(), flush=True)
    evaluate(Pl, Fl, sets, rng, "low-motion subsample (mean FD < 0.2 mm)", rows)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "motion_models.csv"), index=False)
    from scipy import stats
    a_, b_ = Pl[Pl.dx == 1].mean_fd, Pl[Pl.dx == 0].mean_fd
    with open(os.path.join(a.out, "lowmotion_fd.txt"), "w") as fh:
        fh.write(f"ADHD {a_.mean():.3f} TD {b_.mean():.3f} p {stats.mannwhitneyu(a_, b_).pvalue:.3g}\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
