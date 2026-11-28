"""Features from the preprocessed 230-region series.

python -I build_features.py --export <export dir> --out <output root>

Input: roi_signals.mat (230-region series, unfiltered, nuisance-regressed with and
without global signal regression; realignment parameters; TR) and
participants_export.csv, both written by preprocessing/export_roi_signals.m.

Steps
  1. Motion from the realignment parameters: Power framewise displacement (rotations
     on a 50-mm sphere), maximum absolute translation and rotation. Exclusion rule:
     maximum translation > 3 mm or rotation > 3 degrees.
  2. Coverage check: any region with zero variance or non-finite values excludes the
     participant.
  3. For each variant (GSR, noGSR) and each duration (full scan, first 180 s):
       static   mALFF and fALFF per region (unfiltered series)      2 x 230
       dynamic  mean and SD across 100-s windows of dALFF, dfALFF   4 x 230
       fc       Fisher-z correlation, band-passed 0.01-0.10 Hz      26,335 edges
       dfc      SD across 100-s windows (1-TR step) of Fisher-z     26,335 edges
Output: <out>/<variant>[_180s]/features/{participants_qc.csv, static.csv,
dynamic.csv, fc.npz, dfc.npz, feature_qc.csv}, plus motion.csv and exclusions.csv
in <out>.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import alff_falff, dynamic_alff, static_fc  # noqa: E402

N_ROI = 230
WINDOW_S = 100.0


def bandpass(ts, tr, low=0.01, high=0.10):
    sos = butter(2, [low, high], btype="band", fs=1.0 / tr, output="sos")
    x = ts - ts.mean(0)
    return sosfiltfilt(sos, x, axis=0)


def dfc_sd(ts, tr, window_s=WINDOW_S):
    win = int(round(window_s / tr))
    n, r = ts.shape
    iu = np.triu_indices(r, 1)
    acc = np.zeros(len(iu[0]))
    acc2 = np.zeros(len(iu[0]))
    k = 0
    for s in range(0, n - win + 1):
        c = np.corrcoef(ts[s:s + win], rowvar=False)[iu]
        z = np.arctanh(np.clip(c, -0.999999, 0.999999))
        acc += z
        acc2 += z * z
        k += 1
    var = (acc2 - acc * acc / k) / (k - 1)
    return np.sqrt(np.maximum(var, 0)).astype(np.float32), k


def power_fd(rp, radius=50.0):
    d = np.abs(np.diff(rp, axis=0))
    d[:, 3:] *= radius
    return np.concatenate([[0.0], d.sum(1)])


def features(ts, tr):
    m, f = alff_falff(ts, tr)
    dyn, nwin = dynamic_alff(ts, tr, window_s=WINDOW_S, with_falff=True)
    fts = bandpass(ts, tr)
    fc = static_fc(fts).astype(np.float32)
    dfc, _ = dfc_sd(fts, tr)
    return np.concatenate([m, f]), dyn, fc, dfc, nwin, float(np.median(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = loadmat(os.path.join(a.export, "roi_signals.mat"))
    ids = [str(np.asarray(x).ravel()[0]) for x in m["subject_id"].ravel()]
    ser = {"noGSR": dict(zip(ids, m["roi_noGSR"].ravel())), "GSR": dict(zip(ids, m["roi_GSR"].ravel()))}
    rps = dict(zip(ids, m["rp"].ravel()))
    trs = dict(zip(ids, np.asarray(m["TR"], float).ravel()))

    P0 = pd.read_csv(os.path.join(a.export, "participants_export.csv"))
    P = pd.DataFrame(dict(subject_id=P0.subject.astype(str), cohort=P0.cohort, site=P0.site,
                          dx=P0.diagnosis.astype(int), age=P0.age.astype(float),
                          sex=(P0.sex.astype(str).str.upper() == "M").astype(int),
                          norm_mode=P0.normMode))
    assert set(P.subject_id) == set(ids), "participants and series differ"
    P["tr"] = [trs[s] for s in P.subject_id]
    P["n_volumes"] = [np.asarray(ser["noGSR"][s]).shape[0] for s in P.subject_id]
    mo = []
    for s in P.subject_id:
        rp = np.asarray(rps[s], float)
        fd = power_fd(rp)
        mo.append(dict(mean_fd=fd.mean(), max_trans_mm=np.abs(rp[:, :3]).max(),
                       max_rot_deg=np.degrees(np.abs(rp[:, 3:]).max()), pct_fd_gt_0p5=float((fd > 0.5).mean())))
    P = pd.concat([P, pd.DataFrame(mo)], axis=1)
    P["excluded_motion"] = ((P.max_trans_mm > 3) | (P.max_rot_deg > 3)).astype(int)
    flat = []
    for s in P.subject_id:
        t = np.asarray(ser["noGSR"][s], float)
        flat.append(int(((t.std(0) == 0) | ~np.isfinite(t).all(0)).sum()))
    P["n_flat_rois"] = flat
    os.makedirs(a.out, exist_ok=True)
    P.to_csv(os.path.join(a.out, "motion.csv"), index=False)
    keep = (P.excluded_motion == 0) & (P.n_flat_rois == 0)
    P[~keep].to_csv(os.path.join(a.out, "exclusions.csv"), index=False)
    K = P[keep].reset_index(drop=True)
    print(f"{len(P)} preprocessed; motion exclusions {int(P.excluded_motion.sum())}; "
          f"coverage exclusions {int((P.n_flat_rois > 0).sum())}; analysed {len(K)}", flush=True)
    print(K.groupby(["site", "dx"]).size().unstack(), flush=True)

    for variant in ("GSR", "noGSR"):
        for dur in (None, 180.0):
            tag = variant + ("" if dur is None else "_180s")
            od = os.path.join(a.out, tag, "features")
            os.makedirs(od, exist_ok=True)
            S, D, FC, DF, Q = [], [], [], [], []
            for i, (s, tr) in enumerate(zip(K.subject_id, K.tr)):
                ts = np.asarray(ser[variant][s], float)
                if ts.shape[1] != N_ROI:
                    raise SystemExit(f"{s}: {ts.shape[1]} regions")
                if dur is not None:
                    ts = ts[: int(round(dur / tr))]
                st, dy, fc, dfc, nwin, mf = features(ts, tr)
                S.append([s, *st]); D.append([s, *dy]); FC.append(fc); DF.append(dfc)
                Q.append(dict(subject_id=s, n_volumes=ts.shape[0], scan_s=ts.shape[0] * tr, n_windows=nwin,
                              median_falff=mf))
                if (i + 1) % 100 == 0:
                    print(f"  {tag}: {i + 1}/{len(K)}", flush=True)
            Kq = K.copy()
            Kq["n_volumes"] = [q["n_volumes"] for q in Q]
            Kq.to_csv(os.path.join(od, "participants_qc.csv"), index=False)
            pd.DataFrame(Q).to_csv(os.path.join(od, "feature_qc.csv"), index=False)
            pd.DataFrame(S).to_csv(os.path.join(od, "static.csv"), index=False)
            pd.DataFrame(D).to_csv(os.path.join(od, "dynamic.csv"), index=False)
            np.savez_compressed(os.path.join(od, "fc.npz"), ids=np.array(K.subject_id), X=np.array(FC, np.float32))
            np.savez_compressed(os.path.join(od, "dfc.npz"), ids=np.array(K.subject_id), X=np.array(DF, np.float32))
            print(f"wrote {tag} (median fALFF {np.median([q['median_falff'] for q in Q]):.3f})", flush=True)


if __name__ == "__main__":
    main()
