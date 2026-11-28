"""Verification of the complete-design 24-parameter motion model.

For every analysed participant:
  1. rank of the cleaned 230-region GSR series (tolerance: singular values above
     1e-8 times the largest), the dimension of its left null space, and the gap
     between the last retained and the first discarded singular value;
  2. where the saved nuisance design (constant, trend, 6 realignment parameters, WM,
     CSF, global signal) is available under ADHD_SUBJECTS: the largest principal angle
     between the saved design and the recovered null space (T < 242);
  3. where the uncleaned series (ROISignals_seg_raw.mat) is also available: the
     relative difference between the two-step cleaning used in motion.py and one
     joint regression of the uncleaned series on all 35 regressors (Frisch-Waugh-Lovell).

python -I checks/check_nuisance_basis.py
"""
import os, sys
import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.linalg import subspace_angles
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EXPORT, SUBJECTS, ROI_FILE, GSR  # noqa: E402
from motion import friston18, clean24, nuisance_basis  # noqa: E402

TOL = 1e-8
P = pd.read_csv(os.path.join(GSR, "features", "participants_qc.csv")); P["subject_id"] = P.subject_id.astype(str)
m = loadmat(os.path.join(EXPORT, ROI_FILE))
ids = [str(np.asarray(x).ravel()[0]) for x in m["subject_id"].ravel()]
ser = dict(zip(ids, m["roi_GSR"].ravel())); rps = dict(zip(ids, m["rp"].ravel()))
rows = []
for sid, site in zip(P.subject_id, P.site):
    R = np.asarray(ser[sid], float); T = R.shape[0]
    U, sv, _ = np.linalg.svd(R, full_matrices=True)
    r = int((sv > sv[0] * TOL).sum())
    row = dict(subject_id=sid, site=site, volumes=T, rank=r, null_dim=T - r,
               gap=float(sv[r - 1] / sv[r]) if r < len(sv) else np.inf,
               saved_design=False, max_angle_deg=np.nan, fwl_rel_diff=np.nan)
    f = os.path.join(SUBJECTS, sid, "ROISignals_seg_GSR.mat")
    if os.path.exists(f):
        s = loadmat(f)
        if "Nuisance" in s and "GlobalSignal" in s:
            N = np.column_stack([s["Nuisance"], s["GlobalSignal"]]).astype(float)
            row["saved_design"] = True
            if T - r == N.shape[1]:
                row["max_angle_deg"] = float(np.degrees(subspace_angles(N, U[:, r:]).max()))
            fr = os.path.join(SUBJECTS, sid, "ROISignals_seg_raw.mat")
            if os.path.exists(fr):
                raw = loadmat(fr)["ROISignals"].astype(float)
                rp = np.asarray(rps[sid], float)
                A = np.column_stack([N, friston18(rp)])
                joint = raw - A @ np.linalg.lstsq(A, raw, rcond=None)[0]
                Q, _ = nuisance_basis(sid, R)
                two = clean24(R, rp, Q)
                row["fwl_rel_diff"] = float(np.abs(two - joint).max() / np.abs(joint).max())
    rows.append(row)
D = pd.DataFrame(rows); D.to_csv(os.path.join(GSR, "motion", "nuisance_check.csv"), index=False)
need = D[D.volumes < 242]
print(f"participants {len(D)}; recovered from the null space (T < 242): {len(need)}; "
      f"null-space dimension 11 in {int((need.null_dim == 11).sum())} of {len(need)}; "
      f"smallest singular-value gap {need.gap.min():.2e}")
print("T >= 242 (saved design used):", len(D) - len(need), "null dims", sorted(D[D.volumes >= 242].null_dim.unique()),
      "saved design available for all:", bool(D[D.volumes >= 242].saved_design.all()))
a = need.max_angle_deg.dropna()
print(f"saved vs recovered: {len(a)} participants ({need[need.max_angle_deg.notna()].site.value_counts().to_dict()}); max angle {a.max():.2e} deg")
w = D.fwl_rel_diff.dropna()
print(f"two-step vs joint: {len(w)} participants ({D[D.fwl_rel_diff.notna()].site.value_counts().to_dict()}); max rel diff {w.max():.2e}")
