"""Numerical check: two-step (Frisch-Waugh-Lovell) cleaning equals one joint regression of the
uncleaned series on the original nuisance design plus the 18 Friston regressors, and the
partially orthogonalised alternative does not.

python -I checks/check_fwl.py <participant folder with ROISignals_seg_raw.mat and ROISignals_seg_GSR.mat>
"""
import numpy as np, os, sys
from scipy.io import loadmat
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from motion import friston18, clean24, nuisance_basis
d = sys.argv[1]
raw = loadmat(os.path.join(d, "ROISignals_seg_raw.mat"))["ROISignals"].astype(float)
s = loadmat(os.path.join(d, "ROISignals_seg_GSR.mat"))
N = np.column_stack([s["Nuisance"], s["GlobalSignal"]]).astype(float); R = s["ROISignals"].astype(float)
rp = s["Nuisance"][:, 2:8].astype(float)
A = np.column_stack([N, friston18(rp)])
joint = raw - A @ np.linalg.lstsq(A, raw, rcond=None)[0]
Q, _ = nuisance_basis(os.path.basename(os.path.normpath(d)), R)
seq = clean24(R, rp, Q)
old_E = friston18(rp); t = np.arange(len(rp)); B = np.column_stack([np.ones(len(rp)), (t - t.mean()) / t.std(), rp])
old_E = old_E - B @ np.linalg.lstsq(B, old_E, rcond=None)[0]; old = R - old_E @ np.linalg.lstsq(old_E, R, rcond=None)[0]
rel = lambda a: np.abs(a - joint).max() / np.abs(joint).max()
print("rel. max diff, new sequential vs joint:", rel(seq), " partial orthogonalisation (constant, trend, realignment only) vs joint:", rel(old))
print("partial version: residual correlation with nuisance (max |r|):", np.abs(np.corrcoef(np.column_stack([N[:, 1:], old]).T)[:N.shape[1]-1, N.shape[1]-1:]).max())
