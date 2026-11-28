"""Check that rowspace_lr gives the same decision function as L2 logistic regression on all
features (static FC, train on four sites, predict NYU) at several C.

python -I checks/check_rowspace_lr.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bounds_cohorts_regions import load_blocks
from rowspace_lr import _reduce, _lr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from config import GSR as real  # noqa: E402
P = pd.read_csv(os.path.join(real, "features", "participants_qc.csv")); P["subject_id"] = P.subject_id.astype(str)
F = load_blocks(real, P); y, g = P.dx.to_numpy(int), P.site.astype(str).to_numpy()
X = F["fc"].astype(float); te = g == "NYU"; tr = ~te
for C in [1e-4, 1e-1, 10.0]:
    full = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=20000, tol=1e-8)).fit(X[tr], y[tr]).decision_function(X[te])
    R, (Rt,) = _reduce(X[tr], [X[te]]); fast = _lr(C).set_params(tol=1e-10, max_iter=20000).fit(R, y[tr]).decision_function(Rt)
    print(C, "max rel diff", np.abs(full - fast).max() / np.abs(full).max(), "r", np.corrcoef(full, fast)[0, 1], flush=True)
