"""Pooled five-fold cross-validated AUC for diagnosis before and after harmonisation.

Harmonisation here is fitted once on all participants (no diagnostic labels), as a
description of how much of the pooled-CV advantage depends on site. The site-ID
column of this script is biased below 0.5 by centring; the inductive site-ID analysis
reported in the article is site_identification.py.

python -I harmonisation_pooled.py
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from integration_harmonisation import within_site_z, combat_fold, load_blocks, SETS
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from config import GSR as real  # noqa: E402
P = pd.read_csv(os.path.join(real, "features", "participants_qc.csv")); P["subject_id"] = P.subject_id.astype(str)
F = load_blocks(real, P); g = P.site.astype(str).to_numpy(); y = P.dx.to_numpy(int)
cov = P[["age", "sex"]].to_numpy(float); allm = np.ones(len(g), bool)
cv = StratifiedKFold(5, shuffle=True, random_state=20261117)
rows = []
for name, blocks in SETS[:1] + SETS[2:3]:
    X = np.hstack([F[b] for b in blocks]).astype(np.float64)
    for tname, Xt in [("none", X), ("within-site standardisation", within_site_z(X, g)), ("ComBat", combat_fold(X, cov, g, allm, allm))]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
        pr = cross_val_predict(clf, Xt, g, cv=cv, method="predict_proba")
        a = roc_auc_score(g, pr, multi_class="ovr", average="macro")
        dx = cross_val_predict(clf, Xt, y, cv=cv, method="predict_proba")[:, 1]
        rows.append(dict(features=name, harmonisation=tname, site_id_auc=a, pooled_dx_auc=roc_auc_score(y, dx)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(real, "harmonisation", "pooled_after_harmonisation.csv"), index=False)
