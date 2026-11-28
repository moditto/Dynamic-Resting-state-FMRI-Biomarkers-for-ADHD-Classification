"""Wide-grid L2 check for static + dynamic FC (the only main model whose inner-loop C reached the grid edge)."""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bounds_cohorts_regions import load_blocks
from cvtools import site_auc
from config import GSR as real  # noqa: E402
P = pd.read_csv(os.path.join(real, "features", "participants_qc.csv")); P["subject_id"] = P.subject_id.astype(str)
F = load_blocks(real, P); X = np.hstack([F["fc"], F["dfc"]]); del F
y = P.dx.to_numpy(int); site = P.site.astype(str).to_numpy()
grid = np.logspace(-10, 4, 15)
sc = np.full(len(y), np.nan); info = []
for s in np.unique(site):
    t0 = time.time(); te, tr = site == s, site != s
    cv = list(LeaveOneGroupOut().split(X[tr], y[tr], site[tr]))
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=20000)),
                      {"logisticregression__C": grid}, scoring="roc_auc", cv=cv, n_jobs=2).fit(X[tr], y[tr])
    c = gs.best_params_["logisticregression__C"]; sc[te] = gs.decision_function(X[te])
    lr = gs.best_estimator_[-1]
    info.append(dict(site=s, log10C=np.log10(c), at_edge=bool(np.isclose(c, grid[0]) or np.isclose(c, grid[-1])),
                     converged=bool(np.all(lr.n_iter_ < lr.max_iter)), score_sd=float(np.std(sc[te])),
                     inner_auc_by_C=";".join(f"{v:.3f}" for v in gs.cv_results_["mean_test_score"])))
    print(s, info[-1]["log10C"], round(time.time() - t0), flush=True)
I = pd.DataFrame(info); I["mean_site_auc"] = site_auc(y, sc, site, np.unique(site)).mean()
I.to_csv(os.path.join(real, "bounds", "regularisation_fcdfc_wide.csv"), index=False); print(I.to_string())
