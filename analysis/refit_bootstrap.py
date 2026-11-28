"""Model-training uncertainty: full-pipeline refits on bootstrap resamples, all six comparisons.

Each resample draws participants with replacement within site x diagnosis. The whole
leave-one-site-out pipeline (baseline; imaging-only inner-LOSO tuning; stage-2 model)
is refitted on the resample and evaluated on the resampled participants of each
held-out site, so a participant can never be in training and test at once. The same
resample also gives the fixed-prediction delta (original out-of-site predictions).
Imaging models use rowspace_lr (exact row-space L2 logistic regression).
Resumable: rerunning continues where a CSV stops. Two workers were used:

python -I refit_bootstrap.py 0 100 output/GSR/refit/refit_0.csv   # worker 0: original data + 99 resamples
python -I refit_bootstrap.py 1 100 output/GSR/refit/refit_1.csv   # worker 1: 100 resamples
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso import run_loso, SEED
from bounds_cohorts_regions import load_blocks
from cvtools import site_auc
import rowspace_lr

from config import GSR as real  # noqa: E402
off, B, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
P = pd.read_csv(os.path.join(real, "features", "participants_qc.csv")); P["subject_id"] = P.subject_id.astype(str)
F = load_blocks(real, P); y, g = P.dx.to_numpy(int), P.site.astype(str).to_numpy(); sites = np.unique(g)
Xc = P[["age", "sex", "mean_fd"]].to_numpy(float)
O = pd.read_csv(os.path.join(real, "results", "oof_main.csv"))
fixed = {"base": O["M0_confounds"], "static": O["M1_conf+static"], "sd": O["M2_conf+static+dynamic"],
         "fc": O["M_fc_conf+FC"], "fcd": O["M_dfc_conf+FC+dFC"]}
fixed = {k: v.to_numpy() for k, v in fixed.items()}
Xs = {"static": F["static"], "sd": np.hstack([F["static"], F["dynamic"]]), "fc": F["fc"],
      "fcd": np.hstack([F["fc"], F["dfc"]])}
Xs = {k: v.astype(np.float64) for k, v in Xs.items()}
COMP = [("Static ALFF vs baseline", "static", "base"), ("Dynamic ALFF added to static ALFF", "sd", "static"),
        ("Static + dynamic ALFF vs baseline", "sd", "base"), ("Static FC vs baseline", "fc", "base"),
        ("Dynamic FC added to static FC", "fcd", "fc"), ("Static + dynamic FC vs baseline", "fcd", "base")]
st = [np.where((g == s) & (y == c))[0] for s in sites for c in (0, 1)]
rng = np.random.default_rng(SEED + 100 + off)
R = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
b = len({r["b"] for r in R})
for k in range(b):  # advance the generator past resamples already done
    if not (off == 0 and k == 0):
        [rng.choice(s_, len(s_)) for s_ in st]
while b < B:
    t = time.time()
    idx = np.arange(len(y)) if (off == 0 and b == 0) else np.concatenate([rng.choice(s, len(s)) for s in st])
    yb, gb = y[idx], g[idx]
    pr = {"base": run_loso(Xc[idx], yb, gb)[0]}
    for k, X in Xs.items():
        pr[k] = rowspace_lr.run_loso_stacked(Xc[idx], X[idx], yb, gb)[1]
    auc_r = {k: site_auc(yb, v, gb, sites).mean() for k, v in pr.items()}
    auc_f = {k: site_auc(yb, v[idx], gb, sites).mean() for k, v in fixed.items()}
    for name, a_, b_ in COMP:
        R.append(dict(b=f"{off}-{b}", original=(off == 0 and b == 0), comparison=name,
                      delta_refit=auc_r[a_] - auc_r[b_], delta_fixed=auc_f[a_] - auc_f[b_]))
    pd.DataFrame(R).to_csv(out, index=False); b += 1
    print(off, b, f"{time.time() - t:.0f}s", flush=True)
