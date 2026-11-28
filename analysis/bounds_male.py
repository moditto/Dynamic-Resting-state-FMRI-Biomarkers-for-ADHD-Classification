"""Upper bounds in male participants (leave-one-site-out over the five sites), appended
to bounds/margin_sensitivity.csv.

python -I bounds_male.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import GSR  # noqa: E402
from bounds_cohorts_regions import delta_dist, COMPS, SEED  # noqa: E402

rng = np.random.default_rng(SEED)
O = pd.read_csv(os.path.join(GSR, "results", "oof_male_only.csv")); y = O.dx.to_numpy(int); g = O.site.to_numpy(str); units = np.unique(g)
print(pd.crosstab(g, y))
f = os.path.join(GSR, "bounds", "margin_sensitivity.csv")
M = pd.read_csv(f); M = M[M.analysis != "male only (5 sites)"]
rows = []
for a, b, lab in COMPS:
    d0, bs = delta_dist(O, y, g, units, a, b, rng)
    up = np.percentile(bs, 95); ub = np.percentile(bs, 100 * (1 - 0.05 / 6))
    rows.append(dict(analysis="male only (5 sites)", comparison=lab, delta=d0, upper95=up, upper95_bonferroni=ub,
                     p_gain_gt_0p02=float((bs > 0.02).mean()), p_gain_gt_0p01=float((bs > 0.01).mean()), p_gain_gt_0=float((bs > 0).mean())))
R = pd.DataFrame(rows); print(R.round(4).to_string())
pd.concat([M, R]).to_csv(f, index=False)
