"""Summary of the refit bootstrap: SD ratio (with bootstrap CI) and refit-based upper bounds.

python -I refit_summary.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import GSR  # noqa: E402
import numpy as np, pandas as pd, glob
from scipy import stats
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(GSR, "refit", "refit_*.csv")))], ignore_index=True).dropna(subset=["delta_refit"]); d["original"] = d.original.astype(str).eq("True")
N = pd.read_csv(os.path.join(GSR, "bounds", "margin_sensitivity.csv")); N = N[N.analysis == "main"].rename(columns={"upper95": "upper95_one_sided"}).set_index("comparison")
rng = np.random.default_rng(5); rows = []
for c, g in d.groupby("comparison", sort=False):
    orig = g[g.original]; bs = g[~g.original]
    r, f = bs.delta_refit.to_numpy(), bs.delta_fixed.to_numpy()
    ratio = r.std(ddof=1) / f.std(ddof=1)
    rb = []
    for _ in range(2000):
        k = rng.integers(0, len(r), len(r)); rb.append(r[k].std(ddof=1) / f[k].std(ddof=1))
    d0 = N.loc[c, "delta"]; up_fixed = N.loc[c, "upper95_one_sided"]
    rows.append(dict(comparison=c, B=len(r), delta_main=d0, delta_refit_original=orig.delta_refit.iloc[0] if len(orig) else np.nan,
                     mean_refit=r.mean(), sd_refit=r.std(ddof=1), sd_fixed=f.std(ddof=1), ratio=ratio,
                     ratio_lo=np.percentile(rb, 2.5), ratio_hi=np.percentile(rb, 97.5),
                     up95_fixed=up_fixed,
                     up95_refit_normal=d0 + stats.norm.ppf(0.95) * r.std(ddof=1),
                     up95_refit_bonf_normal=d0 + stats.norm.ppf(1 - 0.05 / 6) * r.std(ddof=1),
                     up95_refit_pct=d0 + np.percentile(r - r.mean(), 95),
                     p_refit_gt_002=(r - r.mean() + d0 > 0.02).mean()))
S = pd.DataFrame(rows); S.to_csv(os.path.join(GSR, "refit", "refit_summary.csv"), index=False)
pd.set_option("display.width", 250); print(S.round(4).to_string())
