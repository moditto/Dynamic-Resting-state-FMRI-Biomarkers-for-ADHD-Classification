"""Within-participant truncation of the same scans.

python -I duration_truncation.py

For every participant with at least 360 s of data, dynamic summaries are recomputed
from the first 180, 240, 300 and 360 s of the same scan (GSR series, same windows):
mean windowed SD of dALFF (over regions) and mean windowed SD of FC (over edges).
"""
import os, sys, numpy as np, pandas as pd
from scipy.io import loadmat
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_features import bandpass
from features import dynamic_alff
from build_features import dfc_sd
from config import GSR as real, EXPORT, ROI_FILE  # noqa: E402
out = os.path.join(real, "duration"); os.makedirs(out, exist_ok=True)
P = pd.read_csv(os.path.join(real, "features", "participants_qc.csv")); P["subject_id"] = P.subject_id.astype(str)
m = loadmat(os.path.join(EXPORT, ROI_FILE))
ids = [str(np.asarray(x).ravel()[0]) for x in m["subject_id"].ravel()]; ser = dict(zip(ids, m["roi_GSR"].ravel()))
D = [180, 240, 300, 360]; rows = []
for s, tr, site, dx in zip(P.subject_id, P.tr, P.site, P.dx):
    ts = np.asarray(ser[s], float)
    if ts.shape[0] * tr < 360 - 1e-6: continue
    for d in D:
        n = int(round(d / tr)); x = ts[:n]
        dyn, _ = dynamic_alff(x, tr, with_falff=True)
        sd_dalff = dyn[230:460].mean()
        dfc, _ = dfc_sd(bandpass(x, tr), tr)
        rows.append(dict(subject_id=s, site=site, dx=dx, tr=tr, duration_s=d, sd_dalff=sd_dalff, sd_dfc=float(np.mean(dfc))))
    if len(rows) % 200 == 0: print(len(rows), flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "truncation.csv"), index=False)
W = {k: R.pivot(index="subject_id", columns="duration_s", values=k) for k in ("sd_dalff", "sd_dfc")}
lines = [f"participants: {W['sd_dalff'].shape[0]}; by site: {R.drop_duplicates('subject_id').site.value_counts().to_dict()}"]
for k, w in W.items():
    mono = (np.diff(w.to_numpy(), axis=1) > 0).all(1).mean()
    rho = [stats.spearmanr(D, r).correlation for r in w.to_numpy()]
    fr = stats.friedmanchisquare(*[w[d] for d in D])
    rel = (w[360] / w[180] - 1) * 100
    lines.append(f"{k}: means {[round(w[d].mean(), 4) for d in D]}; % increase 180->360 median {rel.median():.1f} "
                 f"[IQR {rel.quantile(.25):.1f}, {rel.quantile(.75):.1f}]; monotone in {mono * 100:.0f}%; "
                 f"median within-participant rho {np.median(rho):.2f}; Friedman chi2 {fr.statistic:.0f}, p {fr.pvalue:.1e}")
    site = R[["subject_id", "site"]].drop_duplicates().set_index("subject_id").site
    for st in sorted(site.unique()):
        ww = w.loc[site[site == st].index]; r2 = (ww[360] / ww[180] - 1) * 100
        lines.append(f"   {st}: n {len(ww)}, % increase median {r2.median():.1f}, means {[round(ww[d].mean(), 4) for d in D]}")
    # between-site differences at matched 360 s vs full-scan
    g = w[360].groupby(site).mean(); lines.append(f"   site means at 360 s: {g.round(4).to_dict()}")
open(os.path.join(out, "truncation_summary.txt"), "w").write("\n".join(lines)); print("\n".join(lines))
