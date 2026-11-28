"""Feature extraction from ROI time series (one subject at a time).

All functions expect an UNFILTERED, detrended-or-raw ROI time series of shape
(n_volumes, n_rois) and the subject's repetition time (TR, seconds).
fALFF must be computed on data that were NOT band-pass filtered, otherwise the
denominator (full-spectrum amplitude) is truncated and fALFF loses its meaning.
"""
import numpy as np
from scipy.signal import detrend

LOW, HIGH = 0.01, 0.10  # ALFF band (Hz), as in the original analysis


def _amplitude_spectrum(ts, tr):
    """Return frequencies and single-sided amplitude spectrum per ROI."""
    ts = detrend(ts, axis=0, type="linear")
    n = ts.shape[0]
    freqs = np.fft.rfftfreq(n, d=tr)
    amp = np.abs(np.fft.rfft(ts, axis=0)) * 2.0 / n
    return freqs, amp


def alff_falff(ts, tr, low=LOW, high=HIGH):
    """Static ALFF (mean amplitude in band) and fALFF (band / full-range amplitude).

    ALFF is divided by the subject's whole-brain mean ALFF (mALFF) to remove
    global gain differences between scanners and subjects.
    """
    freqs, amp = _amplitude_spectrum(ts, tr)
    band = (freqs >= low) & (freqs <= high)
    full = freqs > 0
    if band.sum() == 0:
        raise ValueError("No frequency bins inside the ALFF band; series too short.")
    alff = amp[band].mean(axis=0)
    falff = amp[band].sum(axis=0) / amp[full].sum(axis=0)
    malff = alff / alff.mean()
    return malff, falff


def dynamic_alff(ts, tr, window_s=100.0, step_s=None, low=LOW, high=HIGH, with_falff=True):
    """Sliding-window ALFF/fALFF with the window defined in SECONDS.

    The window is converted to volumes using the subject's own TR, so every site
    is analysed over the same physical duration. A 100 s window gives 0.01 Hz
    frequency resolution, i.e. the lower edge of the band is resolvable.

    Returns a fixed-length summary per ROI (independent of scan length):
    mean and standard deviation across windows of dALFF and dfALFF, plus the
    number of windows used.
    """
    win = int(round(window_s / tr))
    step = max(1, int(round((step_s if step_s else tr) / tr)))
    n = ts.shape[0]
    if n < win:
        raise ValueError(f"Scan has {n} volumes, shorter than the {win}-volume window.")
    starts = range(0, n - win + 1, step)
    d_alff, d_falff = [], []
    for s in starts:
        a, f = alff_falff(ts[s:s + win], tr, low, high)
        d_alff.append(a)
        d_falff.append(f)
    d_alff, d_falff = np.asarray(d_alff), np.asarray(d_falff)
    if not with_falff:
        return np.concatenate([d_alff.mean(0), d_alff.std(0, ddof=1)]), len(d_alff)
    summary = np.concatenate([d_alff.mean(0), d_alff.std(0, ddof=1),
                              d_falff.mean(0), d_falff.std(0, ddof=1)])
    return summary, len(d_alff)


def dynamic_fc(ts, tr, window_s=100.0, step_s=None):
    """Sliding-window functional connectivity with the window defined in SECONDS.

    Returns, per edge (upper triangle), the standard deviation across windows of
    the Fisher-z correlation: the usual "dFC variability" measure. Valid on
    band-pass-filtered series. Also returns the number of windows.
    """
    win = int(round(window_s / tr))
    step = max(1, int(round((step_s if step_s else tr) / tr)))
    n, r = ts.shape
    if n < win:
        raise ValueError(f"Scan has {n} volumes, shorter than the {win}-volume window.")
    iu = np.triu_indices(r, k=1)
    zs = []
    for s in range(0, n - win + 1, step):
        c = np.corrcoef(ts[s:s + win], rowvar=False)[iu]
        zs.append(np.arctanh(np.clip(c, -0.999999, 0.999999)))
    zs = np.asarray(zs, dtype=np.float32)
    return zs.std(0, ddof=1), len(zs)


def static_fc(ts):
    """Fisher-z Pearson correlation, upper triangle (n_rois*(n_rois-1)/2 values)."""
    r = np.corrcoef(ts, rowvar=False)
    iu = np.triu_indices_from(r, k=1)
    return np.arctanh(np.clip(r[iu], -0.999999, 0.999999))
