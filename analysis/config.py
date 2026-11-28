"""Paths shared by every script. Override with environment variables.

ADHD_EXPORT    folder written by preprocessing/export_roi_signals.m
               (roi_signals.mat, participants_export.csv)
ADHD_OUT       root of all outputs: <ADHD_OUT>/{GSR, noGSR, GSR_180s, noGSR_180s}/...
ADHD_SUBJECTS  per-participant preprocessing outputs (ROISignals_*.mat); used only to read
               the saved nuisance regressors for scans with more than 241 volumes
"""
import os

EXPORT = os.environ.get("ADHD_EXPORT", "export")
OUT = os.environ.get("ADHD_OUT", "output")
SUBJECTS = os.environ.get("ADHD_SUBJECTS", "subjects")
GSR = os.path.join(OUT, "GSR")
ROI_FILE = "roi_signals.mat"
PARTICIPANTS_FILE = "participants_export.csv"
