"""DeLong test for two correlated AUROCs (Sun & Xu 2014 fast algorithm) and small helpers."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import numpy as np
from scipy.stats import norm
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T; return T2
def delong(y, s1, s2):
    """Two-sided DeLong test of AUROC(s1) == AUROC(s2) on the same items. Returns auc1, auc2, z, p."""
    y = np.asarray(y).astype(bool); preds = np.vstack([s1, s2]).astype(float)
    pos, neg = preds[:, y], preds[:, ~y]; m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(p) for p in pos]); ty = np.array([_midrank(q) for q in neg])
    tz = np.array([_midrank(np.concatenate([p, q])) for p, q in zip(pos, neg)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n; d = aucs[0] - aucs[1]
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]; z = d / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * norm.sf(abs(z))
