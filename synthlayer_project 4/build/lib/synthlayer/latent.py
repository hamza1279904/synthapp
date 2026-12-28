"""Latent Gaussian copula correlation from Kendall's tau ("bridge function" estimator).

Each column is assumed to be a monotone/thresholded view of a hidden normal variable Z_j,
with Z ~ N(0, Sigma). We estimate Sigma_jk from the observed rank association:
    tau_jk = F(Sigma_jk; marginal cut-points)   ->   Sigma_jk = F^-1(tau_jk)
(Fan, Liu, Ning & Zou 2017, JRSS-B). Continuous pairs use sin(pi*tau/2); pairs with a
discrete column use the ordinal version, where F is computed from bivariate-normal cell
probabilities. This removes the attenuation that naive Pearson correlation on discretised
columns suffers from.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import kendalltau, norm

_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
R_MAX = 0.995


def _phi2(h, k, r: float) -> np.ndarray:
    """Bivariate normal CDF Phi2(h, k; r) for broadcastable arrays (h, k may be +-inf).

    Uses Plackett's identity dPhi2/dr = phi2 with the substitution r = sin(theta), which
    removes the end-point singularity:  Phi2 = Phi(h)Phi(k) + (1/2pi) * int_0^asin(r)
    exp(-(h^2 - 2hk sin t + k^2) / (2 cos^2 t)) dt.
    """
    h, k = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float))
    base = norm.cdf(h) * norm.cdf(k)
    if r == 0.0:
        return base
    tmax = np.arcsin(r)
    th = 0.5 * tmax * (_GL_X + 1.0)
    w = 0.5 * tmax * _GL_W
    hf = np.where(np.isfinite(h), h, 0.0)[..., None]
    kf = np.where(np.isfinite(k), k, 0.0)[..., None]
    expo = -(hf ** 2 - 2 * hf * kf * np.sin(th) + kf ** 2) / (2 * np.cos(th) ** 2)
    integ = (np.exp(expo) * w).sum(-1) / (2 * np.pi)
    return base + np.where(np.isfinite(h) & np.isfinite(k), integ, 0.0)


def _tau_from_cells(p: np.ndarray) -> float:
    """Kendall's tau-a implied by a joint cell-probability table p[a, b] (ordered levels)."""
    C = p.cumsum(0).cumsum(1)
    L = np.zeros_like(p)
    L[1:, 1:] = C[:-1, :-1]                      # P(a' < a, b' < b)
    below_a = np.zeros(p.shape[0])
    below_a[1:] = p.sum(1).cumsum()[:-1]          # P(a' < a)
    Cx = np.zeros_like(p)
    Cx[1:, :] = C[:-1, :]                         # P(a' < a, b' <= b)
    M = below_a[:, None] - Cx                     # P(a' < a, b' > b)
    return float(2.0 * (p * (L - M)).sum())


def _cut_points(marg: np.ndarray) -> np.ndarray:
    cum = np.clip(np.cumsum(marg)[:-1], 1e-9, 1 - 1e-9)
    return np.r_[-np.inf, norm.ppf(cum), np.inf]


def latent_corr_ordinal(cx: np.ndarray, cy: np.ndarray) -> float:
    """Latent correlation between two ordered discrete columns given integer level codes."""
    cx = np.unique(cx, return_inverse=True)[1]
    cy = np.unique(cy, return_inverse=True)[1]
    n = len(cx)
    if n < 30 or cx.max() < 1 or cy.max() < 1:
        return 0.0
    table = np.zeros((cx.max() + 1, cy.max() + 1))
    np.add.at(table, (cx, cy), 1.0)
    p_hat = table / n
    tau_hat = _tau_from_cells(p_hat)
    ux, uy = _cut_points(p_hat.sum(1)), _cut_points(p_hat.sum(0))

    def f(r: float) -> float:
        G = _phi2(ux[:, None], uy[None, :], r)
        p = G[1:, 1:] - G[:-1, 1:] - G[1:, :-1] + G[:-1, :-1]
        return _tau_from_cells(p) - tau_hat

    lo, hi = -R_MAX, R_MAX
    if f(lo) >= 0:
        return lo
    if f(hi) <= 0:
        return hi
    return float(brentq(f, lo, hi, xtol=1e-4))


def latent_correlation_matrix(items, n_bins: int = 24) -> np.ndarray:
    """items: list of (name, kind, values). kind 'cat': integer codes in latent order;
    kind 'num': float scores (NaN = missing). Returns a symmetric matrix with unit diagonal."""
    prep = []
    for _, kind, arr in items:
        arr = np.asarray(arr)
        if kind == "cat":
            prep.append(dict(cont=False, x=arr.astype(float), codes=arr.astype(int), valid=np.ones(len(arr), bool)))
        else:
            valid = ~np.isnan(arr)
            cont = valid.sum() > 0 and len(np.unique(arr[valid])) / valid.sum() > 0.9
            codes = np.full(len(arr), -1)
            if valid.sum() > 1:
                codes[valid] = pd.qcut(arr[valid], n_bins, labels=False, duplicates="drop")
            prep.append(dict(cont=cont, x=arr, codes=codes, valid=valid))
    k = len(items)
    R = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            a, b = prep[i], prep[j]
            m = a["valid"] & b["valid"]
            if m.sum() < 30:
                continue
            if a["cont"] and b["cont"]:
                tau = kendalltau(a["x"][m], b["x"][m]).statistic
                r = 0.0 if np.isnan(tau) else float(np.sin(np.pi * tau / 2))
            else:
                r = latent_corr_ordinal(a["codes"][m], b["codes"][m])
            R[i, j] = R[j, i] = float(np.clip(r, -R_MAX, R_MAX))
    return R
