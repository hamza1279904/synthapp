"""Shadow-model membership test (in the spirit of Du & Li, CCS 2025; not a replication of their metric).

Idea: train many generators on random halves of the real data. For a given real record x, compare how
close the nearest synthetic row is when x WAS in the generator's training half versus when it was NOT.
A private generator should not care. A leaky one puts synthetic rows near the records it was trained on.
Unlike a single attack, this compares the SAME record across many generators, and a permutation test
(shuffling which shadows count as "in") says how surprising the effect is.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .fidelity import _Embed


def _leak_stat(D: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Per record: how much closer (in standard errors) are synthetic rows when it was a member?"""
    inn, out = M.astype(float), (~M).astype(float)
    n_in, n_out = inn.sum(0), out.sum(0)
    m_in = (D * inn).sum(0) / np.maximum(n_in, 1)
    m_out = (D * out).sum(0) / np.maximum(n_out, 1)
    v_in = (((D - m_in) ** 2) * inn).sum(0) / np.maximum(n_in - 1, 1)
    v_out = (((D - m_out) ** 2) * out).sum(0) / np.maximum(n_out - 1, 1)
    t = (m_in - m_out) / np.sqrt(v_in / np.maximum(n_in, 1) + v_out / np.maximum(n_out, 1) + 1e-12)
    return np.where((n_in >= 2) & (n_out >= 2), -t, np.nan)


def shadow_test(real, profile, make_gen, cols, n_shadow: int = 10, n_targets: int = 200, n_perm: int = 500,
                max_rows: int = 3000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if len(real) > max_rows:
        real = real.sample(max_rows, random_state=seed).reset_index(drop=True)
    n = len(real)
    targets = rng.choice(n, min(n_targets, n), replace=False)
    emb = _Embed(real, profile, cols)
    Xt = emb(real.iloc[targets])
    D = np.empty((n_shadow, len(targets)))
    M = np.empty((n_shadow, len(targets)), bool)
    for s in range(n_shadow):
        mask = rng.random(n) < 0.5
        sub = real[mask].reset_index(drop=True)
        syn = make_gen().fit(sub, profile).sample(len(sub))
        D[s] = cKDTree(emb(syn[cols])).query(Xt, k=1)[0]
        M[s] = mask[targets]
    L = _leak_stat(D, M)
    obs_mean, obs_max = float(np.nanmean(L)), float(np.nanmax(L))
    null_mean, null_max = np.empty(n_perm), np.empty(n_perm)
    for i in range(n_perm):
        Lp = _leak_stat(D, rng.permuted(M, axis=0))   # shuffle membership per record: the "no effect" world
        null_mean[i], null_max[i] = np.nanmean(Lp), np.nanmax(Lp)
    p_mean = float((1 + (null_mean >= obs_mean).sum()) / (1 + n_perm))
    p_max = float((1 + (null_max >= obs_max).sum()) / (1 + n_perm))
    p = min(p_mean, p_max)
    # Effect-size bands (heuristic, calibrated on: clean generators ~0.1-0.6, copying 10% of rows ~0.7, full copy >4)
    if obs_mean >= 1.5 or (p_max < 0.01 and obs_max > 2 * float(np.quantile(null_max, 0.95))):
        status = "strong leakage"
    elif obs_mean >= 0.5 and p_mean < 0.01:
        status = "moderate leakage"
    elif p < 0.05 and obs_mean >= 0.1:
        status = "small effect"
    else:
        status = "none detected"
    return dict(status=status, mean_effect=obs_mean, p_mean=p_mean, max_effect=obs_max,
                null95_max=float(np.quantile(null_max, 0.95)), p_max=p_max, n_shadow=n_shadow,
                n_targets=int(len(targets)), n_rows=n)


def render_shadow(res: dict) -> str:
    return "\n".join([
        "## Shadow-model privacy test (more sensitive than the single attacks above)",
        f"- Result: **{res['status']}**  ({res['n_shadow']} generators trained on random halves of {res['n_rows']} rows, "
        f"{res['n_targets']} records tracked)",
        f"- Average effect: {res['mean_effect']:+.2f} standard errors (0 = no difference), p = {res['p_mean']:.3f}",
        f"- Strongest single record: {res['max_effect']:+.2f} (random chance reaches {res['null95_max']:+.2f} 95% of the time), p = {res['p_max']:.3f}",
        "- Bands: 'small effect' is typical of any model fitted to data (for scale, a generator that exactly copies 10% of its "
        "training rows scores about +0.7); 'moderate' or 'strong' means synthetic rows sit near the records they were trained on.",
        "- This measures one kind of leakage. It cannot prove privacy.", ""])
