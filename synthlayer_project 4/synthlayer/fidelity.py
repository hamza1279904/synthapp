"""How close is the synthetic data to real data it has NOT seen, and can an attacker exploit it?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import contingency, ks_2samp, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from .profile import ColumnInfo
from .synth import to_float


def _key(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float).round(6).astype(str)
    return s.astype(str)


def _is_num(info: ColumnInfo) -> bool:
    return info.kind in ("numeric", "datetime")


def marginals(real, synth, profile, cols) -> dict[str, float]:
    out = {}
    for c in cols:
        info = profile[c]
        if _is_num(info):
            a, b = to_float(real[c], info.kind).dropna(), to_float(synth[c], info.kind).dropna()
            out[c] = 1 - float(ks_2samp(a, b).statistic) if len(a) and len(b) else 0.0
        else:
            p = _key(real[c]).value_counts(normalize=True)
            q = _key(synth[c]).value_counts(normalize=True)
            idx = p.index.union(q.index)
            out[c] = 1 - 0.5 * float((p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum())
    return out


def _encode(df, profile, cols):
    X = {}
    for c in cols:
        if _is_num(profile[c]):
            X[c] = ("n", to_float(df[c], profile[c].kind).to_numpy())
        else:
            X[c] = ("c", pd.factorize(_key(df[c]))[0])
    return X


def _pair(a, b) -> float:
    (ka, xa), (kb, xb) = a, b
    try:
        if ka == "n" and kb == "n":
            r = pd.Series(xa).corr(pd.Series(xb), method="spearman")
            return 0.0 if pd.isna(r) else abs(float(r))
        if ka == "c" and kb == "c":
            t = pd.crosstab(xa, xb).to_numpy()
            return 0.0 if min(t.shape) < 2 else float(contingency.association(t, method="cramer"))
        codes, z = (xa, xb) if ka == "c" else (xb, xa)
        m = ~np.isnan(z)
        z, codes = z[m], codes[m]
        tot = ((z - z.mean()) ** 2).sum()
        if tot <= 0 or len(z) < 10:
            return 0.0
        cnt = np.bincount(codes)
        mean = np.bincount(codes, weights=z) / np.maximum(cnt, 1)
        return float(np.sqrt((cnt * (mean - z.mean()) ** 2).sum() / tot))
    except Exception:
        return 0.0


def associations(real, synth, profile, cols, max_rows=20000):
    r = real[cols].sample(min(len(real), max_rows), random_state=0)
    s = synth[cols].sample(min(len(synth), max_rows), random_state=0)
    Xr, Xs = _encode(r, profile, cols), _encode(s, profile, cols)
    diffs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            ar, as_ = _pair(Xr[a], Xr[b]), _pair(Xs[a], Xs[b])
            diffs.append((a, b, ar, as_, abs(ar - as_)))
    score = 1 - float(np.mean([d[4] for d in diffs])) if diffs else 1.0
    worst = sorted(diffs, key=lambda d: -d[4])[:5]
    return score, worst


def query_fidelity(real, synth, profile, cols, tol=0.10, min_group=30) -> dict:
    cats = [c for c in cols if profile[c].kind == "categorical" and 2 <= real[c].nunique() <= 30][:8]
    nums = [c for c in cols if profile[c].kind == "numeric"][:8]
    errs = []
    for n in nums:
        a, b = to_float(real[n], "numeric"), to_float(synth[n], "numeric")
        scale = max(abs(a.mean()), 0.1 * a.std() or 1e-9)
        errs.append(abs(a.mean() - b.mean()) / scale)
        for c in cats:
            g = pd.DataFrame({"k": _key(real[c]), "v": a}).groupby("k")["v"].agg(["mean", "count"])
            h = pd.DataFrame({"k": _key(synth[c]), "v": b}).groupby("k")["v"].mean()
            for k, row in g[g["count"] >= min_group].iterrows():
                scale = max(abs(row["mean"]), 0.1 * (a.std() or 1e-9))
                errs.append(abs(row["mean"] - h.get(k, np.nan)) / scale if k in h.index else 1.0)
    e = np.nan_to_num(np.array(errs, dtype=float), nan=1.0)
    if not len(e):
        return dict(n=0, within_tol=None, median_err=None, tol=tol)
    return dict(n=int(len(e)), within_tol=float((e <= tol).mean()), median_err=float(np.median(e)), tol=tol)


class _Embed:
    """Numeric space used for distance-based privacy tests (fitted on training rows only)."""

    def __init__(self, ref, profile, cols):
        self.cols, self.profile, self.spec = cols, profile, {}
        for c in cols:
            if _is_num(profile[c]):
                x = to_float(ref[c], profile[c].kind)
                self.spec[c] = ("n", x.mean(), x.std() or 1.0, x.median())
            else:
                vc = _key(ref[c]).value_counts()
                self.spec[c] = ("o", list(vc.index)) if len(vc) <= 15 else ("f", (vc / vc.sum()).to_dict())

    def __call__(self, df):
        parts = []
        for c in self.cols:
            s = self.spec[c]
            if s[0] == "n":
                x = to_float(df[c], self.profile[c].kind).fillna(s[3])
                parts.append(((x - s[1]) / s[2]).to_numpy()[:, None])
            elif s[0] == "o":
                k = _key(df[c])
                parts.append(np.column_stack([(k == v).to_numpy(float) for v in s[1]]))
            else:
                parts.append(_key(df[c]).map(s[1]).fillna(0).to_numpy()[:, None] * 3)
        return np.hstack(parts)


def _auc(pos, neg) -> float:
    r = rankdata(np.r_[pos, neg])
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def membership(train, hold, synth, profile, cols, seed=0, max_n=500, k_nn=5) -> dict:
    """Empirical membership-inference attacks. Members = rows the generator was trained on,
    non-members = unseen holdout rows. AUC 0.5 = attacker learns nothing; 1.0 = full leakage.
    Attack 1 (DCR): members tend to sit closer to the synthetic data.
    Attack 2 (density ratio, DOMIAS-style): compare local density of synthetic data to that of
    a reference sample of real non-members; finds records in sparse regions that DCR misses."""
    h = hold.sample(frac=1.0, random_state=seed)
    half = len(h) // 2
    ref, non = h.iloc[:half].iloc[:2000], h.iloc[half:]
    k = int(min(len(non), len(train), max_n))
    non, mem = non.iloc[:k], train.sample(k, random_state=seed)
    emb = _Embed(train, profile, cols)
    S, R, M, N = emb(synth.iloc[:20000]), emb(ref), emb(mem), emb(non)
    ts, tr = cKDTree(S), cKDTree(R)
    d_m, d_n = ts.query(M, k=1)[0], ts.query(N, k=1)[0]
    auc_dcr = _auc(-d_m, -d_n)

    def dens(X):
        return np.log(tr.query(X, k=k_nn)[0][:, -1] + 1e-9) - np.log(ts.query(X, k=k_nn)[0][:, -1] + 1e-9)

    sm, sn = dens(M), dens(N)
    auc_den = _auc(sm, sn)
    best = (sm, sn) if max(auc_den, 1 - auc_den) >= max(auc_dcr, 1 - auc_dcr) else (-d_m, -d_n)
    if _auc(*best) < 0.5:
        best = (-best[0], -best[1])
    tpr = float((best[0] > np.quantile(best[1], 0.99)).mean())
    return dict(auc_dcr=max(auc_dcr, 1 - auc_dcr), auc_density=max(auc_den, 1 - auc_den),
                auc=max(auc_dcr, 1 - auc_dcr, auc_den, 1 - auc_den), tpr_at_1pct_fpr=tpr, n=k,
                rdcr=float(np.median(d_m) / max(np.median(d_n), 1e-9)))


def c2st(hold, synth, profile, cols, seed=0, folds=5, groups_real=None, groups_synth=None) -> float:
    """Classifier two-sample test: can a gradient-boosted model tell unseen real rows from
    synthetic ones? Cross-validated AUC; 0.5 = indistinguishable, 1.0 = trivially separable."""
    n = min(len(hold), len(synth))
    h, s = hold[cols].sample(n, random_state=seed), synth[cols].sample(n, random_state=seed)
    both = pd.concat([h, s], ignore_index=True)
    grouped = groups_real is not None and groups_synth is not None   # rows of one parent must share a fold
    if grouped:
        groups = np.r_[("r:" + pd.Series(np.asarray(groups_real), index=hold.index).loc[h.index].astype(str)).to_numpy(),
                       ("s:" + pd.Series(np.asarray(groups_synth), index=synth.index).loc[s.index].astype(str)).to_numpy()]
    X, mask = [], []
    for c in cols:
        if _is_num(profile[c]):
            X.append(to_float(both[c], profile[c].kind).to_numpy())
            mask.append(False)
        else:
            codes = pd.factorize(_key(both[c]))[0].astype(float)
            X.append(codes)
            mask.append(codes.max() < 250)
    X = np.column_stack(X)
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, random_state=seed,
                                         categorical_features=mask if any(mask) else None)
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed) if grouped else StratifiedKFold(folds, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=cv, groups=groups if grouped else None, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def component_scores(truth, synth, profile, cols) -> dict:
    marg = marginals(truth, synth, profile, cols)
    assoc, worst = associations(truth, synth, profile, cols)
    return dict(marginals=marg, marginal_mean=float(np.mean(list(marg.values()))), association=assoc,
                worst_pairs=worst, query=query_fidelity(truth, synth, profile, cols))


def _rel(x, base, floor=0.3):
    """Score relative to the real-vs-real ceiling; None if the check is too noisy to mean anything."""
    if x is None:
        return None
    if base is None:
        return x
    return None if base < floor else min(1.0, x / base)


MIN_ROWS_FOR_HOLDOUT = 300


def harmonise(frames, synth, profile, cols):
    """The generators merge rare categories into "OTHER" on purpose (privacy). Compare like with like:
    real values the synthetic data cannot contain are shown to the tests as "OTHER" too."""
    out = [f.copy() for f in frames]
    for c in cols:
        if profile[c].kind != "categorical" or pd.api.types.is_numeric_dtype(synth[c]):
            continue
        keep = set(synth[c].dropna().astype(str))
        for f in out:
            m = f[c].notna() & ~f[c].astype(str).isin(keep)
            if m.any():
                f.loc[m, c] = "OTHER"
    return out


def evaluate(train, hold, synth_eval, profile, canon=None) -> dict:
    """Score a synthesiser that was fitted on `train` only. `hold` = real rows it never saw
    (None for tiny tables: then scores are optimistic and privacy tests are skipped)."""
    cols = [c for c in synth_eval.columns if profile[c].kind in ("numeric", "datetime", "categorical")]
    frames = [train] + ([hold] if hold is not None else [])
    if canon is not None:
        frames = [canon(x) for x in frames]
    frames = harmonise(frames, synth_eval, profile, cols)
    train, hold = frames[0], (frames[1] if hold is not None else None)
    truth = hold if hold is not None else train
    comp = component_scores(truth, synth_eval, profile, cols)
    base = component_scores(hold, train, profile, cols) if hold is not None else None
    b = lambda k: (base["query"]["within_tol"] if k == "q" else base["marginal_mean"] if k == "m" else base["association"]) if base else None
    rq = _rel(comp["query"]["within_tol"], b("q"))
    rm, ra = _rel(comp["marginal_mean"], b("m")), _rel(comp["association"], b("a"))
    auc = c2st(hold, synth_eval, profile, cols) if hold is not None else None
    c2 = None if auc is None else float(np.clip(2 * (1 - auc), 0, 1))
    if base is not None and rq is None and comp["query"]["within_tol"] is not None:
        flags_pre = [f"Business-answer check skipped: too noisy at this sample size (even a second real sample only "
                     f"reaches {base['query']['within_tol']:.0%})."]
    else:
        flags_pre = []
    parts = [(0.25, rq), (0.20, rm), (0.25, ra), (0.30, c2)]
    parts = [(w, v) for w, v in parts if v is not None]
    overall = 100 * sum(w * v for w, v in parts) / sum(w for w, _ in parts)

    def _g(x):
        return 0 if x >= 85 else 1 if x >= 70 else 2

    worst = [overall] + [100 * v for v in (rq, c2) if v is not None]
    grade = ["high", "moderate", "low"][max(_g(x) for x in worst)]

    priv = None
    flags = list(flags_pre)
    if hold is None:
        flags.append(f"Fewer than {MIN_ROWS_FOR_HOLDOUT} rows: scores are measured on the training data itself "
                     "(optimistic) and privacy attacks were not run.")
    else:
        priv = membership(train, hold, synth_eval, profile, cols)
        a = pd.util.hash_pandas_object(train[cols].astype(str), index=False)
        priv["exact_match_rate"] = float(pd.util.hash_pandas_object(synth_eval[cols].astype(str), index=False).isin(set(a)).mean())
        priv["exact_match_baseline"] = float(pd.util.hash_pandas_object(hold[cols].astype(str), index=False).isin(set(a)).mean())
        priv["exact_match_excess"] = priv["exact_match_rate"] - priv["exact_match_baseline"]
        if priv["tpr_at_1pct_fpr"] >= 0.05 and priv["auc"] < 0.60:
            flags.append(f"A subset of records may be leaking: the attack identifies {priv['tpr_at_1pct_fpr']:.0%} of training rows "
                         "at a 1% false-alarm rate (chance is about 1%), even though the average attack AUC looks fine.")
        if priv["auc"] >= 0.70:
            flags.append(f"Membership attack succeeds (AUC {priv['auc']:.2f}): the synthetic data leaks who was in the real data. Do not share it.")
        elif priv["auc"] >= 0.60:
            flags.append(f"Membership attack is somewhat better than chance (AUC {priv['auc']:.2f}). Possible leakage; "
                         "raise the minimum category size, use fewer columns, or add formal privacy.")
        if priv["exact_match_excess"] > 0.01:
            flags.append(f"{priv['exact_match_rate']:.1%} of synthetic rows exactly match a training row, versus "
                         f"{priv['exact_match_baseline']:.1%} for unseen real rows: the excess suggests copying.")
        if auc is not None and auc > 0.75:
            flags.append(f"A classifier separates synthetic from real rows easily (AUC {auc:.2f}): high-order structure is missing.")
    if priv is None:
        status = "not tested"
    elif priv["auc"] >= 0.70 or priv["tpr_at_1pct_fpr"] >= 0.20 or priv["exact_match_excess"] > 0.05:
        status = "fail"
    elif priv["auc"] >= 0.60 or priv["tpr_at_1pct_fpr"] >= 0.05 or priv["exact_match_excess"] > 0.01:
        status = "warning"
    else:
        status = "no leakage found"
    if comp["query"]["within_tol"] is None:
        flags.append("No group was large enough to check business-style answers.")
    if grade == "low":
        flags.append("Fidelity is low: treat answers computed on synthetic data as unreliable.")
    return dict(overall=round(overall, 1), grade=grade, holdout=hold is not None, n_train=len(train),
                n_holdout=0 if hold is None else len(hold), privacy_status=status, c2st_auc=auc, c2st_score=c2,
                marginal_mean=comp["marginal_mean"], marginals=comp["marginals"], association_score=comp["association"],
                worst_pairs=comp["worst_pairs"], query=comp["query"], baseline=base, privacy=priv, flags=flags)


def _pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def render_report(res: dict) -> str:
    q, p, base = res["query"], res["privacy"], res["baseline"]
    where = (f"unseen real rows ({res['n_holdout']}) after training on {res['n_train']}" if res["holdout"]
             else "the training data itself (table too small to hold rows out)")
    L = ["# SynthLayer fidelity and privacy report", "",
         f"**Fidelity: {res['overall']}/100 ({res['grade']})** | **Privacy attacks: {res['privacy_status']}**", "",
         f"Measured against {where}.", "",
         "## Fidelity (higher is better)",
         f"- Column distributions: {_pct(res['marginal_mean'])}" + (f" (real-vs-real ceiling {_pct(base['marginal_mean'])})" if base else ""),
         f"- Relationships between columns: {_pct(res['association_score'])}" + (f" (ceiling {_pct(base['association'])})" if base else ""),
         f"- Business-style answers within {q.get('tol', 0.1):.0%} of real: {_pct(q['within_tol'])} of {q['n']} checks"
         + (f" (ceiling {_pct(base['query']['within_tol'])})" if base else ""),
         "- Can a model tell fake from real? "
         + ("not tested" if res["c2st_auc"] is None else f"AUC {res['c2st_auc']:.2f} (0.50 = cannot tell, 1.00 = trivial)"), ""]
    if p:
        L += ["## Privacy attacks (AUC 0.50 = attacker learns nothing)",
              f"- Membership attack, nearest-record: {p['auc_dcr']:.2f}",
              f"- Membership attack, density-ratio: {p['auc_density']:.2f}",
              f"- Attacker's true-positive rate at 1% false positives: {p['tpr_at_1pct_fpr']:.1%}",
              f"- Training rows vs unseen rows, distance to nearest synthetic row (ratio): {p['rdcr']:.2f} (below 1 hints at overfitting)",
              f"- Synthetic rows identical to a training row: {p['exact_match_rate']:.2%} (unseen real rows: {p['exact_match_baseline']:.2%})", ""]
    if res.get("backend_comparison"):
        L += ["## Generators compared (score = fidelity minus a penalty for membership leakage)"]
        for r in res["backend_comparison"]:
            if "error" in r:
                L.append(f"- {r['backend']}: could not be fitted ({r['error']})")
            else:
                L.append(f"- {r['backend']}{' (chosen)' if r['chosen'] else ''}: fidelity {r['overall']}/100 ({r['grade']}), "
                         f"classifier AUC {r['c2st_auc']:.2f}, single attacks: {r['privacy']}, shadow test: {r['shadow']} "
                         f"(effect {r['shadow_effect']:+.2f}), combined score {r['score']:.1f}")
        L.append("")
    if res["flags"]:
        L += ["## Warnings", *[f"- {f}" for f in res["flags"]], ""]
    L += ["## Weakest column relationships (real strength vs synthetic)"]
    L += [f"- {a} / {b}: {x:.2f} vs {y:.2f}" for a, b, x, y, _ in res["worst_pairs"]]
    L += ["", "## What this can and cannot show",
          "- The synthesiser used for these numbers was trained on 80% of your rows; the data you release is trained on all of them.",
          "- Rare categories are merged into 'OTHER' on purpose; for the tests, real values the synthetic data cannot contain are shown as 'OTHER' too.",
          "- 'Ceiling' = how well a second real sample matches. A synthetic score near the ceiling is as good as sampling noise allows.",
          "- Passing these attacks is evidence, not proof. A 2025 benchmark (Du & Li, CCS) found published membership attacks are often "
          "too weak to separate low from high leakage, so 'no leakage found' means these attacks failed, not that none exists.",
          "- Passing these attacks is evidence, not proof. Attacks can miss leakage (especially for rare records), and nothing here is a formal "
          "privacy guarantee. Do not describe the data as anonymous without independent testing and legal advice."]
    return "\n".join(L)
