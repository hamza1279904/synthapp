"""Autoregressive gradient-boosted-tree synthesiser.

After XGenB-AR (Achterberg, Haas, van Dijk & Spruit, 2026, arXiv:2603.06904):
  * columns are generated one at a time in a fixed order, each conditioned on all earlier ones,
    so interactions among three or more columns are learned (a copula cannot do this);
  * categorical columns: a multi-class boosted-tree classifier, sampled from its probabilities;
  * numeric columns: values are cut into equal-count rank bins; a binary tree of small classifiers
    ("hierarchical classification") picks the bin; the value is then drawn from the bin's
    interpolated empirical quantile function (EQF);
  * low capacity (30 rounds, depth 3) to limit memorising individual rows.
Uses scikit-learn's HistGradientBoostingClassifier instead of XGBoost (no extra dependency);
this substitution is not covered by the paper, so quality is measured, not assumed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .profile import ColumnInfo, profile_dataframe
from .synth import EPOCH, SynthConfig, surrogate_values, to_float

MIN_NODE_ROWS = 40


class TreeSynthesizer:
    def __init__(self, config: SynthConfig | None = None, rounds: int = 30, depth: int = 3, height: int = 5,
                 max_categories: int = 64, max_train_rows: int = 100_000, learning_rate: float = 0.3,
                 early_stop_classes: int = 1, calib_mix: float = 0.0, calib_iters: int = 30,
                 smart_order: bool = False):
        self.cfg = config or SynthConfig()
        self.rounds, self.depth, self.height = rounds, depth, height
        self.max_categories, self.max_train_rows, self.lr = max_categories, max_train_rows, learning_rate
        self.early_stop_classes, self.calib_mix, self.calib_iters = early_stop_classes, calib_mix, calib_iters
        self.smart_order = smart_order

    @staticmethod
    def _order_cols(df: pd.DataFrame, profile: dict[str, ColumnInfo], cols: list[str]) -> list[str]:
        """Order columns so low-cardinality categorical drivers come first, followed by strongly
        associated columns (reduces autoregressive error accumulation without adding model capacity)."""
        if len(cols) <= 2:
            return cols
        sample = df[cols].sample(min(len(df), 3000), random_state=0)
        num_rep = {}
        for c in cols:
            if profile[c].kind in ("numeric", "datetime"):
                num_rep[c] = to_float(sample[c], profile[c].kind).rank(pct=True)
            else:
                num_rep[c] = pd.Series(pd.factorize(sample[c].astype(str))[0], index=sample.index, dtype=float)
        mat = pd.DataFrame(num_rep).corr().abs().fillna(0.0)
        def _key(c: str):
            kind_rank = 0 if (profile[c].kind == "categorical" and profile[c].n_unique <= 20) else 1
            strength = float(mat[c].sum() - 1.0)
            return (kind_rank, -strength)
        return sorted(cols, key=_key)

    # ------------------------------------------------------------------ helpers
    def _clf(self, X: np.ndarray, y: np.ndarray, mask: list[bool]):
        if len(y) < MIN_NODE_ROWS or len(np.unique(y)) < 2:
            return None
        # early stopping on a validation split stops the trees fitting noise (spurious dependence on the context);
        # it needs enough rows, and at least a few of every class so the split can be stratified
        classes, counts = np.unique(y, return_counts=True)
        many = len(classes) > self.early_stop_classes and len(y) >= 300 and counts.min() >= 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return HistGradientBoostingClassifier(
                max_iter=self.rounds, max_depth=self.depth, learning_rate=self.lr, min_samples_leaf=20,
                categorical_features=mask if any(mask) else None, early_stopping=bool(many),
                validation_fraction=0.15, n_iter_no_change=3, random_state=self.cfg.seed).fit(X, y)

    def _encode_cat(self, s: pd.Series):
        numeric_cat = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        vc = s.value_counts(dropna=True)
        keep = [v for v, c in vc.items() if c >= self.cfg.min_category_count][: self.max_categories]
        if numeric_cat and keep:
            ka = np.asarray(keep, dtype=float)
            mapping = {v: (v if v in set(keep) else keep[int(np.argmin(np.abs(ka - float(v))))]) for v in vc.index}
        else:
            kset = set(keep)
            mapping = {v: (v if v in kset else "OTHER") for v in vc.index}
        s2 = s.map(lambda v: mapping.get(v, v) if not pd.isna(v) else v)
        codes, uniques = pd.factorize(s2, use_na_sentinel=False)
        return codes, np.asarray(uniques, dtype=object), numeric_cat

    @staticmethod
    def _prior_correct(proba: np.ndarray, prior: np.ndarray, iters: int = 30, mix: float = 0.0) -> np.ndarray:
        """Boosted multi-class probabilities are poorly calibrated when there are many classes and few
        shallow trees. Rescale classes so the batch average matches the known class frequencies."""
        prior = prior / prior.sum()
        p = np.clip((1 - mix) * proba + mix * prior, 1e-9, None)
        for _ in range(iters):
            p = p * (prior / p.mean(0))
            p /= p.sum(1, keepdims=True)
        return p

    def _build(self, lo, hi, rows, bins, F, mask):
        """Binary meta-tree over bins [lo, hi); returns a leaf bin id (int) or a node dict."""
        if hi - lo == 1:
            return lo
        mid = (lo + hi) // 2
        y = bins[rows] >= mid
        node = dict(clf=self._clf(F[rows], y, mask), p=float(y.mean()) if len(y) else 0.5)
        node["left"] = self._build(lo, mid, rows[~y], bins, F, mask)
        node["right"] = self._build(mid, hi, rows[y], bins, F, mask)
        return node

    def _descend(self, node, X, rows, out, rng):
        if isinstance(node, (int, np.integer)):
            out[rows] = node
            return
        if len(rows) == 0:
            return
        p = node["clf"].predict_proba(X[rows])[:, 1] if node["clf"] is not None else node["p"]
        right = rng.random(len(rows)) < p
        self._descend(node["left"], X, rows[~right], out, rng)
        self._descend(node["right"], X, rows[right], out, rng)

    # ---------------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame, profile: dict[str, ColumnInfo] | None = None, skip=()):
        cfg = self.cfg
        self.profile = profile or profile_dataframe(df)
        cols = [c for c in df.columns if self.profile[c].kind in ("numeric", "datetime", "categorical")]
        self.cols = self._order_cols(df, self.profile, cols) if (self.smart_order and not skip) else cols
        if not self.cols:
            raise ValueError("No columns could be modelled (all columns look like identifiers or free text).")
        self.n_rows, n, d = len(df), len(df), len(self.cols)
        rng = np.random.default_rng(cfg.seed)
        tr = rng.choice(n, self.max_train_rows, replace=False) if n > self.max_train_rows else np.arange(n)
        E = np.full((n, d), np.nan)
        self.models: dict[str, dict] = {}
        for j, c in enumerate(self.cols):
            info = self.profile[c]
            if info.kind == "categorical":
                codes, cats, numeric_cat = self._encode_cat(df[c])
                E[:, j] = codes
                self.models[c] = dict(kind="cat", cats=cats, numeric_cat=numeric_cat, dtype=df[c].dtype,
                                      freq=np.bincount(codes) / n, clf=None)
            else:
                x = to_float(df[c], info.kind).to_numpy()
                E[:, j] = x
                v = x[~np.isnan(x)]
                lo, hi = np.quantile(v, cfg.clip_quantile), np.quantile(v, 1 - cfg.clip_quantile)
                head = v[:1000]
                is_int = info.kind == "numeric" and bool(np.all(head % 1 == 0))
                dec = 0 if is_int or info.kind != "numeric" else next(
                    (k for k in range(7) if np.allclose(np.round(head, k), head)), 6)
                self.models[c] = dict(kind=info.kind, values=np.sort(np.clip(v, lo, hi)), lo=lo, hi=hi,
                                      null_frac=float(np.isnan(x).mean()), is_int=is_int, decimals=dec,
                                      date_only=info.kind == "datetime" and bool(np.all(head % 86400 == 0)),
                                      null_clf=None, tree=None, bin_vals=None)
        cat_flags = [self.models[c]["kind"] == "cat" for c in self.cols]
        for j, c in enumerate(self.cols):
            if j == 0 or c in skip:
                continue
            m, F, mask = self.models[c], E[tr, :j], cat_flags[:j]
            if m["kind"] == "cat":
                m["clf"] = self._clf(F, E[tr, j].astype(int), mask)
                continue
            x = E[tr, j]
            valid = ~np.isnan(x)
            m["null_clf"] = self._clf(F, ~valid, mask) if (~valid).sum() >= 20 else None
            Fv, xv = F[valid], x[valid]
            if len(xv) < 2 * MIN_NODE_ROWS:
                continue
            H = int(min(self.height, max(1, np.floor(np.log2(len(xv) / MIN_NODE_ROWS)))))
            B = 2 ** H
            order = np.lexsort((rng.random(len(xv)), xv))  # rank with random tie-breaking
            ranks = np.empty(len(xv), int)
            ranks[order] = np.arange(len(xv))
            bins = (ranks * B) // len(xv)
            xc = np.clip(xv, m["lo"], m["hi"])
            m["bin_vals"] = [np.sort(xc[bins == b]) for b in range(B)]
            m["tree"] = self._build(0, B, np.arange(len(xv)), bins, Fv, mask)
        self.order = [c for c in df.columns if c in self.models or (
            self.profile[c].kind == "identifier" and cfg.identifiers == "surrogate")]
        return self

    # ------------------------------------------------------------------- sample
    def _encode_known(self, m: dict, s: pd.Series) -> np.ndarray:
        """Turn provided values into this model's internal codes (unseen categories -> OTHER / nearest)."""
        if m["kind"] != "cat":
            return to_float(s, m["kind"]).to_numpy()
        lookup, nan_code = {}, None
        for i, v in enumerate(m["cats"]):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                nan_code = i
            else:
                lookup.setdefault(v, i)
        other = lookup.get("OTHER", int(np.argmax(m["freq"])))
        numeric = [(v, i) for v, i in lookup.items() if m["numeric_cat"] and isinstance(v, (int, float, np.number))]
        cache, out = {}, np.empty(len(s))
        for k, v in enumerate(s):
            key = "__nan__" if pd.isna(v) else v
            if key not in cache:
                if pd.isna(v):
                    cache[key] = nan_code if nan_code is not None else other
                elif v in lookup:
                    cache[key] = lookup[v]
                elif numeric:
                    cache[key] = min(numeric, key=lambda vi: abs(vi[0] - float(v)))[1]
                else:
                    cache[key] = other
            out[k] = cache[key]
        return out

    def sample(self, n: int | None = None, seed: int | None = None, known: pd.DataFrame | None = None) -> pd.DataFrame:
        """known: values for the FIRST k columns (same order); the rest are generated conditioned on them."""
        k = 0
        if known is not None:
            known = known.reset_index(drop=True)
            k = known.shape[1]
            if list(known.columns) != self.cols[:k]:
                raise ValueError(f"Known columns must be the first columns of the table, in order; expected {self.cols[:k]}")
            n = len(known)
        n = n or self.n_rows
        rng = np.random.default_rng((self.cfg.seed or 0) + 1 if seed is None else seed)
        E = np.full((n, len(self.cols)), np.nan)
        for j, c in enumerate(self.cols):
            m, X = self.models[c], E[:, :j]
            if j < k:
                E[:, j] = self._encode_known(m, known[c])
                continue
            if m["kind"] == "cat":
                if m["clf"] is None:
                    proba, classes = np.tile(m["freq"], (n, 1)), np.arange(len(m["freq"]))
                else:
                    proba, classes = m["clf"].predict_proba(X), m["clf"].classes_
                proba = self._prior_correct(proba, m["freq"][classes], self.calib_iters, self.calib_mix)
                idx = np.minimum((proba.cumsum(1) < rng.random(n)[:, None]).sum(1), proba.shape[1] - 1)
                E[:, j] = classes[idx]
                continue
            if j > 0 and m["null_clf"] is not None:
                p_null = m["null_clf"].predict_proba(X)[:, 1]
            else:
                p_null = m["null_frac"]
            is_null = rng.random(n) < p_null
            rows = np.where(~is_null)[0]
            if j == 0 or m["tree"] is None:
                x = np.quantile(m["values"], rng.random(len(rows)))
            else:
                bins = np.zeros(len(rows), int)
                self._descend(m["tree"], X[rows], np.arange(len(rows)), bins, rng)
                x = np.empty(len(rows))
                for b, vals in enumerate(m["bin_vals"]):
                    sel = bins == b
                    if sel.any():
                        x[sel] = np.quantile(vals, rng.random(sel.sum()))
            if m["is_int"]:
                x = np.rint(x)
            elif m["kind"] == "numeric":
                x = np.round(x, m["decimals"])
            elif m["date_only"]:
                x = np.floor(x / 86400) * 86400
            E[rows, j] = x
        out = {}
        for j, c in enumerate(self.cols):
            m, v = self.models[c], E[:, j]
            if m["kind"] == "cat":
                s = pd.Series(m["cats"][v.astype(int)])
                if m["numeric_cat"]:
                    s = pd.to_numeric(s, errors="coerce")
                    try:
                        s = s.astype(m["dtype"])
                    except (TypeError, ValueError):
                        pass
                out[c] = s
            elif m["kind"] == "datetime":
                out[c] = pd.Series(EPOCH + pd.to_timedelta(v, unit="s"))
            elif m["is_int"]:
                out[c] = pd.array(v, dtype="Int64") if np.isnan(v).any() else v.astype("int64")
            else:
                out[c] = v
        for c in (known.columns if known is not None else []):
            out[c] = known[c]
        return pd.DataFrame({c: (out[c] if c in out else surrogate_values(self.profile[c], c, n)) for c in self.order})
