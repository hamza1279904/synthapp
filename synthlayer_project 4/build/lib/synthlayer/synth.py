"""Gaussian-copula synthesiser for mixed tabular data (runs locally on CPU).

Numeric and date columns keep their marginal shape (tails winsorised); categorical
columns keep their frequencies (rare categories merged); dependence between columns
is carried by a Gaussian copula. Identifier columns are replaced by surrogates.
This is a statistical model, not a formal privacy guarantee (no differential privacy).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from .latent import latent_correlation_matrix
from .profile import ColumnInfo, profile_dataframe

EPOCH = pd.Timestamp("1970-01-01")


@dataclass
class SynthConfig:
    min_category_count: int = 10   # categories rarer than this are merged
    clip_quantile: float = 0.005   # numeric tails are winsorised at this quantile
    seed: int | None = 42
    identifiers: str = "surrogate"  # "surrogate" | "drop"


def to_float(s: pd.Series, kind: str) -> pd.Series:
    if kind == "datetime":
        d = pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None)
        return (d - EPOCH).dt.total_seconds()
    return pd.to_numeric(s, errors="coerce").astype(float)


def _eta2(codes: np.ndarray, z: np.ndarray) -> float:
    m = ~np.isnan(z)
    if m.sum() < 30:
        return 0.0
    c, z = codes[m], z[m]
    tot = ((z - z.mean()) ** 2).sum()
    if tot <= 0:
        return 0.0
    cnt = np.bincount(c)
    mean = np.bincount(c, weights=z) / np.maximum(cnt, 1)
    return float((cnt * (mean - z.mean()) ** 2).sum() / tot)


def _centroid_order(codes: np.ndarray, counts: np.ndarray, others: dict[str, np.ndarray]) -> np.ndarray:
    K = len(counts)
    if K == 1 or not others:
        return np.argsort(-counts)
    cols = []
    for z in others.values():
        m = ~np.isnan(z)
        n_k = np.bincount(codes[m], minlength=K)
        cols.append(np.bincount(codes[m], weights=z[m], minlength=K) / np.maximum(n_k, 1))
    M = np.column_stack(cols)
    w = counts / counts.sum()
    Mc = M - (w[:, None] * M).sum(0)
    if np.abs(Mc).max() < 1e-3:
        return np.argsort(-counts)
    _, _, vt = np.linalg.svd(Mc * np.sqrt(w)[:, None], full_matrices=False)
    return np.argsort(Mc @ vt[0])


class CopulaSynthesizer:
    def __init__(self, config: SynthConfig | None = None):
        self.cfg = config or SynthConfig()

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, profile: dict[str, ColumnInfo] | None = None, skip=()):
        cfg = self.cfg
        self.profile = profile or profile_dataframe(df)
        self.n_rows = len(df)
        rng = np.random.default_rng(cfg.seed)
        self.models: dict[str, dict] = {}
        Z: dict[str, np.ndarray] = {}
        X: dict[str, np.ndarray] = {}

        for name, info in self.profile.items():
            if info.kind not in ("numeric", "datetime"):
                continue
            x = to_float(df[name], info.kind)
            valid = x.dropna()
            if len(valid) < 2:
                continue
            lo, hi = valid.quantile(cfg.clip_quantile), valid.quantile(1 - cfg.clip_quantile)
            clipped = valid.clip(lo, hi).to_numpy()
            head = valid.head(1000).to_numpy()
            is_int = bool(np.all(head % 1 == 0)) if info.kind == "numeric" else False
            decimals = 0
            if not is_int and info.kind == "numeric":
                decimals = next((d for d in range(7) if np.allclose(np.round(head, d), head)), 6)
            date_only = info.kind == "datetime" and bool(np.all(head % 86400 == 0))
            z = np.full(len(df), np.nan)
            u = (rankdata(valid.to_numpy(), method="average") - 0.5) / len(valid)
            z[x.notna().to_numpy()] = norm.ppf(u)
            Z[name] = z
            X[name] = x.to_numpy()
            self.models[name] = dict(
                strat=None, groups={}, kind=info.kind, values=np.sort(clipped), null_frac=float(x.isna().mean()),
                is_int=is_int, decimals=decimals, date_only=date_only, dtype=df[name].dtype,
            )

        poscodes: dict[str, np.ndarray] = {}   # category position in latent order (for the bridge estimator)
        state = {}
        for name, info in self.profile.items():
            if info.kind != "categorical":
                continue
            s = df[name]
            numeric_cat = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            vc = s.value_counts(dropna=True)
            frequent = [v for v, c in vc.items() if c >= cfg.min_category_count]
            if numeric_cat and frequent:
                fa = np.asarray(frequent, dtype=float)
                mapping = {v: (v if c >= cfg.min_category_count else frequent[int(np.argmin(np.abs(fa - float(v))))])
                           for v, c in vc.items()}
            else:
                mapping = {v: (v if c >= cfg.min_category_count else "OTHER") for v, c in vc.items()}
            s2 = s.map(lambda v: mapping.get(v, v) if not pd.isna(v) else v)
            codes, uniques = pd.factorize(s2, use_na_sentinel=False)
            state[name] = (codes, uniques, np.bincount(codes), numeric_cat, s.dtype)

        # Model each numeric column within the category that explains it best (conditional marginals)
        for name in [n for n, m in self.models.items() if m["kind"] != "categorical"]:
            best, best_c = 0.02, None
            for cname, (codes, _, counts, _, _) in state.items():
                if len(counts) <= 50:
                    e = _eta2(codes, Z[name])
                    if e > best:
                        best, best_c = e, cname
            if best_c is None:
                continue
            codes, x = state[best_c][0], X[name]
            zw, groups = Z[name].copy(), {}
            for g in range(len(state[best_c][2])):
                idx = np.where((codes == g) & ~np.isnan(x))[0]
                if len(idx) < 20:
                    continue
                v = x[idx]
                q = max(cfg.clip_quantile, min(0.05, 1.0 / len(v)))
                groups[g] = np.sort(np.clip(v, np.quantile(v, q), np.quantile(v, 1 - q)))
                zw[idx] = norm.ppf((rankdata(v) - 0.5) / len(v))
            if sum(len(v) for v in groups.values()) >= 0.8 * np.sum(~np.isnan(x)):
                Z[name] = zw
                self.models[name].update(strat=best_c, groups=groups)

        # Order each category set along the axis on which its category centroids differ most
        # across all other columns, then encode; two passes so every column sees all others.
        for _ in range(2 if len(state) > 0 else 0):
            for name, (codes, uniques, counts, numeric_cat, dtype) in state.items():
                others = {k: v for k, v in Z.items() if k != name}
                order = _centroid_order(codes, counts, others)
                p = counts[order] / counts.sum()
                cum = np.cumsum(p)
                pos = np.empty(len(order), dtype=int)
                pos[order] = np.arange(len(order))
                u = (cum - p)[pos[codes]] + rng.random(len(codes)) * p[pos[codes]]
                Z[name] = norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
                poscodes[name] = pos[codes]
                self.models[name] = dict(kind="categorical", cats=np.asarray(uniques, dtype=object)[order],
                                         cum=cum, order=order, dtype=dtype, numeric_cat=numeric_cat)

        self.names = list(Z)
        if not self.names:
            raise ValueError("No columns could be modelled (all columns look like identifiers or free text).")
        items = [(n, "cat", poscodes[n]) if self.models[n]["kind"] == "categorical" else (n, "num", Z[n])
                 for n in self.names]
        R = latent_correlation_matrix(items)  # Kendall-tau bridge estimator (see latent.py)
        w, V = np.linalg.eigh(R)
        R = (V * np.clip(w, 1e-6, None)) @ V.T
        d = np.sqrt(np.diag(R))
        self.L = np.linalg.cholesky(R / np.outer(d, d))
        self.order = [c for c in df.columns if c in self.models or (
            self.profile[c].kind == "identifier" and cfg.identifiers == "surrogate")]
        return self

    # --------------------------------------------------------------- sample
    def sample(self, n: int | None = None, seed: int | None = None, known: pd.DataFrame | None = None) -> pd.DataFrame:
        if known is not None:
            raise NotImplementedError("Conditional sampling needs the tree generator.")
        n = n or self.n_rows
        rng = np.random.default_rng((self.cfg.seed or 0) + 1 if seed is None else seed)
        U = norm.cdf(rng.standard_normal((n, len(self.names))) @ self.L.T)
        cols: dict[str, pd.Series | np.ndarray | list] = {}
        codes_s: dict[str, np.ndarray] = {}
        for j, name in enumerate(self.names):
            m = self.models[name]
            if m["kind"] != "categorical":
                continue
            idx = np.minimum(np.searchsorted(m["cum"], U[:, j], side="right"), len(m["cats"]) - 1)
            codes_s[name] = m["order"][idx]
            s = pd.Series(m["cats"][idx])
            if m["numeric_cat"]:
                s = pd.to_numeric(s, errors="coerce")
                try:
                    s = s.astype(m["dtype"])
                except (TypeError, ValueError):
                    pass
            cols[name] = s
        for j, name in enumerate(self.names):
            m, u = self.models[name], U[:, j]
            if m["kind"] == "categorical":
                continue
            if m["strat"]:
                v, rest = np.empty(n), np.ones(n, bool)
                for g, vals in m["groups"].items():
                    mask = codes_s[m["strat"]] == g
                    v[mask] = np.quantile(vals, u[mask])
                    rest &= ~mask
                v[rest] = np.quantile(m["values"], u[rest])
            else:
                v = np.quantile(m["values"], u)
            if m["is_int"]:
                v = np.rint(v)
            elif m["kind"] == "numeric":
                v = np.round(v, m["decimals"])
            v[rng.random(n) < m["null_frac"]] = np.nan
            if m["kind"] == "datetime":
                d = EPOCH + pd.to_timedelta(v, unit="s")
                cols[name] = pd.Series(d).dt.floor("D") if m["date_only"] else pd.Series(d)
            elif m["is_int"]:
                cols[name] = pd.array(v, dtype="Int64") if np.isnan(v).any() else v.astype("int64")
            else:
                cols[name] = v
        return pd.DataFrame({c: (cols[c] if c in cols else self._surrogate(c, n)) for c in self.order})

    def _surrogate(self, name: str, n: int):
        return surrogate_values(self.profile[name], name, n)


def surrogate_values(info: ColumnInfo, name: str, n: int):
    """Fake replacement values for an identifier column."""
    i, r = np.arange(1, n + 1), info.reason
    if "email" in r:
        return [f"user{k:06d}@example.com" for k in i]
    if "phone" in r:
        return [f"07000 {k:06d}" for k in i]
    if "iban" in r:
        return [f"GB00SYNT{k:012d}" for k in i]
    if "numeric" in info.dtype or "int" in info.dtype or "float" in info.dtype:
        return i
    if "name" in name.lower():
        return [f"Person {k:06d}" for k in i]
    return [f"{name}_{k:06d}" for k in i]
