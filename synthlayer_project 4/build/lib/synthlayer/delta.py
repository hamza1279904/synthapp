"""Model near-linear column pairs as base + difference.

Neither a copula (rank correlation capped below 1) nor a binned autoregressive tree can represent
"dropoff = pickup + 11 minutes" or "total = fare + tip": the tiny gap drowns in the wide range, and
about half of synthetic trips end before they start. We find such pairs (|Pearson| >= threshold),
let the generator model the *difference* instead, and add it back to the generated base column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .profile import ColumnInfo
from .synth import EPOCH, to_float


class DeltaWrapper:
    def __init__(self, base, threshold: float = 0.99):
        self.base, self.threshold = base, threshold

    def fit(self, df: pd.DataFrame, profile: dict[str, ColumnInfo], skip=()):
        self.profile, self.pairs, self.meta = profile, {}, {}
        cols = [c for c in df.columns if profile[c].kind in ("numeric", "datetime")]
        d2, p2 = df.copy(), dict(profile)
        X = {c: to_float(df[c], profile[c].kind) for c in cols}
        for i, j in enumerate(cols):
            best, ref = self.threshold, None
            for k in cols[:i]:
                ok = X[j].notna() & X[k].notna()
                if ok.sum() < 100 or (X[j].notna() & X[k].isna()).any():
                    continue
                r = abs(np.corrcoef(X[k][ok], X[j][ok])[0, 1])
                if r > best:
                    best, ref = r, k
            if ref is None:
                continue
            ok = X[j].notna()
            beta, alpha = np.polyfit(X[ref][ok], X[j][ok], 1)
            v = X[j][ok].to_numpy()
            head = v[:1000]
            is_int = profile[j].kind == "numeric" and bool(np.all(head % 1 == 0))
            self.pairs[j] = (ref, float(beta), float(alpha))
            self.meta[j] = dict(
                kind=profile[j].kind, is_int=is_int, lo=float(np.quantile(v, 0.005)), hi=float(np.quantile(v, 0.995)),
                decimals=0 if is_int or profile[j].kind != "numeric" else next(
                    (k for k in range(7) if np.allclose(np.round(head, k), head)), 6),
                date_only=profile[j].kind == "datetime" and bool(np.all(head % 86400 == 0)),
                fallback=float(np.nanmedian(X[ref])), has_null=bool(X[j].isna().any()))
            d2[j] = X[j] - (beta * X[ref] + alpha)
            p2[j] = ColumnInfo(j, "numeric", "float64", int(d2[j].nunique()), float(d2[j].isna().mean()))
        self.base.fit(d2, p2, skip=skip)
        return self

    def _forward(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        for j, (ref, beta, alpha) in self.pairs.items():
            if j in df.columns and ref in df.columns:
                xr = to_float(df[ref], self.profile[ref].kind).fillna(self.meta[j]["fallback"])
                d[j] = to_float(df[j], self.profile[j].kind) - (beta * xr + alpha)
        return d

    def sample(self, n: int | None = None, seed: int | None = None, known: pd.DataFrame | None = None) -> pd.DataFrame:
        s = self.base.sample(n, seed, self._forward(known) if known is not None else None)
        for j, (ref, beta, alpha) in self.pairs.items():  # column order: bases are rebuilt before dependants
            m = self.meta[j]
            xr = to_float(s[ref], self.profile[ref].kind).fillna(m["fallback"]).to_numpy()
            x = pd.to_numeric(s[j], errors="coerce").astype(float).to_numpy() + beta * xr + alpha
            x = np.clip(x, m["lo"], m["hi"])
            if m["kind"] == "datetime":
                d = EPOCH + pd.to_timedelta(x, unit="s")
                s[j] = pd.Series(d).dt.floor("D") if m["date_only"] else pd.Series(d)
            elif m["is_int"]:
                x = np.rint(x)
                s[j] = pd.array(x, dtype="Int64") if np.isnan(x).any() else x.astype("int64")
            else:
                s[j] = np.round(x, m["decimals"])
        return s


class FDWrapper:
    """Exact functional dependencies between categorical columns (zone -> borough, SKU -> category).

    The dependent column is not modelled at all: it is derived from its determinant after sampling, so
    the combination can never be impossible. Rare determinant values are merged into a bucket that keeps
    the parent ("OTHER (Queens)") instead of one global OTHER, so the dependent column survives the merge.
    """

    def __init__(self, base, min_count: int = 10, cap: int = 60, tol: float = 0.999):
        self.base, self.min_count, self.cap, self.tol = base, min_count, cap, tol

    def _label(self, parents) -> str:
        return "OTHER (" + "|".join(map(str, parents)) + ")"

    def fit(self, df: pd.DataFrame, profile: dict[str, ColumnInfo], skip=()):
        self.columns, self.deps, self.kept, self.lookup = list(df.columns), {}, {}, {}
        cats = [c for c in df.columns if profile[c].kind == "categorical"
                and not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        nun = {c: df[c].nunique() for c in cats}
        cand = []
        for B in cats:
            for A in cats:
                if A == B or nun[A] <= nun[B] or nun[B] < 2:
                    continue
                if (df[A].notna() != df[B].notna()).any():
                    continue
                sub = df[[A, B]].dropna()
                if len(sub) < 100:
                    continue
                cnt = sub.groupby([A, B]).size()
                if cnt.groupby(level=0).max().sum() / cnt.sum() >= self.tol:
                    cand.append((nun[A], B, A, cnt))
        used_det, used_dep = set(), set()
        for _, B, A, cnt in sorted(cand, key=lambda x: x[0]):
            if B in used_det or A in used_dep or B in used_dep:
                continue
            self.deps[B] = A
            used_det.add(A)
            used_dep.add(B)
            self.lookup[B] = {a: b for (a, b) in cnt.groupby(level=0).idxmax().values}
        d2, p2 = df.copy(), dict(profile)
        self.bucket: dict[str, dict] = {}
        for A in sorted(set(self.deps.values())):
            Bs = [b for b, a in self.deps.items() if a == A]
            freq = df[A].value_counts()
            kept = {v for v, c in freq.items() if c >= self.min_count}
            kept = set(list(freq.index[: self.cap])) & kept
            self.kept[A] = kept
            self.bucket[A] = {}
            d2[A] = self._merged(df, A, Bs)
            for v in d2[A].dropna().unique():
                if v not in kept:
                    self.bucket[A][v] = tuple(self._parse(v))
        for B in self.deps:
            d2 = d2.drop(columns=[B])
            p2.pop(B)
        self.fallback = {B: df[B].mode().iloc[0] for B in self.deps}
        self.base.fit(d2, p2, skip=skip)
        return self

    @staticmethod
    def _parse(label: str):
        return label[len("OTHER ("):-1].split("|")

    def _merged(self, df: pd.DataFrame, A: str, Bs: list[str]) -> pd.Series:
        keep = df[A].isin(self.kept[A]) | df[A].isna()
        lab = "OTHER (" + df[Bs[0]].astype(str)
        for b in Bs[1:]:
            lab = lab + "|" + df[b].astype(str)
        return df[A].where(keep, lab + ")")

    def canonical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the same rare-value merging to real rows (used so the tests compare like with like)."""
        out = df.copy()
        for A in sorted(set(self.deps.values())):
            out[A] = self._merged(out, A, [b for b, a in self.deps.items() if a == A])
        return out

    def _forward(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        for A in sorted(set(self.deps.values())):
            Bs = [b for b, a in self.deps.items() if a == A]
            if A in d.columns and all(b in d.columns for b in Bs):
                d[A] = self._merged(df, A, Bs)
        return d.drop(columns=[b for b in self.deps if b in d.columns])

    def sample(self, n: int | None = None, seed: int | None = None, known: pd.DataFrame | None = None) -> pd.DataFrame:
        s = self.base.sample(n, seed, self._forward(known) if known is not None else None)
        for B, A in self.deps.items():
            idx = [b for b, a in self.deps.items() if a == A].index(B)
            lk = self.lookup[B]
            vals = []
            for v in s[A]:
                if pd.isna(v):
                    vals.append(np.nan)
                elif v in lk:
                    vals.append(lk[v])
                elif v in self.bucket.get(A, {}):
                    vals.append(self.bucket[A][v][idx])
                else:
                    vals.append(self.fallback[B])
            s[B] = pd.Series(vals, index=s.index)
        s = s[[c for c in self.columns if c in s.columns]]
        if known is not None:  # provided values are kept exactly as given
            for c in known.columns:
                if c in s.columns:
                    s[c] = known[c].reset_index(drop=True).to_numpy()
        return s
