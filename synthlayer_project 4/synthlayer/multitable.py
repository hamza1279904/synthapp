"""Linked tables (customers -> orders -> order_items).

How: each table is synthesised after its parent. A parent gets one extra hidden column per child table ("how many
child rows"); a child is generated *conditioned on* its synthetic parent's attributes, so
  * every foreign key points at a real synthetic parent (no orphans, by construction),
  * parent attributes shape their children (premium customers order more and spend more),
  * the number of children per parent follows the real pattern.
Supported: each child table has exactly one parent (a tree of tables: one-to-many links). Not supported:
many-to-many links, a table with two parents, several keys per link.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .engine import AskError, ask_loop, make_synthesizer, schema_text
from .fidelity import c2st, harmonise
from .profile import ColumnInfo, clean_numeric_text, profile_dataframe
from .synth import SynthConfig

CTX_MAX = 12
MODELLED = ("numeric", "datetime", "categorical")
SYSTEM_MULTI = (
    "You are a careful data analyst. Write ONE DuckDB SQL query that answers the user's question using the tables "
    "described. Join tables only on the listed relationships. Use only the listed tables and columns. The query must "
    "be a read-only SELECT (CTEs are fine). The sample rows are synthetic and only approximate the real tables, so do "
    "not hard-code literal values taken from the samples unless the question names them. "
    "Reply with only the SQL in a ```sql fenced block."
)


@dataclass(frozen=True)
class Link:
    child: str
    fk: str
    parent: str
    pk: str

    def __str__(self) -> str:
        return f"{self.child}.{self.fk} -> {self.parent}.{self.pk}"


def parse_link(text: str) -> Link:
    """'orders.customer_id -> customers.customer_id' (also accepts '=')."""
    left, right = [s.strip() for s in text.replace("=", "->").split("->")]
    (child, fk), (parent, pk) = left.rsplit(".", 1), right.rsplit(".", 1)
    return Link(child, fk, parent, pk)


def detect_links(tables: dict[str, pd.DataFrame]) -> list[Link]:
    """Guess one-to-many links: a unique column in one table that a same-named column elsewhere refers to."""
    best: dict[str, Link] = {}
    for parent, pdf in tables.items():
        for pk in pdf.columns:
            s = pdf[pk]
            if len(s) < 2 or s.isna().any() or not s.is_unique:
                continue
            keys = set(s)
            for child, cdf in tables.items():
                if child == parent or pk not in cdf.columns:
                    continue
                c = cdf[pk].dropna()
                if len(c) == 0 or c.isin(keys).mean() < 0.99:
                    continue
                if cdf[pk].is_unique and len(cdf) <= len(pdf):  # looks like the parent side too
                    continue
                if child not in best or len(pdf) < len(tables[best[child].parent]):
                    best[child] = Link(child, pk, parent, pk)
    return list(best.values())


class MultiTableLayer:
    def __init__(self, tables: dict[str, pd.DataFrame], links=None, config: SynthConfig | None = None,
                 purpose: str = "ai"):
        self.config, self.purpose = config, purpose
        self.real, self.notes = {}, []
        for k, v in tables.items():
            self.real[k], prep = clean_numeric_text(v.reset_index(drop=True))
            self.notes += [f"{k}: {p}" for p in prep]
        links = detect_links(self.real) if links is None else links
        self.links = [parse_link(x) if isinstance(x, str) else x for x in links]
        self._validate()
        self.profiles = {t: profile_dataframe(df) for t, df in self.real.items()}
        self.synthetic, self.generators = self._build(self.real)
        self._leak_values = self._collect_leak_values()
        self.schema = self._schema_text()
        self._fid = None

    # ------------------------------------------------------------------ setup
    def _validate(self) -> None:
        self.parent_of: dict[str, Link] = {}
        self.children: dict[str, list[Link]] = {t: [] for t in self.real}
        for l in self.links:
            for t, col in ((l.child, l.fk), (l.parent, l.pk)):
                if t not in self.real:
                    raise ValueError(f"Unknown table '{t}' in link {l}")
                if col not in self.real[t].columns:
                    raise ValueError(f"Table '{t}' has no column '{col}' (link {l})")
            if l.child in self.parent_of:
                raise ValueError(f"Table '{l.child}' has more than one parent; only one parent per table is supported")
            pk = self.real[l.parent][l.pk]
            if pk.isna().any() or not pk.is_unique:
                raise ValueError(f"{l.parent}.{l.pk} must be unique and complete to act as a key")
            self.parent_of[l.child] = l
            self.children[l.parent].append(l)
        self.order: list[str] = []
        while len(self.order) < len(self.real):
            ready = [t for t in self.real if t not in self.order and (t not in self.parent_of or self.parent_of[t].parent in self.order)]
            if not ready:
                raise ValueError("The links form a cycle")
            self.order.append(ready[0])
        for t in self.order:  # drop child rows without a valid parent (parents first, so the cleaning cascades)
            if t in self.parent_of:
                l = self.parent_of[t]
                ok = self.real[t][l.fk].isin(self.real[l.parent][l.pk])
                if (~ok).any():
                    self.notes.append(f"{(~ok).sum()} rows of '{t}' had no matching parent in '{l.parent}' and were left out.")
                    self.real[t] = self.real[t][ok].reset_index(drop=True)

    def _augment(self, tables: dict, t: str) -> pd.DataFrame:
        own = tables[t].copy()
        for l in self.children[t]:
            own[f"__n_{l.child}"] = own[l.pk].map(tables[l.child].groupby(l.fk).size()).fillna(0).astype(int)
        return own

    def _force_keys(self, prof: dict, df: pd.DataFrame, t: str) -> dict:
        for l in self.children[t]:  # primary keys are always replaced by fresh surrogates
            prof[l.pk] = ColumnInfo(l.pk, "identifier", str(df[l.pk].dtype), int(df[l.pk].nunique()), 0.0, "primary key")
        return prof

    # ------------------------------------------------------------------ build
    def _build(self, tables: dict[str, pd.DataFrame]):
        aug, prof, ctx, syn, gens = {}, {}, {}, {}, {}
        for t in self.order:
            a = self._augment(tables, t)
            pf = self._force_keys(profile_dataframe(a), a, t)
            aug[t], prof[t] = a, pf
            link = self.parent_of.get(t)
            if link is None:
                gens[t] = make_synthesizer("tree" if len(a) >= 800 else "copula", self.config).fit(a, pf)
                s = gens[t].sample()
            else:
                P, pcols = link.parent, ctx[link.parent]
                names = [f"{P}__{c}" for c in pcols]
                cr = aug[P][[link.pk] + pcols].rename(columns={**dict(zip(pcols, names)), link.pk: "__pk"})
                own = [c for c in a.columns if c != link.fk]
                wide = a.merge(cr, left_on=link.fk, right_on="__pk", how="inner")[names + own]
                wp = self._force_keys(profile_dataframe(wide), wide, t)
                for c, n in zip(pcols, names):  # context columns keep the parent's column types
                    wp[n] = replace(prof[P][c], name=n)
                gens[t] = make_synthesizer("tree", self.config).fit(wide, wp, skip=names)
                sp = syn[P]
                k = pd.to_numeric(sp[f"__n_{t}"], errors="coerce").fillna(0).clip(lower=0).round().astype(int).to_numpy()
                rep = np.repeat(np.arange(len(sp)), k)
                if len(rep) == 0:
                    s = pd.DataFrame({c: pd.Series(dtype=a[c].dtype) for c in a.columns})
                else:
                    known = sp.iloc[rep][pcols].reset_index(drop=True)
                    known.columns = names
                    out = gens[t].sample(known=known)
                    s = out[[c for c in own if c in out.columns]].copy()
                    s[link.fk] = sp[link.pk].to_numpy()[rep]
            syn[t] = s[[c for c in a.columns if c in s.columns]].reset_index(drop=True)
            skip = {link.fk} if link else set()
            skip |= {l.pk for l in self.children[t]}
            ctx[t] = [c for c in a.columns if pf[c].kind in MODELLED and c not in skip and not c.startswith("__n_")][:CTX_MAX]
        synthetic = {t: syn[t][[c for c in tables[t].columns if c in syn[t].columns]] for t in self.order}
        return synthetic, gens

    # ------------------------------------------------------------ evaluation
    def _modelled(self, t: str) -> list[str]:
        keys = {l.pk for l in self.children[t]} | ({self.parent_of[t].fk} if t in self.parent_of else set())
        return [c for c in self.real[t].columns if self.profiles[t][c].kind in MODELLED and c not in keys]

    def _wide(self, tables: dict, t: str):
        """Child rows joined to their parent's columns, plus the parent id of each row (used to keep rows of
        one parent in the same cross-validation fold)."""
        own, link = self._modelled(t), self.parent_of.get(t)
        if link is None:
            return tables[t][own].copy(), None
        pc = self._modelled(link.parent)[:CTX_MAX]
        pr = tables[link.parent][[link.pk] + pc].rename(columns={**{c: f"{link.parent}__{c}" for c in pc}, link.pk: "__pk"})
        w = tables[t][own + [link.fk]].merge(pr, left_on=link.fk, right_on="__pk", how="inner")
        return w.drop(columns=[link.fk, "__pk"]), w[link.fk].to_numpy()

    def fidelity(self) -> dict:
        if self._fid is None:
            self._fid = self._evaluate()
        return self._fid

    def _evaluate(self) -> dict:
        rng = np.random.default_rng(0)
        roots = [t for t in self.order if t not in self.parent_of]
        held = min(len(self.real[t]) for t in roots) >= 100
        if held:
            train, hold = {}, {}
            for t in self.order:
                df = self.real[t]
                if t in self.parent_of:
                    l = self.parent_of[t]
                    mask = df[l.fk].isin(set(train[l.parent][l.pk])).to_numpy()
                else:
                    mask = np.zeros(len(df), bool)
                    mask[rng.permutation(len(df))[: int(0.8 * len(df))]] = True
                train[t], hold[t] = df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)
            syn, _ = self._build(train)
        else:
            hold, syn = self.real, self.synthetic
        tables, flags = {}, []
        for t in self.order:
            (wr, gr), (ws, gs) = self._wide(hold, t), self._wide(syn, t)
            prof = profile_dataframe(wr)
            cols = [c for c in wr.columns if prof[c].kind in MODELLED and c in ws.columns]
            if len(wr) < 100 or len(ws) < 100 or not cols:
                tables[t] = dict(auc=None, score=None, n_real=len(wr), n_syn=len(ws))
                continue
            wr, ws = harmonise([wr], ws, prof, cols)[0], ws
            auc = c2st(wr, ws, prof, cols, groups_real=gr, groups_synth=gs)
            tables[t] = dict(auc=auc, score=100 * float(np.clip(2 * (1 - auc), 0, 1)), n_real=len(wr), n_syn=len(ws))
            if auc > 0.75:
                flags.append(f"'{t}': a classifier separates synthetic from real rows easily (AUC {auc:.2f}).")
        links = {}
        for l in self.links:
            a = hold[l.child].groupby(l.fk).size().reindex(hold[l.parent][l.pk]).fillna(0).to_numpy()
            b = syn[l.child].groupby(l.fk).size().reindex(syn[l.parent][l.pk]).fillna(0).to_numpy()
            orphans = float((~syn[l.child][l.fk].isin(syn[l.parent][l.pk])).mean()) if len(syn[l.child]) else 0.0
            links[str(l)] = dict(count_match=1 - float(ks_2samp(a, b).statistic) if len(a) and len(b) else None,
                                 real_mean=float(self.real[l.child].groupby(l.fk).size().reindex(self.real[l.parent][l.pk]).fillna(0).mean()),
                                 syn_mean=float(b.mean()) if len(b) else None,
                                 orphans=orphans)
            if orphans > 0:
                flags.append(f"{orphans:.1%} of '{l.child}' rows point at a parent that does not exist.")
            if links[str(l)]["count_match"] is not None and links[str(l)]["count_match"] < 0.9:
                flags.append(f"Rows per parent for {l}: distribution differs from the real one.")
        scores = [v["score"] for v in tables.values() if v["score"] is not None]
        overall = float(np.mean(scores)) if scores else float("nan")
        worst = min(scores) if scores else float("nan")
        grade = "high" if worst >= 70 and overall >= 85 else "moderate" if worst >= 50 and overall >= 70 else "low"
        if not held:
            flags.append("Tables too small to hold rows out: scores are optimistic.")
        flags.append("Membership/privacy attacks have not been run for linked tables; run them on each table separately.")
        return dict(overall=overall, grade=grade, holdout=held, tables=tables, links=links, flags=flags + self.notes)

    def report(self) -> str:
        f = self.fidelity()
        L = ["# SynthLayer report: linked tables", "",
             f"**Fidelity: {f['overall']:.1f}/100 ({f['grade']})** "
             f"({'scored on parent rows held out of training' if f['holdout'] else 'scored on the training data: optimistic'})", "",
             "## Per table: can a model tell synthetic from real? (rows joined to their parent's columns)"]
        for t, v in f["tables"].items():
            L.append(f"- {t}: " + ("not enough rows to test" if v["auc"] is None else f"AUC {v['auc']:.2f} (0.50 = cannot tell), score {v['score']:.0f}/100"))
        L += ["", "## Links"]
        for k, v in f["links"].items():
            cm = "n/a" if v["count_match"] is None else f"{v['count_match']:.0%}"
            L.append(f"- {k}: rows-per-parent distribution match {cm} (real mean {v['real_mean']:.2f}, synthetic {v['syn_mean']:.2f}); "
                     f"orphans {v['orphans']:.1%}")
        if f["flags"]:
            L += ["", "## Notes and warnings", *[f"- {x}" for x in f["flags"]]]
        return "\n".join(L)

    # ------------------------------------------------------------------- ask
    def _schema_text(self) -> str:
        parts = [schema_text(self.synthetic[t], self.profiles[t], table=t, n_sample=3) for t in self.order]
        rel = ["Relationships (many rows of the child table per row of the parent table):"] + [f"- {l}" for l in self.links]
        return "\n\n".join(parts + ["\n".join(rel)])

    def _collect_leak_values(self) -> list[str]:
        vals: list[str] = []
        for t, df in self.real.items():
            for c, info in self.profiles[t].items():
                if info.kind in ("identifier", "text") or any(c == l.pk or c == l.fk for l in self.links if t in (l.parent, l.child)):
                    v = df[c].dropna().astype(str).drop_duplicates().head(5000)
                    vals += [x for x in v if len(x) >= 5]
        return vals

    def leak_check(self, *texts: str) -> None:
        blob = "\n".join(texts)
        hits = [v for v in self._leak_values if v in blob]
        if hits:
            raise AskError(f"Blocked: outbound text contains {len(hits)} real identifier value(s).")

    def preview(self, question: str, glossary: str = "") -> tuple[str, str]:
        extra = f"\nBusiness rules / definitions:\n{glossary.strip()}\n" if glossary and glossary.strip() else ""
        user = f"{self.schema}{extra}\nQuestion: {question}"
        self.leak_check(SYSTEM_MULTI, user)
        return SYSTEM_MULTI, user

    def ask(self, question: str, llm, max_repairs: int = 2, glossary: str = ""):
        system, user = self.preview(question, glossary=glossary)
        return ask_loop(question, llm, system, user, self.real, self.synthetic, tuple(self.order), self.leak_check, max_repairs)
