"""PrivacyLayer: profile -> synthesise locally -> AI writes SQL on synthetic -> run on real locally."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .delta import DeltaWrapper, FDWrapper
from .fidelity import MIN_ROWS_FOR_HOLDOUT, evaluate, render_report
from .shadow import render_shadow, shadow_test
from .profile import clean_numeric_text, profile_dataframe
from .sqlguard import SQLRejected, run_sql, validate_sql
from .synth import CopulaSynthesizer, SynthConfig
from .tree import TreeSynthesizer

SYSTEM = (
    "You are a careful data analyst. Write ONE DuckDB SQL query that answers the user's question about the "
    "table `data`. Use only the columns listed. The query must be a read-only SELECT (CTEs are fine). "
    "The sample rows are synthetic and only approximate the real table, so do not hard-code literal values "
    "taken from the sample unless the question names them. Reply with only the SQL in a ```sql fenced block."
)


class AskError(RuntimeError):
    pass


@dataclass
class AskResult:
    question: str
    sql: str
    real: pd.DataFrame
    synthetic: pd.DataFrame
    comparison: dict
    attempts: list = field(default_factory=list)


def _sql_type(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        return "TIMESTAMP"
    if pd.api.types.is_bool_dtype(s):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(s):
        return "BIGINT"
    if pd.api.types.is_float_dtype(s):
        return "DOUBLE"
    return "VARCHAR"


def schema_text(synth: pd.DataFrame, profile, table: str = "data", n_sample: int = 5) -> str:
    ddl_cols = [f"  {c} {_sql_type(synth[c])}" for c in synth.columns]
    lines = [f"CREATE TABLE {table} (\n" + ",\n".join(ddl_cols) + "\n);", "",
             f"Column notes for `{table}` (statistics below come from the SYNTHETIC table):"]
    for c in synth.columns:
        s, info = synth[c], profile[c]
        extra = ""
        if info.kind in ("numeric", "datetime"):
            extra = f" range {s.min()} .. {s.max()}"
        elif info.kind == "categorical" and s.nunique() <= 20:
            extra = " values: " + ", ".join(map(str, sorted(s.dropna().unique(), key=str)))
        elif info.kind == "identifier":
            extra = " (identifier)"
        lines.append(f"- {c} [{info.kind}]{extra}")
    lines += ["", f"Sample rows of `{table}` (synthetic):", synth.head(n_sample).to_csv(index=False)]
    return "\n".join(lines)


def build_prompt(question: str, schema: str, glossary: str = "") -> tuple[str, str]:
    extra = f"\nBusiness rules / definitions:\n{glossary.strip()}\n" if glossary and glossary.strip() else ""
    return SYSTEM, f"{schema}{extra}\nQuestion: {question}"


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


def compare_results(real: pd.DataFrame, synth: pd.DataFrame, tol: float = 0.10) -> dict:
    """How different are the answers on real vs synthetic data?"""
    if list(real.columns) != list(synth.columns):
        return dict(comparable=False, note="Result columns differ between real and synthetic runs.")
    nums = [c for c in real.columns if pd.api.types.is_numeric_dtype(real[c])]
    keys = [c for c in real.columns if c not in nums]
    if not nums:
        return dict(comparable=False, note="No numeric columns to compare.")
    if keys:
        r, s = real.copy(), synth.copy()
        for k in keys:
            if pd.api.types.is_datetime64_any_dtype(r[k]) or pd.api.types.is_datetime64_any_dtype(s[k]):
                r_dt = pd.to_datetime(r[k], errors="coerce")
                s_dt = pd.to_datetime(s[k], errors="coerce")
                r[k] = r_dt.dt.strftime("%Y-%m-%d %H:%M:%S").fillna(r[k].astype(str))
                s[k] = s_dt.dt.strftime("%Y-%m-%d %H:%M:%S").fillna(s[k].astype(str))
            else:
                r[k] = r[k].astype(str)
                s[k] = s[k].astype(str)
        m = r.merge(s, on=keys, how="outer", suffixes=("_r", "_s"))
        missing = int(m[[f"{nums[0]}_r", f"{nums[0]}_s"]].isna().any(axis=1).sum())
    else:
        if len(real) != len(synth):
            return dict(comparable=False, note="Different number of result rows.")
        m = pd.concat([real[nums].add_suffix("_r"), synth[nums].add_suffix("_s")], axis=1)
        missing = 0
    errs = []
    for c in nums:
        a, b = m[f"{c}_r"].astype(float), m[f"{c}_s"].astype(float)
        scale = np.maximum(a.abs(), 0.1 * (a.abs().mean() or 1e-9))
        errs.append(((a - b).abs() / scale).fillna(1.0))
    e = pd.concat(errs, axis=1).to_numpy().ravel()
    med, mx = float(np.median(e)), float(e.max())
    verdict = "close" if mx <= tol else "moderate" if med <= tol else "differs"
    return dict(comparable=True, median_rel_diff=med, max_rel_diff=mx, groups_missing=missing, verdict=verdict,
                note={"close": "Synthetic and real answers agree within tolerance.",
                      "moderate": "Most values agree, some differ: trust the real result, not the synthetic one.",
                      "differs": "Answers differ noticeably: synthetic data is not reliable for this question."}[verdict])



def ask_loop(question, llm, system, user, real, synthetic, allowed, leak_check, max_repairs=2) -> AskResult:
    """The AI sees only schema + synthetic rows. Its SQL is checked, tested on SYNTHETIC data (errors from that
    run may go back to the AI), then run locally on the REAL data (its result and errors never leave)."""
    attempts, text = [], llm.complete(system, user)
    for attempt in range(max_repairs + 1):
        sql = extract_sql(text)
        try:
            safe = validate_sql(sql, allowed_tables=allowed)
            synth_res = run_sql(synthetic, safe)
            break
        except Exception as e:
            attempts.append((sql, str(e)))
            if attempt == max_repairs:
                raise AskError(f"The AI could not produce a valid query: {e}") from e
            fix = f"{user}\n\nYour previous SQL:\n{sql}\nError when tested on synthetic data: {e}\nReturn corrected SQL."
            leak_check(fix)
            text = llm.complete(system, fix)
    try:
        real_res = run_sql(real, safe)
    except Exception as e:
        raise AskError(f"Query worked on synthetic data but failed on real data: {e}") from e
    return AskResult(question, safe, real_res, synth_res, compare_results(real_res, synth_res), attempts)


BACKENDS = {"copula": CopulaSynthesizer, "tree": TreeSynthesizer}


def make_synthesizer(name: str, config: SynthConfig | None):
    """A generator wrapped so that exact categorical dependencies are derived and near-linear numeric
    pairs are modelled as base + difference."""
    cfg = config or SynthConfig()
    return FDWrapper(DeltaWrapper(BACKENDS[name](config)), min_count=cfg.min_category_count)


class PrivacyLayer:
    """backend: "copula" (fast, simple), "tree" (boosted trees, captures interactions) or "auto"
    (fit both on 80% of the rows, keep the one that scores best on the 20% held out)."""

    def __init__(self, real: pd.DataFrame, config: SynthConfig | None = None, n_rows: int | None = None,
                 backend: str = "auto", purpose: str = "ai", privacy_weight: float | None = None):
        """purpose "ai": the synthetic table stays on this computer and the cloud AI only sees the column list,
        value ranges and 5 sample rows, so fidelity matters most (small leakage penalty; only strong leakage
        disqualifies a generator). purpose "share": the synthetic table will be exported or shared, so leakage
        is penalised heavily and moderate leakage disqualifies a generator."""
        if purpose not in ("ai", "share"):
            raise ValueError('purpose must be "ai" or "share"')
        self.purpose = purpose
        self.privacy_weight = privacy_weight if privacy_weight is not None else (5.0 if purpose == "ai" else 40.0)
        self._shadow = None
        self.real, self.prep_notes = clean_numeric_text(real.reset_index(drop=True))
        self.config = config
        self.profile = profile_dataframe(self.real)
        self._fid, self.comparison = None, []
        self._split = None
        if len(self.real) >= MIN_ROWS_FOR_HOLDOUT:
            idx = np.random.default_rng(0).permutation(len(self.real))
            cut = int(0.8 * len(idx))
            self._split = (self.real.iloc[idx[:cut]], self.real.iloc[idx[cut:]])
        if backend == "auto":
            backend = self._choose_backend() if self._split else "copula"
        self.backend = backend
        self.synthesizer = make_synthesizer(backend, config).fit(self.real, self.profile)
        self.synthetic = self.synthesizer.sample(n_rows)
        self.schema = schema_text(self.synthetic, self.profile)
        self._leak_values = self._collect_leak_values()
        self.share_approved = False
        if self.purpose == "share":
            fid = self.fidelity()
            sh = self._shadow or self.shadow_test(deep=False)
            self.share_approved = (
                fid.get("privacy_status") != "fail"
                and sh.get("status") not in ("moderate leakage", "strong leakage")
            )

    def _evaluate_backend(self, name: str) -> dict:
        if self._split is None:
            gen = make_synthesizer(name, self.config).fit(self.real, self.profile)
            res = evaluate(self.real, None, gen.sample(len(self.real)), self.profile, canon=gen.canonical)
        else:
            train, hold = self._split
            gen = make_synthesizer(name, self.config).fit(train, self.profile)
            res = evaluate(train, hold, gen.sample(len(train)), self.profile, canon=gen.canonical)
        res["backend"] = name
        return res

    def _model_cols(self, frame: pd.DataFrame) -> list[str]:
        return [c for c in frame.columns if self.profile[c].kind in ("numeric", "datetime", "categorical")]

    def shadow_test(self, deep: bool = True, backend: str | None = None) -> dict:
        """Train many generators on random halves of the real data and test whether records sit closer
        to the synthetic data when they were in the training half. deep=False is the quicker version."""
        name = backend or self.backend
        kw = dict(n_shadow=12 if name == "copula" else 8, n_targets=200, n_perm=500, max_rows=3000) if deep else \
            dict(n_shadow=10 if name == "copula" else 8, n_targets=150, n_perm=200, max_rows=2000)
        res = shadow_test(self.real, self.profile, lambda: make_synthesizer(name, self.config),
                          self._model_cols(self.real), **kw)
        if deep and name == getattr(self, "backend", None):
            self._shadow = res
        return res

    def _choose_backend(self) -> str:
        """Fit each generator on 80% of the rows; judge fidelity on the 20% held out AND membership leakage
        with shadow models. score = fidelity - privacy_weight * leakage effect; leakers lose."""
        results, shadows, seconds = {}, {}, {}
        for name in BACKENDS:
            try:
                t0 = time.time()
                res, sh = self._evaluate_backend(name), self.shadow_test(deep=False, backend=name)
                results[name], shadows[name], seconds[name] = res, sh, time.time() - t0
            except Exception as e:  # a generator that cannot handle this table is simply not a candidate
                self.comparison.append(dict(backend=name, error=str(e)[:120]))
        if not results:
            raise RuntimeError("No generator could be fitted to this table: " + "; ".join(
                f"{c['backend']}: {c['error']}" for c in self.comparison))
        score = {k: results[k]["overall"] - self.privacy_weight * max(0.0, shadows[k]["mean_effect"]) for k in results}
        blocked = ("strong leakage",) if self.purpose == "ai" else ("moderate leakage", "strong leakage")
        bad = lambda k: results[k]["privacy_status"] == "fail" or shadows[k]["status"] in blocked
        ok = [k for k in results if not bad(k)] or list(results)
        best = max(ok, key=lambda k: score[k] - (1.0 if k != "copula" else 0.0))  # near-ties go to the simpler model
        self.comparison += [dict(backend=k, overall=v["overall"], grade=v["grade"], c2st_auc=v["c2st_auc"],
                                 association=v["association_score"], within_tol=v["query"]["within_tol"],
                                 privacy=v["privacy_status"], shadow=shadows[k]["status"],
                                 shadow_effect=shadows[k]["mean_effect"], score=score[k], seconds=seconds[k],
                                 chosen=(k == best)) for k, v in results.items()]
        self._fid = results[best]
        return best

    def fidelity(self) -> dict:
        if self._fid is None:
            self._fid = self._evaluate_backend(self.backend)
        self._fid["backend_comparison"] = self.comparison
        return self._fid

    def report(self) -> str:
        r = render_report(self.fidelity())
        if self.prep_notes:
            r += "\n\n## Data preparation\n" + "\n".join(f"- {n}" for n in self.prep_notes)
        return r + ("\n\n" + render_shadow(self._shadow) if self._shadow else "")

    @staticmethod
    def _norm_val(x: str) -> str:
        s = x.strip()
        if re.fullmatch(r"\d+\.0+", s):
            s = s.split(".")[0]
        return re.sub(r"\s+", " ", s).lower()

    def _collect_leak_values(self) -> tuple[set[str], set[str], set[str]]:
        text_vals: set[str] = set()
        compact_vals: set[str] = set()
        num_ids: set[str] = set()
        for c, info in self.profile.items():
            if info.kind in ("identifier", "text"):
                for raw in self.real[c].dropna().astype(str).drop_duplicates():
                    nv = self._norm_val(raw)
                    if not nv:
                        continue
                    if nv.isdigit():
                        if len(nv) >= 6:
                            num_ids.add(nv)
                    elif len(nv) >= 4:
                        text_vals.add(nv)
                        comp = re.sub(r"[\s().-]", "", nv)
                        if len(comp) >= 7 and any(ch.isdigit() for ch in comp):
                            compact_vals.add(comp)
        return text_vals, compact_vals, num_ids

    def leak_check(self, *texts: str) -> None:
        raw_blob = "\n".join(texts)
        norm_blob = re.sub(r"\s+", " ", raw_blob).lower()
        comp_blob = re.sub(r"[\s().-]", "", norm_blob)
        text_vals, compact_vals, num_ids = self._leak_values
        hits = [v for v in text_vals if v in norm_blob]
        if not hits and compact_vals:
            hits = [v for v in compact_vals if v in comp_blob]
        if not hits and num_ids:
            tokens = set(re.findall(r"(?<!\d)\d{6,}(?!\d)", raw_blob))
            hits = list(tokens & num_ids)
        if hits:
            raise AskError(f"Blocked: outbound text contains {len(hits)} real identifier value(s).")

    def preview(self, question: str, glossary: str = "") -> tuple[str, str]:
        system, user = build_prompt(question, self.schema, glossary)
        self.leak_check(system, user)
        return system, user

    def ask(self, question: str, llm, max_repairs: int = 2, glossary: str = "") -> AskResult:
        system, user = self.preview(question, glossary)
        return ask_loop(question, llm, system, user, self.real, self.synthetic, ("data",), self.leak_check, max_repairs)
