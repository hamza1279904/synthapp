"""Plain-English data check: is this table ready, and what will SynthLayer do with each column?"""
from __future__ import annotations

import pandas as pd

from .profile import clean_numeric_text, profile_dataframe

EXPLAIN = {
    "numeric": "number: its shape and links to other columns are learned",
    "datetime": "date/time: learned like a number",
    "categorical": "category: value frequencies and links to other columns are learned",
    "identifier": "identifier or personal data: replaced by fake values, never learned",
    "text": "free text: left out (cannot be made safe automatically)",
}


def check_table(df: pd.DataFrame, name: str = "table") -> dict:
    df, prep = clean_numeric_text(df)
    prof = profile_dataframe(df)
    cols, warn, problems = [], [], []
    for c, i in prof.items():
        note = EXPLAIN[i.kind] + (f" ({i.reason})" if i.reason else "")
        if i.kind == "categorical":
            note += f"; {i.n_unique} distinct value" + ("" if i.n_unique == 1 else "s")
        cols.append(dict(name=c, kind=i.kind, note=note))
    n, k = len(df), df.shape[1]
    modelled = [c for c, i in prof.items() if i.kind in ("numeric", "datetime", "categorical")]
    if not modelled:
        problems.append("Nothing can be modelled: every column looks like an identifier or free text.")
    elif len(modelled) < 2:
        warn.append("Only one column can be modelled, so there are no relationships to learn.")
    if n < 100:
        problems.append(f"Only {n} rows: too few for useful synthetic data.")
    elif n < 300:
        warn.append(f"Only {n} rows: quality and privacy tests cannot hold rows out, so scores will be optimistic.")
    elif n < 900:
        warn.append(f"{n} rows: the simple (copula) generator will probably be chosen; fine, but interactions are harder to learn.")
    if n > 200_000:
        warn.append(f"{n:,} rows: the generator learns from a 100,000-row sample to stay fast.")
    if k > 40:
        warn.append(f"{k} columns: it will work but be slow; consider keeping only the columns you need.")
    for c, i in prof.items():
        if i.null_frac > 0.4:
            warn.append(f"'{c}' is {i.null_frac:.0%} empty.")
        if i.n_unique <= 1 and i.kind != "identifier":
            warn.append(f"'{c}' has a single value; it carries no information.")
        if i.kind == "categorical" and i.n_unique > 64:
            warn.append(f"'{c}' has {i.n_unique} distinct values; only the most common ~60 are kept, the rest become OTHER.")
    dup = float(df.duplicated().mean()) if n else 0.0
    if dup > 0.2:
        warn.append(f"{dup:.0%} of rows are exact duplicates. If this is a table of line items, consider linking it to its parent table.")
    idents = [c for c, i in prof.items() if i.kind == "identifier"]
    verdict = "not ready" if problems else "usable, with notes" if warn else "ready"
    return dict(name=name, rows=n, columns=cols, prep=prep, warnings=warn, problems=problems, identifiers=idents, verdict=verdict)


def render_check(res: dict) -> str:
    L = [f"### {res['name']}: {res['rows']:,} rows, {len(res['columns'])} columns. Verdict: **{res['verdict']}**", ""]
    for p in res["problems"]:
        L.append(f"- PROBLEM: {p}")
    for w in res["warnings"]:
        L.append(f"- Note: {w}")
    for p in res["prep"]:
        L.append(f"- Cleaned: {p}")
    if res["identifiers"]:
        L.append(f"- Personal/identifying columns that will be replaced with fake values: {', '.join(res['identifiers'])}. "
                 "Check this list: anything personal that is NOT listed will be learned from and could leak.")
    L += ["", "| column | how it is treated |", "|---|---|"] + [f"| {c['name']} | {c['note']} |" for c in res["columns"]]
    return "\n".join(L)
