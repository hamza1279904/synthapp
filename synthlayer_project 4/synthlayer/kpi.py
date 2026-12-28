"""KPI check: run the queries a business really uses on the real and the synthetic data, and compare.

File format: SQL queries, each optionally preceded by a line  -- name: Gross margin by category
Tables are called `data` (one table) or by their own names (linked tables)."""
from __future__ import annotations

import re

import pandas as pd

from .engine import compare_results
from .sqlguard import run_sql, validate_sql


def parse_kpi_file(text: str) -> list[tuple[str, str]]:
    blocks, name, buf = [], None, []

    def flush():
        sql = "\n".join(buf).strip().strip(";").strip()
        if sql:
            for i, part in enumerate(p.strip() for p in sql.split(";") if p.strip()):
                blocks.append((name if name and i == 0 else f"Query {len(blocks) + 1}", part))

    for line in text.splitlines():
        m = re.match(r"\s*--\s*name:\s*(.+)", line, re.I)
        if m:
            flush()
            name, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    flush()
    return blocks


def run_kpis(real, synthetic, allowed: tuple[str, ...], queries: list[tuple[str, str]]) -> list[dict]:
    rows = []
    for name, sql in queries:
        row = dict(name=name, sql=sql)
        try:
            safe = validate_sql(sql, allowed_tables=allowed)
            r, s = run_sql(real, safe), run_sql(synthetic, safe)
            cmp = compare_results(r, s)
            row.update(real=r, synthetic=s, **{k: cmp.get(k) for k in ("verdict", "median_rel_diff", "max_rel_diff", "note")})
            row.setdefault("verdict", "not comparable")
        except Exception as e:
            row.update(verdict="error", note=str(e)[:200])
        rows.append(row)
    return rows


def render_kpis(rows: list[dict]) -> str:
    ok = [r for r in rows if r.get("max_rel_diff") is not None]
    close = sum(r["verdict"] == "close" for r in rows)
    L = ["# KPI check: real data vs synthetic data", "",
         f"**{close} of {len(rows)} queries match within 10%** "
         f"(median difference across comparable queries: {pd.Series([r['median_rel_diff'] for r in ok]).median():.1%})" if ok else
         "No query could be compared.", "",
         "| query | result | typical difference | worst difference |", "|---|---|---|---|"]
    for r in rows:
        md, mx = r.get("median_rel_diff"), r.get("max_rel_diff")
        L.append(f"| {r['name']} | {r['verdict']} | {'' if md is None else f'{md:.1%}'} | {'' if mx is None else f'{mx:.1%}'} |")
    bad = [r for r in rows if r["verdict"] in ("error", "not comparable")]
    if bad:
        L += ["", "## Queries that could not be compared", *[f"- {r['name']}: {r.get('note') or r['verdict']}" for r in bad]]
    L += ["", "'close' = every value within 10% of the real answer; 'moderate' = most values agree; 'differs' = do not trust the "
          "synthetic answer for this question. Differences on small groups are expected to be larger."]
    return "\n".join(L)
