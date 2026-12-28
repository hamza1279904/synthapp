"""Safety checks for AI-written SQL, and sandboxed execution with DuckDB."""
from __future__ import annotations

import re
import threading

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

BLOCKED_FUNCS = re.compile(
    r"\b(read_csv\w*|read_parquet|read_json\w*|read_text|read_blob|glob|parquet_scan|csv_scan|"
    r"json_scan|sniff_csv|http_get|httpfs)\b", re.I)
BLOCKED_WORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|export|import|install|load|"
    r"pragma|call|truncate|merge|grant|revoke|vacuum)\b", re.I)
_BAD_NODES = tuple(getattr(exp, n) for n in
                   ("Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command", "Copy", "Attach", "Pragma")
                   if hasattr(exp, n))


class SQLRejected(ValueError):
    pass


def validate_sql(sql: str, allowed_tables: tuple[str, ...] = ("data",)) -> str:
    # Strip comments only outside single-quoted string literals
    sql = re.sub(r"'(?:[^']|'')*'|(--[^\n]*|/\*.*?\*/)", lambda m: m.group(0) if m.group(0).startswith("'") else " ", sql, flags=re.S).strip().rstrip(";").strip()
    if not sql or len(sql) > 6000:
        raise SQLRejected("empty or too long")
    no_strings = re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", "''", sql)
    if ";" in no_strings:
        raise SQLRejected("only a single statement is allowed")
    if BLOCKED_FUNCS.search(no_strings) or BLOCKED_WORDS.search(no_strings):
        raise SQLRejected("query uses a blocked keyword or function")
    try:
        trees = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.SqlglotError as e:
        raise SQLRejected(f"could not parse SQL: {e}") from e
    if len(trees) != 1 or trees[0] is None:
        raise SQLRejected("only a single statement is allowed")
    tree = trees[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Subquery)):
        raise SQLRejected("only SELECT queries are allowed")
    if any(tree.find(t) for t in _BAD_NODES):
        raise SQLRejected("query modifies data or settings")
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    tables = {t.name.lower() for t in tree.find_all(exp.Table)}
    extra = tables - ctes - {a.lower() for a in allowed_tables}
    if extra:
        raise SQLRejected(f"unknown table(s): {sorted(extra)}")
    return sql


def run_sql(df, sql: str, limit: int = 1000, timeout: float = 30.0) -> pd.DataFrame:
    """Run a validated query in an isolated in-memory DuckDB. df: one DataFrame (exposed as table `data`)
    or a dict of name -> DataFrame."""
    con = duckdb.connect(":memory:")
    try:
        for name, frame in (df if isinstance(df, dict) else {"data": df}).items():
            con.register(name, frame)
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
        timer = threading.Timer(timeout, con.interrupt)
        timer.start()
        try:
            return con.execute(f"SELECT * FROM ({sql}) AS q LIMIT {int(limit)}").df()
        finally:
            timer.cancel()
    finally:
        con.close()
