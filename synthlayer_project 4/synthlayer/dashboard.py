"""AI-designed BI dashboards & full-synthetic-data exploration:
The LLM explores the synthetic dataset (either schema + 5 rows OR the full synthetic CSV),
discovers insights and returns a validated JSON dashboard blueprint.
SynthLayer hydrates every KPI and chart locally with REAL numbers and exports to Excel (.xlsx) and HTML."""
from __future__ import annotations

import html
import io
import json
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

import pandas as pd

from .engine import AskError, compare_results
from .sqlguard import run_sql, validate_sql

ALLOWED_CHARTS = {"bar", "line", "area", "pie", "table"}
MAX_KPIS = 6
MAX_CHARTS = 8
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_FORMULA_PREFIXES = ("=", "+", "@", "\t", "\r")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

DASHBOARD_SYSTEM = (
    "You are a senior BI analyst and data scientist. Analyse the provided synthetic dataset to answer the user's "
    "request and uncover meaningful patterns, drivers, and anomalies. Use ONLY the listed tables and columns. "
    "Return ONLY a valid JSON object in a ```json fenced block with this exact structure:\n"
    '{\n'
    '  "title": "Dashboard Title",\n'
    '  "subtitle": "One-sentence scope",\n'
    '  "insights": [\n'
    '    "Key pattern, driver, or anomaly discovered in the dataset (will be verified locally on real data)"\n'
    '  ],\n'
    '  "kpis": [\n'
    '    {"label": "Total Revenue", "sql": "SELECT SUM(amount) AS value FROM data", "format": "currency|percent|number"}\n'
    '  ],\n'
    '  "charts": [\n'
    '    {"title": "Revenue by Region", "type": "bar|line|area|pie|table", '
    '"sql": "SELECT region, SUM(amount) AS total FROM data GROUP BY region ORDER BY total DESC", '
    '"x": "region", "y": "total", "note": "What this chart shows"}\n'
    '  ]\n'
    '}\n'
    "Rules: 3 to 4 KPIs (each SQL must return exactly 1 row and 1 numeric column); 3 to 5 charts. "
    "Every SQL must be a single read-only DuckDB SELECT. Do not include personal identifier columns in charts. "
    "Do not hard-code numbers from the synthetic data into SQL."
)


@dataclass
class DashboardResult:
    title: str
    subtitle: str
    insights: list[str] = field(default_factory=list)
    kpis: list[dict] = field(default_factory=list)
    charts: list[dict] = field(default_factory=list)
    narrative: str = ""
    sent_full_synthetic: bool = False
    has_real_identifiers: bool = False
    raw_spec: dict = field(default_factory=dict)


def _safe_excel_cell(val):
    """Neutralize Excel formula injection and illegal XML control characters on string cells."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, str):
        val = _CTRL_RE.sub("", val)
        stripped = val.lstrip()
        if stripped and (
            stripped[0] in _FORMULA_PREFIXES
            or (stripped[0] == "-" and not re.fullmatch(r"-\d+(?:[.,]\d+)?%?", stripped))
        ):
            return "'" + val
    return val


def _extract_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    blob = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(blob)


def _synthetic_attachments(synthetic, max_rows: int | None = None) -> list[tuple[str, str, bytes]]:
    """Serialize synthetic DataFrame (or dict of DataFrames) into CSV attachment bytes."""
    frames = synthetic if isinstance(synthetic, dict) else {"data": synthetic}
    out = []
    for name, df in frames.items():
        sub = df.head(max_rows) if (max_rows and len(df) > max_rows) else df
        csv_bytes = sub.to_csv(index=False).encode("utf-8")
        out.append((f"synthetic_{name}.csv", "text/csv", csv_bytes))
    return out


def preview_dashboard(
    request: str,
    schema: str,
    synthetic,
    leak_check,
    glossary: str = "",
    send_full_synthetic: bool = False,
    max_synthetic_rows: int | None = None,
) -> tuple[str, str, list[tuple[str, str, bytes]] | None]:
    """Build and leak-check the exact dashboard prompt and optional CSV attachments before sending."""
    extra = f"\nBusiness rules / definitions:\n{glossary.strip()}\n" if glossary and glossary.strip() else ""
    attachments = None
    mode_note = ""
    if send_full_synthetic:
        attachments = _synthetic_attachments(synthetic, max_rows=max_synthetic_rows)
        for _, _, b in attachments:
            leak_check(b.decode("utf-8", errors="replace"))
        file_list = ", ".join(fn for fn, _, _ in attachments)
        mode_note = (
            f"\nAttached full synthetic CSV file(s): {file_list}. "
            "Explore the attached synthetic dataset thoroughly to discover meaningful insights, segments, and anomalies, "
            "then design the KPIs and charts (with exact DuckDB SQL) so SynthLayer can re-compute them locally on the real data.\n"
        )
    user = f"{schema}{extra}{mode_note}\nDashboard / analysis request: {request}"
    leak_check(DASHBOARD_SYSTEM, user)
    return DASHBOARD_SYSTEM, user, attachments


def build_dashboard(
    request: str,
    llm,
    schema: str,
    real,
    synthetic,
    allowed: tuple[str, ...],
    leak_check,
    max_repairs: int = 2,
    glossary: str = "",
    send_full_synthetic: bool = False,
    code_execution: bool = False,
    max_synthetic_rows: int | None = None,
) -> DashboardResult:
    """Ask the LLM to explore the synthetic data and design a dashboard blueprint,
    validate & test all SQL on synthetic data, then hydrate with REAL numbers locally."""
    system, user, attachments = preview_dashboard(
        request, schema, synthetic, leak_check,
        glossary=glossary, send_full_synthetic=send_full_synthetic, max_synthetic_rows=max_synthetic_rows,
    )
    text = llm.complete(system, user, attachments=attachments, code_execution=code_execution)

    spec = None
    for attempt in range(max_repairs + 1):
        errors = []
        try:
            spec = _extract_json(text)
            kpis = spec.get("kpis", [])
            charts = spec.get("charts", [])
            if not isinstance(kpis, list) or not isinstance(charts, list):
                errors.append("'kpis' and 'charts' must be lists")
            elif not kpis and not charts:
                errors.append("Dashboard must include at least one KPI or chart")
            if len(kpis) > MAX_KPIS:
                errors.append(f"Too many KPIs ({len(kpis)}); maximum allowed is {MAX_KPIS}")
            if len(charts) > MAX_CHARTS:
                errors.append(f"Too many charts ({len(charts)}); maximum allowed is {MAX_CHARTS}")
            if not errors:
                for i, k in enumerate(kpis):
                    safe = validate_sql(k["sql"], allowed_tables=allowed)
                    k["sql"] = safe
                    s_df = run_sql(synthetic, safe)
                    if len(s_df) != 1 or s_df.shape[1] < 1:
                        errors.append(f"KPI {i+1} ({k.get('label')}): must return exactly 1 row, got {len(s_df)}")
                    elif not pd.api.types.is_numeric_dtype(s_df.iloc[:, 0]):
                        errors.append(f"KPI {i+1} ({k.get('label')}): first column must be numeric, got {s_df.iloc[:, 0].dtype}")
                for i, ch in enumerate(charts):
                    if ch.get("type") not in ALLOWED_CHARTS:
                        ch["type"] = "bar"
                    safe = validate_sql(ch["sql"], allowed_tables=allowed)
                    ch["sql"] = safe
                    s_df = run_sql(synthetic, safe)
                    if ch["type"] != "table":
                        for axis in ("x", "y"):
                            if ch.get(axis) not in s_df.columns:
                                errors.append(f"Chart '{ch.get('title')}': column '{ch.get(axis)}' not in query output {list(s_df.columns)}")
        except Exception as e:
            errors.append(str(e))

        if not errors:
            break
        if attempt == max_repairs:
            raise AskError("Could not build a valid dashboard blueprint:\n- " + "\n- ".join(errors))
        fix = (
            f"{user}\n\nYour previous JSON had errors when tested on synthetic data:\n- "
            + "\n- ".join(errors)
            + "\nReturn the corrected full JSON in a ```json block."
        )
        leak_check(fix)
        text = llm.complete(system, fix, attachments=attachments, code_execution=code_execution)

    out = DashboardResult(
        title=str(spec.get("title", "SynthLayer Dashboard")),
        subtitle=str(spec.get("subtitle", "")),
        insights=([str(x) for x in spec.get("insights") if str(x).strip()] if isinstance(spec.get("insights"), list) else ([str(spec["insights"])] if isinstance(spec.get("insights"), str) and spec["insights"].strip() else [])),
        sent_full_synthetic=send_full_synthetic,
        raw_spec=spec,
    )
    for k in spec.get("kpis", []):
        r_df = run_sql(real, k["sql"])
        s_df = run_sql(synthetic, k["sql"])
        if len(r_df) != 1 or r_df.shape[1] != 1 or not pd.api.types.is_numeric_dtype(r_df.iloc[:, 0]):
            raise AskError(f"KPI '{k.get('label')}' returned invalid shape on real data ({len(r_df)} rows, {r_df.shape[1]} cols); expected 1 row x 1 numeric column.")
        val = r_df.iloc[0, 0]
        out.kpis.append({
            "label": str(k.get("label", "KPI")),
            "value": val,
            "format": str(k.get("format", "number")),
            "sql": k["sql"],
            "comparison": compare_results(r_df, s_df),
        })

    for ch in spec.get("charts", []):
        r_df = run_sql(real, ch["sql"])
        s_df = run_sql(synthetic, ch["sql"])
        out.charts.append({
            "title": str(ch.get("title", "Chart")),
            "type": str(ch.get("type", "bar")),
            "x": ch.get("x"),
            "y": ch.get("y"),
            "note": str(ch.get("note", "")),
            "sql": ch["sql"],
            "real": r_df,
            "synthetic": s_df,
            "comparison": compare_results(r_df, s_df),
        })

    # Check if any hydrated real chart accidentally contains real personal identifiers
    try:
        blob = "\n".join([str(k["value"]) for k in out.kpis] + [ch["real"].to_csv(index=False) for ch in out.charts])
        leak_check(blob)
    except AskError:
        out.has_real_identifiers = True

    return out


def add_local_narrative(dash: DashboardResult, local_llm) -> str:
    """Use a LOCAL model (Ollama on localhost/127.0.0.1/::1 only) to write 3 executive bullets
    from the real hydrated numbers. Never allows cloud or remote-IP models."""
    provider = getattr(local_llm, "provider", "")
    if provider == "ollama":
        host = (urlparse(getattr(local_llm, "url", "")).hostname or "").lower()
        if host not in LOCAL_HOSTS:
            raise AskError(f"Blocked: Ollama URL '{getattr(local_llm, 'url', '')}' is not local (must be localhost / 127.0.0.1).")
        mname = str(getattr(local_llm, "model", "")).lower()
        if "-cloud" in mname or ":cloud" in mname:
            raise AskError(f"Blocked: Ollama model '{mname}' appears to be a remote cloud model.")
    elif provider != "callable":
        raise AskError("Executive narrative on real numbers is only allowed with a local Ollama model on this computer.")

    lines = [f"Dashboard: {dash.title}", "KPIs:"]
    for k in dash.kpis:
        lines.append(f"- {k['label']}: {format_kpi(k['value'], k['format'])}")
    for ch in dash.charts:
        lines.append(f"\n{ch['title']}:\n{ch['real'].head(10).to_csv(index=False)}")
    sys_msg = "You are an executive analyst. Write 3 concise, plain-English bullet points highlighting the key findings from these real summary numbers."
    dash.narrative = local_llm.complete(sys_msg, "\n".join(lines)).strip()
    return dash.narrative


def format_kpi(val, fmt: str, currency_symbol: str = "£") -> str:
    if val is None or pd.isna(val):
        return "n/a"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    if fmt == "percent":
        return f"{v:.1%}" if abs(v) <= 1.5 else f"{v:.1f}%"
    if fmt == "currency":
        return f"{currency_symbol}{v:,.2f}" if abs(v) < 1000 else f"{currency_symbol}{v:,.0f}"
    return f"{v:,.2f}" if v % 1 else f"{int(v):,}"


def export_synthetic_excel(synthetic) -> bytes:
    """Export synthetic DataFrame (or dict of DataFrames) as an Excel workbook (.xlsx)."""
    buf = io.BytesIO()
    frames = synthetic if isinstance(synthetic, dict) else {"synthetic_data": synthetic}
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in frames.items():
            safe_df = df.copy()
            safe_df.columns = [_safe_excel_cell(str(c)) for c in safe_df.columns]
            for c in safe_df.columns:
                if safe_df[c].dtype == object or pd.api.types.is_string_dtype(safe_df[c]):
                    safe_df[c] = safe_df[c].map(_safe_excel_cell)
            safe_df.to_excel(writer, sheet_name=str(name)[:31], index=False)
    return buf.getvalue()


def export_excel(dash: DashboardResult, currency_symbol: str = "£") -> bytes:
    """Create a formatted Excel BI workbook with real numbers, native charts, insights, and an SQL audit tab.
    All string cells are neutralized against Excel formula injection."""
    from openpyxl import Workbook
    from openpyxl.chart import AreaChart, BarChart, LineChart, PieChart, Reference
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Dashboard"

    ws["A1"] = _safe_excel_cell(dash.title)
    ws["A1"].font = Font(size=18, bold=True, color="1F4E78")
    ws["A2"] = _safe_excel_cell(dash.subtitle)
    ws["A2"].font = Font(size=11, italic=True, color="595959")

    card_fill = PatternFill("solid", fgColor="EDF2F8")
    for idx, k in enumerate(dash.kpis):
        col = 1 + idx * 3
        c_lbl = ws.cell(row=4, column=col, value=_safe_excel_cell(k["label"]))
        c_val = ws.cell(row=5, column=col, value=_safe_excel_cell(format_kpi(k["value"], k["format"], currency_symbol)))
        c_lbl.font = Font(size=10, bold=True, color="595959")
        c_val.font = Font(size=16, bold=True, color="1F4E78")
        for r in (4, 5):
            ws.cell(row=r, column=col).fill = card_fill
            ws.cell(row=r, column=col).alignment = Alignment(horizontal="left")
        ws.column_dimensions[ws.cell(row=4, column=col).column_letter].width = 22

    chart_row = 8
    for idx, ch in enumerate(dash.charts, 1):
        sheet_name = f"Data_{idx}"
        ds = wb.create_sheet(sheet_name)
        df = ch["real"]
        ds.append([_safe_excel_cell(c) for c in df.columns])
        for cell in ds[1]:
            cell.font = Font(bold=True)
        for row in df.itertuples(index=False):
            ds.append([_safe_excel_cell(v) for v in row])

        if ch["type"] != "table" and not df.empty and ch["x"] in df.columns and ch["y"] in df.columns:
            x_col = list(df.columns).index(ch["x"]) + 1
            y_col = list(df.columns).index(ch["y"]) + 1
            n_rows = len(df) + 1

            chart = (
                AreaChart() if ch["type"] == "area"
                else LineChart() if ch["type"] == "line"
                else PieChart() if ch["type"] == "pie"
                else BarChart()
            )
            chart.title = ch["title"]
            chart.style = 10
            data_ref = Reference(ds, min_col=y_col, min_row=1, max_row=n_rows)
            cats_ref = Reference(ds, min_col=x_col, min_row=2, max_row=n_rows)
            chart.add_data(data_ref, titles_from_data=True)
            chart.set_categories(cats_ref)
            chart.width = 16
            chart.height = 9

            anchor_col = "A" if idx % 2 == 1 else "H"
            ws.add_chart(chart, f"{anchor_col}{chart_row}")
            if idx % 2 == 0:
                chart_row += 19

    if dash.insights or dash.narrative:
        ins = wb.create_sheet("Insights")
        ins["A1"] = "Discovered Insights (from synthetic exploration — verify against real charts)"
        ins["A1"].font = Font(size=12, bold=True, color="1F4E78")
        r = 3
        for item in dash.insights:
            ins.cell(row=r, column=1, value=_safe_excel_cell(f"• {item}"))
            r += 1
        if dash.narrative:
            r += 1
            ins.cell(row=r, column=1, value="Local Executive Commentary (computed on real numbers)").font = Font(size=12, bold=True, color="1F4E78")
            for line in dash.narrative.splitlines():
                r += 1
                ins.cell(row=r, column=1, value=_safe_excel_cell(line))
        ins.column_dimensions["A"].width = 100

    aud = wb.create_sheet("SQL_and_Audit")
    aud.append(["Widget", "Type", "Real vs Synthetic Check", "SQL Query"])
    for cell in aud[1]:
        cell.font = Font(bold=True)
    for k in dash.kpis:
        aud.append([_safe_excel_cell(k["label"]), "KPI", _safe_excel_cell(k["comparison"].get("verdict", "n/a")), _safe_excel_cell(k["sql"])])
    for ch in dash.charts:
        aud.append([_safe_excel_cell(ch["title"]), ch["type"], _safe_excel_cell(ch["comparison"].get("verdict", "n/a")), _safe_excel_cell(ch["sql"])])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_html(dash: DashboardResult, currency_symbol: str = "£") -> str:
    """Export a standalone, zero-dependency HTML executive report hydrated with real numbers."""
    kpi_html = "".join(
        f'<div class="card"><div class="lbl">{html.escape(str(k["label"]))}</div>'
        f'<div class="val">{html.escape(format_kpi(k["value"], k["format"], currency_symbol))}</div></div>'
        for k in dash.kpis
    )
    ins_html = ""
    if dash.insights:
        items = "".join(f"<li>{html.escape(x)}</li>" for x in dash.insights)
        ins_html = f'<div class="narrative"><h3>Discovered Insights (synthetic exploration)</h3><ul>{items}</ul></div>'
    nar_html = f'<div class="narrative"><h3>Executive Commentary (local, real numbers)</h3><pre>{html.escape(dash.narrative)}</pre></div>' if dash.narrative else ""
    sec_html = ""
    for ch in dash.charts:
        tbl = ch["real"].to_html(index=False, classes="tbl", border=0)
        verdict = ch.get("comparison", {}).get("verdict", "")
        badge = f' <span class="badge">{html.escape(verdict)}</span>' if verdict else ""
        sec_html += (
            f'<section><h2>{html.escape(str(ch["title"]))}{badge}</h2>'
            f'<p class="note">{html.escape(str(ch.get("note", "")))}</p>{tbl}'
            f'<details><summary>SQL Query</summary><pre>{html.escape(ch["sql"])}</pre></details></section>'
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(dash.title)}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1e293b;background:#f8fafc}}
h1{{color:#0f172a;margin-bottom:.25rem}} .sub{{color:#64748b;margin-top:0}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin:1.5rem 0}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:1rem;box-shadow:0 1px 2px rgba(0,0,0,.04)}}
.lbl{{font-size:.85rem;color:#64748b;font-weight:600}} .val{{font-size:1.6rem;font-weight:700;color:#1e3a8a;margin-top:.25rem}}
section,.narrative{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:1.25rem;margin-bottom:1.25rem}}
.tbl{{width:100%;border-collapse:collapse;font-size:.9rem}} .tbl th,.tbl td{{text-align:left;padding:.5rem .75rem;border-bottom:1px solid #e2e8f0}}
.tbl th{{background:#f1f5f9}} pre{{background:#f1f5f9;padding:.75rem;border-radius:6px;overflow-x:auto;white-space:pre-wrap}}
.note{{color:#475569;font-size:.9rem;margin-top:-.25rem}}
.badge{{font-size:.75rem;background:#e2e8f0;color:#334155;padding:.15rem .5rem;border-radius:999px;vertical-align:middle;margin-left:.5rem}}
</style></head><body>
<h1>{html.escape(dash.title)}</h1><p class="sub">{html.escape(dash.subtitle)}</p>
<div class="kpis">{kpi_html}</div>{ins_html}{nar_html}{sec_html}
</body></html>"""
