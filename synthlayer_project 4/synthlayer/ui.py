"""Browser app:  synthlayer ui"""
import pandas as pd
import streamlit as st

from synthlayer import AskError, PrivacyLayer, SynthConfig
from synthlayer.demo import make_loans
from synthlayer.chat import chat_turn, preview_chat_context, run_chat_sql_local
from synthlayer.dashboard import add_local_narrative, build_dashboard, export_excel, export_html, export_synthetic_excel, format_kpi, preview_dashboard
from synthlayer.llm import AnthropicLLM, AuditLog, GeminiLLM, OllamaLLM

st.set_page_config(page_title="SynthLayer", layout="wide")
st.title("SynthLayer")
st.caption("Use cloud AI on your data without sending your data. Everything except the AI call runs on this computer.")

with st.sidebar:
    st.header("AI provider")
    provider = st.selectbox("Provider", ["Gemini (cloud)", "Ollama (fully local)", "Anthropic (cloud)"])
    if provider.startswith("Gemini"):
        model = st.text_input("Model", "gemini-helium")
        key = st.text_input("Gemini API key", type="password")
    elif provider.startswith("Anthropic"):
        model = st.text_input("Model", "claude-sonnet-5-5")
        key = st.text_input("Anthropic API key", type="password")
    else:
        model = st.text_input("Ollama model", "qwen2.5-coder:14b")
        key = ""
    glossary = st.text_area("Business rules / glossary (optional)", placeholder="e.g. churn = no order in 90 days; margin = price - cost")
    st.header("Privacy settings")
    min_cat = st.slider("Merge categories rarer than", 2, 50, 10)
    purpose_label = st.radio("How much synthetic data will leave this computer?",
                             ["Send FULL synthetic dataset to AI / Export it (stricter privacy)",
                              "Schema + 5 fake rows only (synthetic table stays local)"],
                             help="Sending the full synthetic CSV to a cloud AI uses the same stricter privacy rules as exporting it.")
    purpose = "share" if purpose_label.startswith("Send FULL") else "ai"
    backend = st.selectbox("Generator", ["auto", "copula", "tree"], help="auto = try both, keep the better one on unseen rows")
    st.caption(f"Audit log of everything sent: {AuditLog().path}")




def _make_llm(provider, key, model):
    if provider.startswith("Gemini"):
        return GeminiLLM(api_key=key, model=model)
    if provider.startswith("Anthropic"):
        return AnthropicLLM(api_key=key, model=model)
    return OllamaLLM(model)


def _dashboard_tab(schema, real, synthetic, allowed, leak_check, key_prefix, provider, key, model, glossary, built_purpose="share", share_approved=False):
    st.write("The AI explores your synthetic dataset, discovers insights, and designs a BI dashboard blueprint; SynthLayer runs every query locally on your **real** numbers.")
    c_opt1, c_opt2 = st.columns(2)
    send_full = c_opt1.checkbox(
        "Send FULL synthetic CSV to AI (deep exploration & insight discovery)",
        value=False,
        key=f"full_{key_prefix}",
        help="Attaches the full synthetic CSV so the AI can hunt for trends and anomalies across the whole dataset.",
    )
    use_code = c_opt2.checkbox(
        "Enable Gemini Code Execution (run Python on fake CSV)",
        value=provider.startswith("Gemini"),
        disabled=not provider.startswith("Gemini"),
        key=f"code_{key_prefix}",
    )
    if send_full and built_purpose != "share":
        st.warning("You built this synthetic copy in 'Schema + 5 rows' mode. For sending the full synthetic CSV to a cloud AI, rebuild with 'Send FULL synthetic dataset' selected in the sidebar for stricter privacy.")
    dash_q = st.text_input("What BI dashboard, insights, or report do you want?", "Explore the dataset, surface key anomalies/drivers, and build an executive KPI dashboard", key=f"dq_{key_prefix}")
    try:
        d_sys, d_usr, d_atts = preview_dashboard(dash_q, schema, synthetic, leak_check, glossary=glossary, send_full_synthetic=send_full)
        with st.expander("Exactly what will be sent to the AI", expanded=True):
            st.code(d_sys + "\n\n" + d_usr)
            if d_atts:
                st.caption("Attached full synthetic CSV file(s): " + ", ".join(f"{fn} ({len(b):,} bytes)" for fn, _, b in d_atts))
    except Exception as e:
        st.error(str(e))
        return
    block_full = send_full and (built_purpose != "share" or not share_approved)
    if st.button("Explore Synthetic Data & Build Real BI Dashboard", type="primary", key=f"dbtn_{key_prefix}", disabled=block_full):
        try:
            with st.spinner("AI is exploring the synthetic data & designing the blueprint; hydrating locally on your real numbers..."):
                st.session_state[f"dash_{key_prefix}"] = build_dashboard(
                    dash_q, _make_llm(provider, key, model), schema, real, synthetic, allowed, leak_check,
                    glossary=glossary, send_full_synthetic=send_full, code_execution=(use_code and provider.startswith("Gemini")),
                )
        except Exception as e:
            st.error(str(e))
    d = st.session_state.get(f"dash_{key_prefix}")
    if d:
        st.subheader(d.title)
        st.caption(d.subtitle)
        if d.has_real_identifiers:
            st.warning("This dashboard's real results contain personal/identifying values from your real data. Review before exporting or sharing the Excel/HTML file.")
        c_dl1, c_dl2, c_dl3 = st.columns(3)
        c_dl1.download_button("Download Excel BI Report (.xlsx)", export_excel(d), "synthlayer_dashboard.xlsx",
                              "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"dlx_{key_prefix}")
        c_dl2.download_button("Download HTML Report (.html)", export_html(d), "synthlayer_dashboard.html",
                              "text/html", key=f"dlh_{key_prefix}")
        if c_dl3.button("Add Local Ollama Commentary", key=f"nar_{key_prefix}", help="Summarises real numbers locally using Ollama"):
            try:
                with st.spinner("Writing local executive commentary via Ollama..."):
                    add_local_narrative(d, OllamaLLM("qwen2.5-coder:7b" if not provider.startswith("Ollama") else model))
            except Exception as e:
                st.error(str(e))
        if d.insights:
            with st.expander("Discovered insights (from synthetic exploration — verified by real charts below)", expanded=True):
                for item in d.insights:
                    st.markdown(f"- {item}")
        if d.narrative:
            st.info(d.narrative)
        if d.kpis:
            cols = st.columns(len(d.kpis))
            for col, k in zip(cols, d.kpis):
                verdict = k.get("comparison", {}).get("verdict", "")
                col.metric(k["label"], format_kpi(k["value"], k["format"]), help=f"Real vs synthetic check: {verdict}")
        for ch in d.charts:
            verdict = ch.get("comparison", {}).get("verdict", "")
            st.markdown(f"**{ch['title']}** — *{ch.get('note', '')}*  `real vs synthetic: {verdict}`")
            df_c = ch["real"]
            if ch["type"] == "bar" and ch["x"] in df_c and ch["y"] in df_c:
                st.bar_chart(df_c.set_index(ch["x"])[ch["y"]])
            elif ch["type"] == "line" and ch["x"] in df_c and ch["y"] in df_c:
                st.line_chart(df_c.set_index(ch["x"])[ch["y"]])
            elif ch["type"] == "area" and ch["x"] in df_c and ch["y"] in df_c:
                st.area_chart(df_c.set_index(ch["x"])[ch["y"]])
            else:
                st.dataframe(df_c, width="stretch")
            with st.expander("View SQL & real data"):
                st.code(ch["sql"], language="sql")
                st.dataframe(df_c, width="stretch")


def _chat_tab(schema, real, synthetic, allowed, leak_check, key_prefix, provider, key, model, glossary, built_purpose="share", share_approved=False):
    st.write("Chat back-and-forth with **Claude, Gemini, or Ollama** on your **synthetic** dataset. Real rows never enter the chat; any SQL the AI writes can be run locally on your real data with one click.")
    c1, c2, c3 = st.columns([2, 2, 1])
    send_full = c1.checkbox(
        "Attach FULL synthetic CSV to chat",
        value=False,
        key=f"cfull_{key_prefix}",
        help="Lets the AI explore the entire synthetic dataset in this conversation.",
    )
    use_code = c2.checkbox(
        "Enable Gemini Code Execution",
        value=provider.startswith("Gemini"),
        disabled=not provider.startswith("Gemini"),
        key=f"ccode_{key_prefix}",
    )
    hist_key = f"chat_hist_{key_prefix}"
    if c3.button("Clear chat", key=f"cclr_{key_prefix}"):
        st.session_state[hist_key] = []
        st.rerun()

    block_full = send_full and (built_purpose != "share" or not share_approved)
    if block_full:
        st.warning("Rebuild with 'Send FULL synthetic dataset' selected in the sidebar to attach the full synthetic CSV (stricter privacy required).")

    try:
        c_sys, c_ctx, c_atts = preview_chat_context(schema, synthetic, leak_check, glossary=glossary, send_full_synthetic=send_full)
        with st.expander("Exactly what context is sent to the AI", expanded=False):
            st.code(c_sys + "\n\n" + c_ctx)
            if c_atts:
                st.caption("Attached synthetic CSV file(s): " + ", ".join(f"{fn} ({len(b):,} bytes)" for fn, _, b in c_atts))
    except Exception as e:
        st.error(str(e))
        return

    history = st.session_state.setdefault(hist_key, [])
    for idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for q_idx, sql in enumerate(msg.get("sql_queries", [])):
                res_key = f"chat_sql_{key_prefix}_{idx}_{q_idx}"
                if st.button(f"Run SQL #{q_idx + 1} locally on REAL data", key=f"btn_{res_key}"):
                    try:
                        st.session_state[res_key] = run_chat_sql_local(real, synthetic, sql, allowed)
                    except Exception as e:
                        st.error(str(e))
                if res_key in st.session_state:
                    out = st.session_state[res_key]
                    st.caption(f"Local real-data result (never sent to AI) — real vs synthetic: `{out['comparison'].get('verdict', 'n/a')}`")
                    st.dataframe(out["real"], width="stretch")

    prompt = st.chat_input("Ask the AI to explore the fake data, find anomalies, or test a hypothesis...", disabled=block_full, key=f"cinput_{key_prefix}")
    if prompt:
        try:
            with st.spinner(f"Chatting with {provider} on synthetic data..."):
                turn = chat_turn(
                    history, prompt, _make_llm(provider, key, model), schema, synthetic, allowed, leak_check,
                    glossary=glossary, send_full_synthetic=send_full, code_execution=(use_code and provider.startswith("Gemini")),
                )
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": turn.reply, "sql_queries": turn.sql_queries})
            st.rerun()
        except Exception as e:
            st.error(str(e))


def _kpi_box(real, synthetic, allowed, key):
    from synthlayer.kpi import parse_kpi_file, render_kpis, run_kpis
    with st.expander("Check your own KPI queries (real vs synthetic)"):
        st.caption("One query per block; put a line like  -- name: Margin by category  above each one.")
        text = st.text_area("SQL", "-- name: Row count\nSELECT COUNT(*) AS n FROM " + allowed[0], key=f"kpi_text_{key}")
        if st.button("Compare on real vs synthetic data", key=f"kpi_btn_{key}"):
            st.markdown(render_kpis(run_kpis(real, synthetic, allowed, parse_kpi_file(text))))

mode = st.radio("What do you want to protect?", ["One table", "Several linked tables"], horizontal=True, key="mode")

if mode == "Several linked tables":
    from synthlayer.cli import load_tables
    from synthlayer.demo import make_retail_multi
    from synthlayer.multitable import MultiTableLayer, detect_links, parse_link
    demo_m = st.checkbox("Use demo data (fake customers, orders, order items)", key="demo_multi")
    ups = st.file_uploader("Or upload CSV files (one per table) or an Excel file (one sheet per table)",
                           type=["csv", "xlsx"], accept_multiple_files=True)
    tables = make_retail_multi(1200) if demo_m else {}
    if ups and not demo_m:
        import tempfile, os
        paths = []
        for f in ups:
            p = os.path.join(tempfile.mkdtemp(), f.name)
            open(p, "wb").write(f.getvalue())
            paths.append(p)
        tables = load_tables(paths)
    if not tables:
        st.info("Choose the demo data or upload your tables to begin.")
        st.stop()
    links_text = st.text_area("Relationships, one per line: child_table.column -> parent_table.column",
                              "\n".join(map(str, detect_links(tables))), key="links_text")
    with st.expander("Data check (read this first)", expanded=False):
        from synthlayer.check import check_table, render_check
        for _n, _d in tables.items():
            st.markdown(render_check(check_table(_d, _n)))
    if st.button("Build privacy layer", type="primary", key="build_multi"):
        try:
            links = [parse_link(x) for x in links_text.splitlines() if x.strip()]
            with st.spinner("Synthesising linked tables locally..."):
                st.session_state["mpl"] = MultiTableLayer(tables, links, SynthConfig(min_category_count=min_cat), purpose=purpose)
        except Exception as e:
            st.error(str(e))
    m = st.session_state.get("mpl")
    if m is None:
        st.stop()
    m1, m2, m3, m4, m5 = st.tabs(["1. Tables", "2. Synthetic data and report", "3. Ask a question", "4. BI Dashboard & Excel", "5. Chat with Fake Data"])
    with m1:
        st.write("Parents are synthesised first; each child table is generated from its synthetic parent rows.")
        st.dataframe(pd.DataFrame([dict(table=k, rows=len(v), columns=len(v.columns)) for k, v in m.real.items()]), width="stretch")
        st.write("Links:", ", ".join(map(str, m.links)) or "none")
        for n in m.notes:
            st.warning(n)
    with m2:
        f = m.fidelity()
        a, b = st.columns(2)
        a.metric("Fidelity", f"{f['overall']:.1f}/100", f["grade"])
        b.metric("Worst table (classifier AUC)", f"{max(v['auc'] for v in f['tables'].values() if v['auc'] is not None):.2f}",
                 help="0.50 means a model cannot tell synthetic rows from real. Lower is better.")
        for w in f["flags"]:
            st.warning(w)
        for name, df in m.synthetic.items():
            st.write(f"**{name}** ({len(df)} rows)")
            st.dataframe(df.head(20), width="stretch")
            st.download_button(f"Download {name}.csv", df.to_csv(index=False), f"{name}.csv", key=f"dl_{name}")
        with st.expander("Full report"):
            st.markdown(m.report())
    with m3:
        q = st.text_input("Question about your data", "What is the average order amount by customer segment?", key="q_multi")
        try:
            system, user = m.preview(q, glossary=glossary)
            with st.expander("Exactly what will be sent to the AI", expanded=True):
                st.code(system + "\n\n" + user)
        except Exception as e:
            st.error(str(e))
            st.stop()
        if st.button("Send to AI and run on real data", key="ask_multi"):
            llm = _make_llm(provider, key, model)
            try:
                with st.spinner("Asking the AI to write a query..."):
                    st.session_state["mresult"] = m.ask(q, llm, glossary=glossary)
            except Exception as e:
                st.error(f"{e}")
        r = st.session_state.get("mresult")
        if r:
            st.subheader("Answer (computed locally on your real data)")
            st.dataframe(r.real, width="stretch")
            st.code(r.sql, language="sql")
            st.info(r.comparison.get("note", ""))
        _kpi_box(m.real, m.synthetic, tuple(m.order), "multi")
    with m4:
        _dashboard_tab(m.schema, m.real, m.synthetic, tuple(m.order), m.leak_check, "multi", provider, key, model, glossary, built_purpose=m.purpose, share_approved=getattr(m, "share_approved", False))
    with m5:
        _chat_tab(m.schema, m.real, m.synthetic, tuple(m.order), m.leak_check, "multi", provider, key, model, glossary, built_purpose=m.purpose, share_approved=getattr(m, "share_approved", False))
    st.stop()

use_demo = st.checkbox("Use demo data (fake loan applications)", key="demo_single")
upload = st.file_uploader("Or upload a CSV or Excel file", type=["csv", "xlsx"])
df = make_loans() if use_demo else ((pd.read_excel(upload) if upload.name.lower().endswith("xlsx") else pd.read_csv(upload)) if upload else None)

if df is None:
    st.info("Choose demo data or upload a CSV to begin.")
    st.stop()

from synthlayer.check import check_table, render_check
with st.expander("Data check (read this first)", expanded=False):
    st.markdown(render_check(check_table(df, "your table")))

if st.button("Build privacy layer", type="primary"):
    with st.spinner("Profiling and synthesising locally..."):
        st.session_state["pl"] = PrivacyLayer(df, SynthConfig(min_category_count=min_cat), backend=backend, purpose=purpose)
        st.session_state.pop("result", None)

pl = st.session_state.get("pl")
if pl is None:
    st.stop()

t1, t2, t3, t4, t5 = st.tabs(["1. Profile", "2. Synthetic data and fidelity", "3. Ask a question", "4. BI Dashboard & Excel", "5. Chat with Fake Data"])
with t1:
    st.write("How each column is treated. Identifiers are replaced by surrogates; free text is dropped.")
    st.dataframe(pd.DataFrame([vars(i) for i in pl.profile.values()]), width="stretch")
with t2:
    f = pl.fidelity()
    c1, c2, c3, c4 = st.columns(4)
    st.caption(f"Generator used: {pl.backend}")
    c1.metric("Fidelity", f"{f['overall']}/100", f["grade"])
    qt = f["query"]["within_tol"]
    c2.metric("Business answers within 10%", "n/a" if qt is None else f"{qt:.0%}")
    c3.metric("Fake-vs-real classifier AUC", "n/a" if f["c2st_auc"] is None else f"{f['c2st_auc']:.2f}",
              help="0.50 means a model cannot tell synthetic from real. Lower is better.")
    c4.metric("Privacy attacks", f["privacy_status"],
              help="Membership-inference attacks on held-out rows. Evidence, not proof of privacy.")
    for w in f["flags"]:
        st.warning(w)
    st.dataframe(pl.synthetic.head(50), width="stretch")
    st.download_button("Download synthetic CSV", pl.synthetic.to_csv(index=False), "synthetic.csv")
    st.download_button("Download synthetic Excel (.xlsx)", export_synthetic_excel(pl.synthetic), "synthetic.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Download fidelity report", pl.report(), "fidelity_report.md")
    with st.expander("Full report"):
        st.markdown(pl.report())
with t3:
    q = st.text_input("Question about your data", "What is the default rate by region?")
    try:
        system, user = pl.preview(q, glossary=glossary)
        with st.expander("Exactly what will be sent to the AI", expanded=True):
            st.code(system + "\n\n" + user)
    except AskError as e:
        st.error(str(e))
        st.stop()
    if st.button("Send to AI and run on real data"):
        llm = _make_llm(provider, key, model)
        try:
            with st.spinner("Asking the AI to write a query..."):
                st.session_state["result"] = pl.ask(q, llm, glossary=glossary)
        except Exception as e:
            st.error(f"{e}")
    r = st.session_state.get("result")
    if r:
        st.subheader("Answer (computed locally on your real data)")
        st.dataframe(r.real, width="stretch")
        st.code(r.sql, language="sql")
        st.info(r.comparison.get("note", ""))
        with st.expander("Same query on the synthetic data (what the AI could see)"):
            st.dataframe(r.synthetic, width="stretch")
    _kpi_box(pl.real, pl.synthetic, ("data",), "single")
with t4:
    _dashboard_tab(pl.schema, pl.real, pl.synthetic, ("data",), pl.leak_check, "single", provider, key, model, glossary, built_purpose=pl.purpose, share_approved=getattr(pl, "share_approved", False))
with t5:
    _chat_tab(pl.schema, pl.real, pl.synthetic, ("data",), pl.leak_check, "single", provider, key, model, glossary, built_purpose=pl.purpose, share_approved=getattr(pl, "share_approved", False))
