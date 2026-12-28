"""Command line: synthlayer demo | profile | synth | ask | ui"""
from __future__ import annotations

import argparse
import platform
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import pandas as pd

from .demo import make_loans
from .engine import AskError, PrivacyLayer
from .llm import AnthropicLLM, GeminiLLM, OllamaLLM
from .profile import profile_dataframe
from .synth import SynthConfig


def _load(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)  # first sheet; needs openpyxl (pip install openpyxl)
    return pd.read_csv(path)


def load_tables(paths: list[str]) -> dict[str, pd.DataFrame]:
    """CSV files (table name = file name) and/or Excel workbooks (table name = sheet name)."""
    out: dict[str, pd.DataFrame] = {}
    for p in paths:
        if p.lower().endswith((".xlsx", ".xls")):
            out.update({str(k): v for k, v in pd.read_excel(p, sheet_name=None).items()})
        else:
            out[Path(p).stem] = pd.read_csv(p)
    return out


def _free_port(start: int = 8501) -> int:
    for p in range(start, start + 30):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("No free port found between 8501 and 8530.")


def run_ui(port: int | None = None, open_browser: bool = True) -> int:
    """Start the browser app on this computer only, with Streamlit's usage statistics turned off."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("The app needs Streamlit: pip install 'synthlayer[ui]'", file=sys.stderr)
        return 1
    port = port or _free_port()
    cmd = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("ui.py")),
           "--server.port", str(port), "--server.address", "127.0.0.1", "--server.headless", "true",
           "--browser.gatherUsageStats", "false"]
    proc = subprocess.Popen(cmd)
    url = f"http://127.0.0.1:{port}"
    for _ in range(240):  # up to 2 minutes for a slow first start
        if proc.poll() is not None:
            return proc.returncode or 1
        try:
            if urllib.request.urlopen(f"{url}/_stcore/health", timeout=1).status == 200:
                break
        except Exception:
            time.sleep(0.5)
    print(f"\nSynthLayer is running at {url}\nIt works on this computer only. Close this window or press Ctrl+C to stop.\n", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(timeout=10)
        return 0


def doctor() -> int:
    from importlib import metadata

    from .llm import AuditLog
    ok = True
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        print("PROBLEM: Python 3.10 or newer is needed."); ok = False
    for pkg in ("pandas", "numpy", "scipy", "scikit-learn", "duckdb", "sqlglot", "streamlit", "openpyxl"):
        try:
            print(f"  {pkg:13s} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            optional = pkg in ("streamlit", "openpyxl")
            print(f"  {pkg:13s} MISSING" + (" (only needed for the app / Excel files)" if optional else ""))
            ok = ok and optional
    path = AuditLog().path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        (path.parent / ".write_test").write_text("ok")
        (path.parent / ".write_test").unlink()
        print(f"Audit log folder is writable: {path.parent}")
    except OSError as e:
        print(f"PROBLEM: cannot write to {path.parent}: {e}"); ok = False
    import os
    print("Cloud AI key (GEMINI_API_KEY):", "set" if (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) else "not set (you can type it into the app instead)")
    print("Cloud AI key (ANTHROPIC_API_KEY):", "set" if os.getenv("ANTHROPIC_API_KEY") else "not set (optional)")
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        print("Local AI (Ollama): running")
    except Exception:
        print("Local AI (Ollama): not running (only needed if you want a fully local AI)")
    print("\nAll good." if ok else "\nFix the problems above, then run this again.")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="synthlayer", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="write a fake loans CSV to try the tool")
    d.add_argument("-o", "--out", default="demo_loans.csv")
    p = sub.add_parser("profile", help="show how each column is treated")
    p.add_argument("csv")
    s = sub.add_parser("synth", help="generate synthetic CSV + fidelity report")
    s.add_argument("csv")
    s.add_argument("-o", "--out", default="synthetic.csv")
    s.add_argument("--report", default="fidelity_report.md")
    s.add_argument("--rows", type=int)
    s.add_argument("--backend", choices=["auto", "copula", "tree"], default="auto")
    s.add_argument("--purpose", choices=["share", "ai"], default="share",
                   help="share (default): the synthetic file will be exported, so favour privacy. ai: it stays local.")
    s.add_argument("--deep-privacy", action="store_true", help="also run the slower shadow-model privacy test")
    s.add_argument("--min-category-count", type=int, default=10)
    a = sub.add_parser("ask", help="ask a question: AI sees only synthetic data, answer runs on real data")
    a.add_argument("csv")
    a.add_argument("question")
    a.add_argument("--provider", choices=["gemini", "anthropic", "ollama"], default="gemini")
    a.add_argument("--model")
    a.add_argument("--dry-run", action="store_true", help="show exactly what would be sent, send nothing")
    dm = sub.add_parser("demo-multi", help="write fake linked tables (customers, orders, order_items) as CSVs")
    dm.add_argument("-o", "--outdir", default="demo_retail")
    sm = sub.add_parser("synth-multi", help="synthesise several linked tables + report")
    sm.add_argument("--tables", nargs="+", required=True, help="CSV files and/or Excel workbooks (one table per sheet)")
    sm.add_argument("--link", action="append", help='"orders.customer_id -> customers.customer_id" (default: detect)')
    sm.add_argument("--outdir", default="synthetic_tables")
    sm.add_argument("--purpose", choices=["share", "ai"], default="share")
    am = sub.add_parser("ask-multi", help="ask a question across linked tables")
    am.add_argument("question")
    am.add_argument("--tables", nargs="+", required=True)
    am.add_argument("--link", action="append")
    am.add_argument("--provider", choices=["gemini", "anthropic", "ollama"], default="gemini")
    am.add_argument("--model")
    am.add_argument("--dry-run", action="store_true")
    ck = sub.add_parser("check", help="plain-English check of your data before you start")
    ck.add_argument("files", nargs="+", help="CSV/Excel files (several files are also checked for links between them)")
    kp = sub.add_parser("kpi", help="run your own KPI queries on real vs synthetic data and compare")
    kp.add_argument("files", nargs="+")
    kp.add_argument("--sql", required=True, help="file of SQL queries, each optionally preceded by '-- name: ...'")
    kp.add_argument("--link", action="append")
    kp.add_argument("--out", default="kpi_report.md")
    sub.add_parser("doctor", help="check that this computer is set up correctly")
    ui = sub.add_parser("ui", help="open the browser app (needs: pip install 'synthlayer[ui]')")
    ui.add_argument("--port", type=int, help="default: first free port from 8501")
    ui.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = ap.parse_args(argv)

    if args.cmd == "demo":
        make_loans().to_csv(args.out, index=False)
        print(f"Wrote {args.out}")
    elif args.cmd == "profile":
        for c, i in profile_dataframe(_load(args.csv)).items():
            print(f"{c:28s} {i.kind:12s} {i.reason}")
    elif args.cmd == "synth":
        pl = PrivacyLayer(_load(args.csv), SynthConfig(min_category_count=args.min_category_count), args.rows, args.backend,
                          purpose=args.purpose)
        if args.deep_privacy:
            sh = pl.shadow_test(deep=True)
            print(f"Shadow-model privacy test: {sh['status']} (effect {sh['mean_effect']:+.2f})")
        pl.synthetic.to_csv(args.out, index=False)
        Path(args.report).write_text(pl.report(), encoding="utf-8")
        f = pl.fidelity()
        print(f"Generator: {pl.backend}. Wrote {args.out} and {args.report}. Fidelity {f['overall']}/100 ({f['grade']}); privacy attacks: {f['privacy_status']}.")
        for w in f["flags"]:
            print("WARNING:", w)
    elif args.cmd == "ask":
        pl = PrivacyLayer(_load(args.csv), purpose="ai")
        if args.dry_run:
            system, user = pl.preview(args.question)
            print("=== SYSTEM ===\n" + system + "\n=== USER ===\n" + user)
            return 0
        llm = OllamaLLM(args.model or "qwen2.5-coder:7b") if args.provider == "ollama" else (AnthropicLLM(model=args.model) if args.provider == "anthropic" else GeminiLLM(model=args.model))
        try:
            r = pl.ask(args.question, llm)
        except AskError as e:
            print("Error:", e, file=sys.stderr)
            return 1
        print("SQL:\n" + r.sql, "\n\nREAL RESULT (computed locally):\n" + r.real.to_string(index=False))
        print("\nSYNTHETIC RESULT:\n" + r.synthetic.to_string(index=False))
        print("\nCheck:", r.comparison.get("note"))
    elif args.cmd == "demo-multi":
        from .demo import make_retail_multi
        Path(args.outdir).mkdir(parents=True, exist_ok=True)
        for name, df in make_retail_multi().items():
            df.to_csv(Path(args.outdir) / f"{name}.csv", index=False)
        print(f"Wrote customers.csv, orders.csv, order_items.csv to {args.outdir}/")
    elif args.cmd in ("synth-multi", "ask-multi"):
        from .multitable import MultiTableLayer, detect_links
        tables = load_tables(args.tables)
        links = args.link if args.link else detect_links(tables)
        print("Links:", "; ".join(map(str, links)) or "(none found)")
        m = MultiTableLayer(tables, links, purpose=getattr(args, "purpose", "ai"))
        if args.cmd == "synth-multi":
            out = Path(args.outdir)
            out.mkdir(parents=True, exist_ok=True)
            for name, df in m.synthetic.items():
                df.to_csv(out / f"{name}.csv", index=False)
            (out / "report.md").write_text(m.report(), encoding="utf-8")
            f = m.fidelity()
            print(f"Wrote {len(m.synthetic)} tables and report.md to {out}/. Fidelity {f['overall']:.1f}/100 ({f['grade']}).")
            for w in f["flags"]:
                print("NOTE:", w)
        elif args.dry_run:
            system, user = m.preview(args.question)
            print("=== SYSTEM ===\n" + system + "\n=== USER ===\n" + user)
        else:
            llm = OllamaLLM(args.model or "qwen2.5-coder:7b") if args.provider == "ollama" else (AnthropicLLM(model=args.model) if args.provider == "anthropic" else GeminiLLM(model=args.model))
            try:
                r = m.ask(args.question, llm)
            except AskError as e:
                print("Error:", e, file=sys.stderr)
                return 1
            print("SQL:\n" + r.sql, "\n\nREAL RESULT (computed locally):\n" + r.real.to_string(index=False))
            print("\nCheck:", r.comparison.get("note"))
    elif args.cmd == "check":
        from .check import check_table, render_check
        from .multitable import detect_links
        tables = load_tables(args.files)
        for name, df in tables.items():
            print(render_check(check_table(df, name)), "\n")
        if len(tables) > 1:
            links = detect_links(tables)
            print("Links found between the files:", "; ".join(map(str, links)) if links else "none (they will be treated as separate tables)")
    elif args.cmd == "kpi":
        from .kpi import parse_kpi_file, render_kpis, run_kpis
        from .multitable import MultiTableLayer, detect_links
        tables = load_tables(args.files)
        queries = parse_kpi_file(Path(args.sql).read_text(encoding="utf-8"))
        if len(tables) == 1:
            layer = PrivacyLayer(next(iter(tables.values())), purpose="ai")
            real, syn, allowed = layer.real, layer.synthetic, ("data",)
        else:
            layer = MultiTableLayer(tables, args.link if args.link else detect_links(tables), purpose="ai")
            real, syn, allowed = layer.real, layer.synthetic, tuple(layer.order)
        text = render_kpis(run_kpis(real, syn, allowed, queries))
        Path(args.out).write_text(text, encoding="utf-8")
        print(text)
    elif args.cmd == "doctor":
        return doctor()
    elif args.cmd == "ui":
        return run_ui(args.port, not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
