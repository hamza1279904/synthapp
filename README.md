# SynthLayer

Use a cloud AI on sensitive business data **without sending the data**.

```
Your real data (stays on your computer)
  1. profile columns, flag personal data
  2. build a synthetic copy locally (identifiers replaced, rare categories merged)
  3. quality + privacy report, measured on rows the generator never saw
        |
        v   only the column list, value ranges and 5 sample rows leave the machine
  Cloud AI writes a SQL query (tested on the synthetic copy)
        |
        v
  4. safety check (read-only SELECT on your tables only)
  5. query runs LOCALLY on the real data  ->  real answer
  6. real vs synthetic answers compared, so you know how far to trust the copy
```
Every outbound message is saved to `~/.synthlayer/audit.jsonl`. You can see the exact text first (`--dry-run`, or the
preview in the app). A check blocks the request if any real identifier appears in it.

## Install (Mac): double-click
Unzip, then double-click **`SynthLayer.command`** (first time: right-click, Open, Open). It sets itself up in a private
folder (`~/.synthlayer`), then opens the app in your browser. See **`GETTING_STARTED.md`** for a plain-language walkthrough,
how to read the report card, and a checklist for a real trial. For developers:
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[ui]"
```

## Try it in 2 minutes
```bash
synthlayer demo -o demo_loans.csv            # fake loan applications with names/emails
synthlayer check demo_loans.csv              # plain-English data check (do this first on your own data)
synthlayer synth demo_loans.csv              # synthetic.csv + fidelity_report.md (privacy-first: it will be shared)
synthlayer kpi demo_loans.csv --sql examples/loans_kpis.sql    # your own KPI queries: real vs synthetic
synthlayer ask demo_loans.csv "Default rate by region?" --dry-run     # see exactly what would be sent
synthlayer demo-multi -o retail              # fake customers -> orders -> order_items
synthlayer synth-multi --tables retail/customers.csv retail/orders.csv retail/order_items.csv
synthlayer ui                                # browser app (one table or several linked tables)
synthlayer doctor                            # is this computer set up correctly?
```
Cloud AI: `export ANTHROPIC_API_KEY=...` (or type it in the app). Fully local AI: install Ollama,
`ollama pull qwen2.5-coder:7b`, then choose Ollama in the app or pass `--provider ollama`.
Your own data: CSV or Excel files. For linked tables pass several files (or one workbook, one sheet per table);
links like `orders.customer_id -> customers.customer_id` are detected automatically or given with `--link`.
Numbers stored as text (`£1,200.50`, `12%`, `(300)`) are converted automatically and reported.
The app listens on 127.0.0.1 only (verified in the tests) and Streamlit's usage statistics are turned off.

## Two uses, two defaults
- **AI workflow** (`purpose=ai`, default for `ask` and the app): the synthetic table stays on your computer; the AI only sees
  the column list, value ranges and 5 sample rows. Fidelity matters most.
- **Export / share** (`purpose=share`, default for `synth`): the synthetic file leaves your control, so generators that show
  membership leakage are penalised heavily or excluded.

## How the synthesisers work
`auto` (default) fits both generators on 80% of the rows and keeps the better one: fidelity on the 20% held out, minus a
penalty for membership leakage measured with shadow models (weight depends on the purpose).
- **tree** (autoregressive boosted trees, after XGenB-AR, Achterberg et al. 2026): columns are generated one at a time,
  each conditioned on all earlier ones, so interactions among three or more columns are learned. Categories use a
  multi-class classifier; numbers pick an equal-count rank bin through a binary tree of small classifiers, then a value
  from that bin's interpolated empirical quantiles. Low capacity (30 rounds, depth 3), early stopping on a validation split
  (this removed spurious dependencies: it lifted linked-table fidelity from 86 to 96) and probability rescaling for
  many-category columns. Uses scikit-learn's gradient boosting instead of XGBoost; the paper does not cover that substitution.
- **copula**: Gaussian copula with a Kendall's-tau bridge estimator (Fan, Liu, Ning & Zou 2017; recovers a true 0.50
  correlation as 0.50 where plain Pearson gives 0.29). Fast, and better on small tables.
Both are wrapped by two additions of mine (not from the papers), added after real-data tests exposed failures:
- **Difference wrapper:** near-exact numeric pairs (|corr| >= 0.99, e.g. dropoff vs pickup time) are modelled as base + difference.
- **Dependency wrapper:** if one category fully determines another (zone -> borough), the dependent is derived after
  sampling, so impossible combinations cannot occur; rare values become "OTHER (parent)".

## Linked tables
Parents are synthesised first, each with a hidden count of child rows; each child table is generated **conditioned on its
synthetic parent's attributes**. Result: no orphan rows, unique keys, children shaped by their parents (premium customers order
more and spend more) and realistic children-per-parent counts. Supported: each table has one parent (one-to-many tree,
any depth). Not supported: many-to-many links, two parents, composite keys.

## How quality and privacy are measured
The report generator is trained on 80% of the rows (for linked tables: 80% of the top-level parents and all their
descendants) and judged on the rest. The released data is trained on all rows.
- **Fidelity:** column distributions, relationships, business-style answers (group averages), each next to a ceiling
  (how well a second real sample matches), plus a **classifier two-sample test** (0.5 = fakes undetectable). For linked
  tables the test is group-aware so rows of one parent cannot be memorised across folds.
- **Single attacks:** two membership-inference attacks, success rate at 1% false alarms, exact copies vs the natural rate.
- **Shadow-model test** (inspired by Du & Li, CCS 2025; `--deep-privacy`, or automatic during selection): many generators are
  trained on random halves of your data; is each record closer to the synthetic data when it was in the training half?
  A permutation test gives p-values and effect bands. Calibration: clean generators about +0.1 to +0.6, a generator that
  copies 10% of its rows exactly about +0.7 (flagged "moderate"), full memorisation above +4 ("strong").
- **The tests are tested:** copying generators are caught, column-shuffling generators are caught, partial leaks are flagged.

## Benchmark: held-out rows, `python benchmarks/compare_backends.py [--share] files.csv`
Score = fidelity /100; classifier AUC in brackets (0.5 = undetectable); shadow effect in standard errors.
Real data is from seaborn-data on GitHub; diamonds subsampled to 12,000 rows.

| dataset | rows | copula | tree | chosen |
|---|---|---|---|---|
| loans (fake) | 5000 | 94.3 (0.56), effect +0.11 | **97.9** (0.52), +0.36 | tree |
| three-way interaction (fake) | 4000 | 87.1 (0.66), +0.15 | **97.8** (0.52), +0.36 | tree |
| diamonds (real) | 12000 | 87.5 (0.69), +0.17 | **95.4** (0.56), +0.47 | tree |
| taxis (real, 14 cols, timestamps, 200 zones) | 6433 | 76.0 (0.72), +0.10 | **86.9** (0.59), +0.40 | tree |
| titanic (real) | 891 | 88.1 (0.60), +0.21 | **94.8** (0.56), +0.49 | tree |
| penguins (real) | 344 | **96.9** (0.55), +0.58 | 92.4 (0.61), +0.58 | copula |
| linked retail tables (fake): customers / orders / items | 1500 / ~5.6k / ~10.6k | | AUC 0.50 / 0.53 / 0.53, overall **96.0** | tree |

The tree buys fidelity with a somewhat larger membership effect (about +0.4 vs +0.1 to +0.2), which is why the choice
depends on the purpose. With `--share`, the copula is kept on loans, diamonds, taxis and titanic.

## What is tested, and what is not
- Automated (58 tests): profiling, both generators, the bridge estimator, both wrappers, conditional sampling, fidelity,
  attacks, the shadow test, selection, linked tables (keys, structure, validation, asking across tables), SQL safety,
  the ask loop, audit log, leak check, the data check, number cleaning, the KPI check, the app server (healthy, local-only) and both AI connectors against a local fake server (headers, body, errors, key never logged).
- **Not tested: the live Anthropic API and a live Ollama model.** The connectors are verified against a fake server
  that mimics their documented formats only. Check the model name (default `claude-sonnet-5-5`; `SYNTHLAYER_MODEL`).
- Linked-table results come from generated retail data only. Excel input was tested on one generated workbook.
- The double-click launcher was tested on Linux only (clean install 47 s, restart 3 s, no reinstall). **It has not been run on a Mac**; the macOS-specific parts are the Gatekeeper prompt (right-click, Open) and finding Python 3.10+. There is no signed `.app`.

## Limits you must know about
- **Not a privacy guarantee; no differential privacy.** All attacks are empirical and can miss leakage. A 2025 benchmark
  (Du & Li) found the best-fidelity generators leak most and published attacks are often weak: this is why selection weighs
  both. Do not call the output "anonymous" or "GDPR compliant" without independent testing and legal advice.
- Numeric tails are trimmed at 0.5% for privacy, so totals of skewed columns run about 1-3% low.
- Under about 900 rows the copula is as good or better; rare events and 3+-way interactions remain the weak points
  (the report lists the weakest column pairs). Taxi-style data with 200-category columns is still the hardest case.
- Linked tables: privacy attacks are not yet run across tables; run them on each table. Free-text columns are dropped.
- Real answers are computed locally but can still be sensitive; they are never sent to the AI.
- Possible next steps: differential privacy option, many-to-many links, hyper-parameter tuning, a packaged Mac app.

## Files
`profile.py` column types | `synth.py` copula | `tree.py` boosted-tree generator | `delta.py` the two wrappers |
`latent.py` bridge estimator | `fidelity.py` quality + single attacks | `shadow.py` shadow-model test |
`multitable.py` linked tables | `sqlguard.py` SQL checks + sandboxed DuckDB | `llm.py` AI connectors + audit log |
`engine.py` the flow and generator selection | `check.py` data check | `kpi.py` KPI check | `cli.py`, `ui.py` interfaces | `demo.py` fake data | `SynthLayer.command` Mac launcher | `GETTING_STARTED.md` | `docs/reading_list.md` papers
