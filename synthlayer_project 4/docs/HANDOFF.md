# SynthLayer: complete handoff

Written for whoever (person or AI assistant) continues this project. Read sections 1, 12 and 16 first. Companion files: `RESEARCH.md` (sources and papers), `README.md`, `GETTING_STARTED.md`, and the code.

---

## 1. Summary and honest status

**What it is.** A local tool that lets a business ask a cloud AI questions about private data without the AI seeing that data. It builds a statistically similar fake copy on the user's computer; the AI sees only column names, value ranges and 5 fake rows, and writes a read-only SQL query; the query is checked, tested on the fake data, then run locally on the real data. It reports how close the fake data is to the real data and whether it leaks.

**Status (end of work).**
- Working prototype, about 2,800 lines of package code plus 600 lines of tests; 58 automated tests pass.
- Single table and linked tables (customers, orders, order items) both work. Browser app, command line, Mac double-click launcher, plain-English data check, KPI check, doctor command.
- Benchmarked on public real datasets (diamonds, taxis, titanic, penguins) and fake data.

**Not proven (do not overclaim).**
1. **Never run on a real business's data.** All scores are from public or generated data.
2. **Live Anthropic and Ollama calls never tested.** Only against a local fake server.
3. **The Mac launcher never run on a Mac.** Tested on Linux only (clean install 47 s, restart 3 s).
4. **No formal privacy guarantee** (no differential privacy). Attacks are empirical and can miss leakage.
5. Linked-table results come from generated data only; privacy attacks are not yet run across linked tables.

## 2. The user and context

- The user is Hamza (Bristol, UK). MSc in Financial Technology with Data Science; some software and data engineering experience; on a Mac. UK context matters (UK GDPR, FCA).
- At the start he said he did not have knowledge of how to do the synthetic-data part and asked for suggestions "like a VC". Explain things in plain English, give recommendations with reasons, and say plainly what is unproven.
- He asked for: a product that sits between real data and an AI, synthesises data first, and gives insights "as accurate as possible to the real thing". First thought: inventory and business data for stores and their KPIs; later "any industry". He delegated the choices ("whichever way you think is best") and asked for research papers, a handoff pack, and explanations including diagrams.
- Pending offers he has not accepted yet: build charts and an Excel export; first real-data trial.

## 3. The idea, the gap and the customers

**Problem.** Businesses want AI on sales, customer or loan data but often cannot or will not upload it (privacy law, customer trust, commercial secrecy). Staff may paste it into AI tools anyway.

**Existing options and what they miss** (details in RESEARCH.md section 3):
- Text-redaction gateways: work on text, still send the numbers.
- Enterprise synthetic-data platforms: thousands per month, quote-only, built for data teams.
- Free libraries (SDV, MOSTLY AI SDK): powerful, need data-science skill, no AI link.
- Local-only AI: private but weaker.
- POS/accounting AI: only sees one vendor's data, which already sits with the vendor.

**Gap.** A supported, easy product for small and mid-sized firms that combines structured-data synthesis, a fidelity score, an audit trail and a safe AI loop, tuned to one vertical. The *architecture itself is not novel* (prior art in RESEARCH.md 3.3); value is in execution, trust features and vertical focus. The core technology is free (MOSTLY AI SDK, SDV), so defensibility must come from domain packs, validated results, compliance documentation and distribution.

**Target (VC-style reasoning, my judgement, not validated).**
1. First choice: small and mid-sized regulated financial firms in the UK/EU (specialist lenders, insurance brokers/MGAs, payments and fintech firms, wealth managers). Reasons: urgent pain, budget, regulator interest in synthetic data, founder fit (fintech MSc), enterprise vendors too expensive for them.
2. Alternative: multi-store retailers (3 to 30 stores) with data in spreadsheets or several systems; weaker privacy pain; POS vendors bundle AI.
3. Channel idea: accountants, bookkeepers, data and BI consultants who hold many clients' confidential data (one sale reaches many datasets; technical enough for an early tool).
4. Avoid: single-shop owners (little money, privacy rarely the pain), large banks (long sales cycles), healthcare as the first market (heavy compliance, higher harm).

**What a VC would worry about:** will small firms pay enough; liability if "synthetic" data leaks; cloud AI vendors adding a "private mode"; whether fidelity claims hold on real data; weak moat given free open-source cores.

**Validation to do before building more:** about 10 conversations with small regulated firms or consultants. The strongest signal is "I would use AI on this data but I am not allowed to." A pricing hypothesis (1,000 GBP per month per firm) is an untested assumption.

## 4. Decision log (what was decided and why)

1. **Local-first trust boundary.** Cloud AI sees only synthetic schema; its SQL runs locally on real data. Chosen because SQL is the one AI output that can be checked mechanically.
2. **AI step is SQL only.** Safe and auditable; limits output to tables of numbers. Future: charts, vetted analysis tools (section 13).
3. **Start with a Gaussian copula** (fast, local, CPU). Found that plain Pearson correlation on discretised columns is attenuated (recovers 0.29 for a true 0.50), so replaced with a Kendall's-tau bridge estimator.
4. **Each numeric column modelled within the category that explains it best** (copula only) after the first retail test: group-level answers within 10% rose from 73% to 100%.
5. **Evaluate on held-out rows** (80/20), with a real-vs-real ceiling so scores are relative to sampling noise.
6. **Classifier two-sample test (C2ST) added** because column-level metrics were too generous (overall dropped from 98.6 to 94.3 on loans once added).
7. **Membership attacks added, then recognised as weak** (DCR Delusion; Du and Li). Kept as screening, added the shadow-model test.
8. **Added an autoregressive boosted-tree generator** after reading XGenBoost and Du and Li; withdrew an earlier suggestion of ARF (ranked low in those benchmarks). Chose scikit-learn's HistGradientBoosting instead of XGBoost to avoid a heavy dependency (this substitution is not covered by the paper; quality was measured).
9. **Two wrappers added after real-data failures:** difference wrapper (near-exact numeric pairs, e.g. dropoff time; about 48% of synthetic taxi trips ended before they started) and dependency wrapper (a category that fully determines another, e.g. zone to borough).
10. **Early stopping on all classifiers** (at least 300 rows, at least 2 per class). Removes spurious dependencies; lifted linked-table fidelity from 86 to 96. A guard of "at least 6 or 3 per class" wrongly disabled it and cost about 9 points on taxis; correct guard is 2 (a single-member class crashes the stratified split).
11. **Rare categories shown as OTHER on both sides during evaluation**; otherwise the classifier trivially spots the intentional OTHER bucket.
12. **Prior correction** of many-class probabilities (largely superseded by early stopping, still applied).
13. **Purpose setting:** `ai` (synthetic table stays local, small leakage penalty 5, only "strong" leakage excluded) versus `share` (table will be exported, penalty 40, "moderate" also excluded). Reason: in the AI workflow the cloud AI sees only a schema and 5 fake rows, so leakage in the full table matters far less than when the file is shared.
14. **Generator selection ("auto")** scores fidelity minus penalty times leakage effect; near-ties (within 1 point) go to the simpler copula.
15. **Linked tables:** parents first, each with a hidden count of child rows; children generated conditioned on their synthetic parent (tree backend with "known" leading columns). Root table uses tree if at least 800 rows, else copula.
16. **Group-aware C2ST for linked tables** (rows of one parent kept in the same fold) after finding the plain test was inflated (orders AUC 0.86 to 0.54) by memorisable repeated customer values.
17. **Packaging:** one-click launcher, localhost-only server, Streamlit telemetry off, `doctor`, `check`, `kpi`, numeric-text cleaning (`£1,200.50`, `12%`, `(300)`).
18. **Claims policy:** never describe output as anonymous or GDPR compliant. Report effect sizes with calibration, not just pass/fail.
19. **Process lesson:** the sandbox was reset once and wiped the working folder; keep a snapshot zip in the outputs folder at every milestone.

## 5. System design

Layers, all on the user's computer except the AI call:

```
Ways in:        SynthLayer.command (Mac launcher) | Browser app (Streamlit, 127.0.0.1) | Command line (synthlayer ...)
Engine:         PrivacyLayer (one table) | MultiTableLayer (linked) | check.py, kpi.py
Generators:     CopulaSynthesizer | TreeSynthesizer | wrappers: FDWrapper(DeltaWrapper(generator))
Tests:          fidelity.py (held-out) | single attacks | shadow.py (shadow models)
AI safety:      leak check | SQL guard + DuckDB sandbox | AI connector + audit log  ---> Cloud AI (or local Ollama)
```

**Build flow (once, when the user clicks Build):**
```
files -> clean numbers-as-text -> profile columns (identifiers, text, numeric, category, date)
      -> split rows 80/20
      -> fit copula and tree on 80%; score each on the 20% (fidelity + shadow-model leakage)
      -> pick best (score = fidelity - weight x leakage effect; weight 5 for ai, 40 for share)
      -> refit winner on all rows -> synthetic table + report card
```
**Question flow (each question):**
```
build prompt from SYNTHETIC schema (column names/types/ranges/categories) + 5 fake rows + question
 -> leak check (blocks any real identifier value) -> preview -> user approves -> audit log -> cloud AI
 <- AI returns SQL
 -> SQL guard (single read-only SELECT on allowed tables, no file functions) -> test on synthetic (sandbox)
    on error: send only the synthetic-run error back to the AI, at most 2 retries
 -> run on REAL data locally (DuckDB, external access disabled, 30 s timeout, 1000-row limit)
 -> compare real vs synthetic result (close / moderate / differs) -> show real answer + trust note
```
**Never sent to the AI:** real rows, real totals, real query results, real error messages, names/emails/IDs.
**Stored on disk:** `~/.synthlayer/audit.jsonl` (every outbound message), `~/.synthlayer/venv`. Data is held in memory only; a synthetic CSV is written only if the user exports one.
**Linked tables:** table links detected by matching names (unique key in one table, same-named column elsewhere with at least 99% of values inside it); one parent per table; orphans dropped with a note.

## 6. Algorithms and maths

**Profiling (`profile.py`).** Column kinds: numeric, categorical, datetime, identifier, text. Identifier if values match email, phone, IBAN, NI-number or card patterns (at least 80%), if the name hints at personal data (name, email, phone, address, postcode, iban, ssn, ...) with high cardinality, if it is an id-like unique column, or a date of birth. Text if long free text. Numeric if more than 20 distinct values or non-integer; otherwise categorical. `clean_numeric_text` converts columns where at least 95% of values are numbers written as text and at least 20% carry a symbol, comma, point or percent sign.

**Copula (`synth.py`, `latent.py`).** Model: X_j = F_j^-1(Phi(Z_j)), Z ~ N(0, Sigma). Numerics keep their (0.5%-tail-trimmed) empirical distribution; categoricals keep frequencies (categories under 10 rows merged to OTHER, or nearest frequent value for numeric categoricals). Categories are ordered along the axis on which their centroids differ most across other columns (SVD on category-mean latent scores, two passes). Sigma estimated by a **Kendall's-tau bridge**: observed tau_jk = F(Sigma_jk; cut-points). Continuous pairs: Sigma = sin(pi tau / 2). Pairs involving a discrete column: tau(r) = 2 sum_ab p_ab (L_ab - M_ab), where p are bivariate-normal cell probabilities, L_ab = P(a' < a, b' < b), M_ab = P(a' < a, b' > b); solved for r with Brent's method. Bivariate normal CDF by Plackett's identity with r = sin(theta): Phi2 = Phi(h)Phi(k) + (1/2pi) integral_0^asin(r) exp(-(h^2 - 2hk sin t + k^2) / (2 cos^2 t)) dt (24-point Gauss-Legendre). Verified: matches SciPy to 1e-6; recovers true latent correlations to about 0.02. Each numeric column is also modelled inside the category (up to 50 levels) with eta^2 at least 0.02, using per-group quantile functions. Eigenvalue clipping makes Sigma positive definite.

**Tree generator (`tree.py`).** Autoregressive factorisation p(x) = product_j p(x_j | x_<j), columns in original order. Categorical: multi-class HistGradientBoosting. Numeric: equal-count rank bins B = 2^H (H at most 5, at least 40 rows per bin), a binary meta-tree of small classifiers picks the bin, value drawn by interpolated empirical quantile inside the bin; separate null-indicator classifier. Parameters: 30 rounds, depth 3, learning rate 0.3, min leaf 20; early stopping (validation 15%, patience 3) when at least 300 rows and at least 2 per class; categories capped at 64; trains on at most 100,000 rows. Probabilities of many-class columns are rescaled by iterative proportional fitting so batch means match class frequencies. Supports conditional sampling: the first k columns can be supplied (`known=`) and the rest generated given them.

**Wrappers (`delta.py`).** DeltaWrapper: for numeric/date pairs with |Pearson| at least 0.99, model residual r = x_j - (beta x_k + alpha) and add back. FDWrapper: for categorical pairs (A determines B in at least 99.9% of rows, A has more levels, NaN patterns equal), drop B, derive it after sampling; rare A values become "OTHER (parent)". Both implement a forward transform so conditional sampling still works.

**Fidelity score (`fidelity.py`).** On a generator fitted to 80%, judged on the 20%: marginal match (1 - KS for numbers, 1 - total variation for categories), association match (Spearman, correlation ratio, Cramer's V, mean absolute difference), business-style answers (group means within 10%, groups of at least 30 rows), classifier two-sample test (HistGradientBoosting, 5-fold CV AUC; score = clip(2(1 - AUC), 0, 1)). Each of the first three is divided by the real-vs-real ceiling (dropped if the ceiling is under 0.3). Overall = 100 x (0.25 query + 0.20 marginal + 0.25 association + 0.30 classifier). Grade: worst of overall, query and classifier; high at least 85, moderate at least 70, else low.

**Single attacks.** Nearest-record (DCR) attack and a density-ratio attack (DOMIAS-style, kNN k=5) distinguishing training rows from unseen rows; AUC, true-positive rate at 1% false alarms, rDCR, exact-copy rate versus the natural rate. Status: fail if AUC at least 0.70 or TPR at least 0.20 or copy excess over 5%; warning at 0.60 / 0.05 / 1%.

**Shadow-model test (`shadow.py`).** Train n generators on random halves; for T tracked records record the nearest-synthetic-row distance; per record compute a Welch-style t between shadows where the record was in versus out (negative t = closer when in; leak statistic L = -t). Observed mean and max of L versus a permutation null (shuffle membership per record, 200 to 500 permutations). Bands (heuristic, calibrated on four points): strong if mean at least 1.5 or (p_max < 0.01 and max over 2x null 95th percentile); moderate if mean at least 0.5 and p < 0.01; small effect if p < 0.05 and mean at least 0.1; else none. Calibration: clean generators about +0.1 to +0.6; a generator copying 10% of rows exactly about +0.7; full memorisation above +4.

**Selection (`engine._choose_backend`).** score = fidelity - privacy_weight x max(0, shadow mean effect); exclude "strong" (ai) or "moderate/strong" (share) leakers and anything the single attacks mark "fail"; copula wins ties within 1 point.

**Linked tables (`multitable.py`).** Parent gets `__n_<child>` count columns. Child "wide" training frame = parent's modelled columns (at most 12, prefixed `Parent__col`) first, then the child's own columns, joined on the key; the tree is fitted with the context columns marked skip, then sampled with `known=` set to each synthetic parent's context repeated by its synthetic child count. Foreign key set from the parent's synthetic key, primary keys replaced by fresh surrogates. Evaluation: split top-level parents 80/20 with all descendants; per table, classifier test on rows joined to the parent's columns (group-aware CV by parent); per link, KS match of children-per-parent counts and orphan rate.

**SQL guard (`sqlguard.py`).** Strips comments; single statement only; blocks insert/update/delete/drop/alter/create/attach/copy/export/import/install/load/pragma/call/etc. and file-reading functions; sqlglot parse must be SELECT/UNION; tables must be in the allowed set; DuckDB runs with `enable_external_access=false`, `lock_configuration=true`, 30 s timeout, 1000-row limit.

## 7. Safety and privacy properties (as built)
- Leak check compares real identifier/text values (and keys) of every table against all outbound text; blocks the request if any (values of at least 5 characters, up to 5,000 per column).
- Audit log stores system and user text plus a hash for every outbound message; API key is never logged (tested).
- Server binds to 127.0.0.1 only (verified from `/proc/net/tcp`), usage statistics off.
- Connector errors never include the API key.
- Tails of numeric columns are trimmed at 0.5% (privacy), which biases sums of skewed columns about 1 to 3% low.

## 8. Benchmarks (held-out rows; seaborn-data real sets; diamonds sampled to 12,000)

| dataset | rows | copula (score, classifier AUC, shadow effect) | tree | chosen (ai) |
|---|---|---|---|---|
| loans (fake) | 5000 | 94.3, 0.56, +0.11 | 97.9, 0.52, +0.36 | tree |
| three-way interaction (fake) | 4000 | 87.1, 0.66, +0.15 | 97.8, 0.52, +0.36 | tree |
| diamonds (real) | 12000 | 87.5, 0.69, +0.17 | 95.4, 0.56, +0.47 | tree |
| taxis (real) | 6433 | 76.0, 0.72, +0.10 | 86.9, 0.59, +0.40 | tree |
| titanic (real) | 891 | 88.1, 0.60, +0.21 | 94.8, 0.56, +0.49 | tree |
| penguins (real) | 344 | 96.9, 0.55, +0.58 | 92.4, 0.61, +0.58 | copula |
| linked retail (fake): customers / orders / items | 1500 / 5.6k / 10.6k | | AUC 0.50 / 0.53 / 0.53; overall 96.0 | tree |

With `--share` the copula is kept on loans, diamonds, taxis and titanic (leakage penalty). KPI check on demo loans: 3 of 5 queries within 10%, typical difference 0.5% to 2.6%, worst 13 to 15% on small groups. Demo planted structure carried through: average order amount by segment real 36.1 / 53.1 / 78.4 versus synthetic about 36 / 53 / 75.

## 9. Tests (58 passing, `tests/test_core.py`)
Profiling; both generators; Phi2 versus SciPy; bridge recovers latent correlation; fidelity thresholds; classifier detects broken generator; membership attack detects leaky and partly leaky generators; shadow test (strong for memorisation, moderate or worse for 10% copying, at most small for clean copula); difference and dependency wrappers; calibration of 60-category frequencies; interaction captured by tree but not copula; conditional sampling keeps known columns and follows them; auto selection; purpose weights; linked tables (key validity, no real values, structure, fidelity, asking across tables, validation errors, small root); both AI connectors against a fake HTTP server (headers, body, errors, key not logged); numeric-text cleaning; data check; KPI parsing and comparison; launcher script syntax; app server healthy and local-only. Run: `pip install -e ".[dev]" && pytest` (about 45 s).

## 10. Failures found along the way (useful lessons)
- Plain correlation on discretised data is badly attenuated; always estimate latent correlation properly.
- A single shared category axis cannot represent Pharmacy (expensive) and Frozen (low stock); stratify or condition.
- Column-level metrics are too generous; add a classifier test.
- Evaluation artefact: intentional rare-category merging looked like a flaw until both sides were harmonised.
- Clustered rows (many orders per customer) let the classifier memorise repeated values; use group-aware folds.
- Overfit conditional models inject spurious dependence on high-cardinality context (date); early stopping fixed it.
- Distance-based privacy checks passed generators that the shadow test flagged. Single attacks are weak; effect sizes with calibration are more honest.
- Overconfident many-class boosted classifiers produced wrong category frequencies; early stopping fixed it.
- Test-writing mistakes: shuffling all columns with the same permutation (rows just reordered); a case-sensitive HTTP header lookup; a mistyped threshold (0.75 for 0.5) that would hide a 10% copy as "small". Re-check calibration constants after any edit.
- A hidden grep filter ("warn") swallowed output lines containing the word "warning". Inspect raw output.

## 11. Configuration knobs (defaults)
`SynthConfig(min_category_count=10, clip_quantile=0.005, seed=42, identifiers="surrogate")`; `TreeSynthesizer(rounds=30, depth=3, height=5, max_categories=64, max_train_rows=100000, learning_rate=0.3, early_stop_classes=1, calib_mix=0.0, calib_iters=30)`; `MIN_NODE_ROWS=40`; `FDWrapper(min_count=10, cap=60, tol=0.999)`; `DeltaWrapper(threshold=0.99)`; `MIN_ROWS_FOR_HOLDOUT=300`; `PrivacyLayer(purpose="ai"|"share")` weights 5 / 40; `CTX_MAX=12`; shadow test deep (copula 12, tree 8 shadows, 200 records, 500 permutations, 3000 rows) or quick (10 / 8, 150, 200, 2000). Env vars: `ANTHROPIC_API_KEY`, `SYNTHLAYER_MODEL` (default `claude-sonnet-5-5`), `SYNTHLAYER_AUDIT`, `SYNTHLAYER_HOME` and `SYNTHLAYER_NO_BROWSER` (used by the launcher); the app port is set with `synthlayer ui --port N` (default: first free port from 8501).

## 12. Limitations and risks
- Not a privacy guarantee; no differential privacy; attacks can miss leakage; the tree generator keeps ranks closely and leaks more than the copula (effect about +0.4 vs +0.1 to +0.2).
- Real data will be messier; expect lower scores. Under about 900 rows the copula is as good or better; under 300 rows no hold-out is possible.
- Rare events and interactions of three or more columns remain weak; 200-category columns are hard; text columns are dropped.
- Not supported: many-to-many links, two parents, composite keys, per-entity time series, differential privacy, dashboards or charts.
- Tail trimming biases totals slightly low. Large data (more than 100,000 rows) not benchmarked; the tree trains on a 100,000-row sample.
- The AI can write a wrong query; the app shows the SQL and the real result so a human can check. The SQL guard is layered but not formally verified.
- Streamlit app has no login (local-only by design).
- Windows and Linux launchers do not exist; `.command` is Mac only and unsigned (Gatekeeper prompt).

## 13. Roadmap (priority order)
1. **Real-data trial** with one friendly business (written permission, on their machine, 5 to 10 KPI queries written first, `synthlayer check` and `synthlayer kpi`, show them the report not the data).
2. **Verify the untested:** run the Mac launcher on a Mac; run one real question against the live Anthropic API and against Ollama.
3. **Charts, dashboard spec and Excel export.** The AI writes a validated spec (allowed chart types, real column names, safe queries) from the fake schema; local code draws it from real data. Optional local narrative text. Works on a Mac, keeps the privacy boundary.
4. **Vetted analysis tools** (forecast, cohort retention, correlation) the AI can select and configure; no AI-written Python is executed.
5. **Privacy:** shadow-model test across linked tables; replicate the stronger shadow-model metric from Du and Li; optional differential-privacy generator; hyperparameter tuning (the benchmark paper says tuning matters).
6. **Product:** Windows launcher, signed Mac app, many-to-many links, composite keys, larger-data benchmarks, packaging as an installer.
7. **Power BI export** only if a customer asks: PBIP with PBIR and TMDL text files can be generated; Power BI Desktop is Windows-only, so a Mac user needs the browser service or a Windows VM; publishing puts real data in the customer's Microsoft tenant (RESEARCH.md 3.7).
8. **Commercial:** pricing tests, case study from the trial, short compliance note written with a lawyer (never "anonymous" or "GDPR compliant" without independent testing).

## 14. Go-to-market and trial playbook
Interview about 10 people at small regulated financial firms, multi-store retailers, or consultants and accountants. Ask: how do you get KPIs today; have you used ChatGPT or similar on client or store data, and if not, why; would you pay for AI on this data if it never left your computer, and how much; what stopped you before. Trial checklist (also in `GETTING_STARTED.md`): permission first; their computer; NDA if asked; fix what the data check reports; build; run the KPI check; show the report, not the data; do not promise anonymity, compliance or correct AI answers.

## 15. How to run and where things are
```
unzip; double-click SynthLayer.command   (first time: right-click, Open)      # Mac
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[ui]"   # developers
synthlayer demo | check | profile | synth | kpi | ask [--dry-run] | demo-multi | synth-multi | ask-multi | ui | doctor
pytest ; python benchmarks/compare_backends.py [--share] files.csv
```
File map: `profile.py` column types and number cleaning | `synth.py` copula | `latent.py` bridge estimator | `tree.py` boosted-tree generator | `delta.py` two wrappers | `fidelity.py` quality tests and single attacks | `shadow.py` shadow-model test | `engine.py` PrivacyLayer, selection, ask loop | `multitable.py` linked tables | `sqlguard.py` SQL checks and sandbox | `llm.py` connectors, audit log | `check.py` data check | `kpi.py` KPI check | `cli.py` commands, launcher helper, doctor | `ui.py` Streamlit app | `demo.py` fake data | `examples/loans_kpis.sql` | `benchmarks/compare_backends.py`.

## 16. Briefing to paste into a new assistant

> You are continuing a project called SynthLayer. Read `SYNTHLAYER_COMPLETE_WRITEUP.md` (and, if you need code, `synthlayer_all_source.md` or the zip) before answering.
>
> Goal: a local tool that lets a business use a cloud AI on private data without sending the data: build a statistically similar synthetic copy locally, let the AI see only schema plus fake rows and write read-only SQL, run it locally on the real data, and report fidelity and privacy.
>
> The user (Hamza, Bristol UK, MSc FinTech and Data Science, Mac user) wants honest, plain-English explanations, concrete recommendations, and no overclaiming. He delegated product decisions to you ("whichever way you think is best").
>
> State of play: working prototype, 58 passing tests, benchmarks on public datasets. NOT done: a real-data trial; live Anthropic/Ollama calls; the Mac launcher on a real Mac; any formal privacy guarantee; charts, dashboards, Excel export. Never claim the output is anonymous or GDPR compliant. Never send real rows, results or errors to the AI. Keep every AI output mechanically checkable (SQL today; chart specs next). Re-run the tests after every change and keep a snapshot zip. After any edit to calibration constants (shadow bands, scoring weights, early-stopping guards), re-run the benchmark and the validation tests.
>
> Suggested next steps in order: (1) help plan and run a real-data trial; (2) verify untested pieces; (3) build chart/dashboard spec with local rendering and Excel export; (4) vetted analysis tools; (5) stronger privacy evidence.
