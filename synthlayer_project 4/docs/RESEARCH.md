# SynthLayer research file

Everything I looked up while building SynthLayer, with how reliable each item is.

**Provenance labels**
- `[READ]`: I fetched and read the paper text during the project.
- `[SNIPPET]`: I only saw a search-result excerpt or abstract. Treat claims as leads, verify at the source.
- `[KNOWLEDGE]`: from my own background knowledge, not checked by search in this project. Verify before relying on it.
- Web-search facts about companies, prices and market size come from marketing pages and blog roundups. They are unreliable by nature; two sources often disagreed.

Dates: the work ran up to late December 2026.

---

## 1. Local open-source models (first research stage)

Question asked: which small open models can run locally so no AI company receives the data? All from blog roundups `[SNIPPET]`; **confirm licences on each model's own page before shipping a product**.

| Model | Size | Licence (as reported) | Note |
|---|---|---|---|
| Qwen3-8B | 8B | Apache 2.0 | needs ~5.2 GB at Q4, 8 GB RAM; thinking / non-thinking switch; recommended default |
| Qwen2.5-Coder | 7B to 32B | see model card | strong at SQL/pandas; 32B needs a 24 GB GPU |
| Gemma 4 E4B | ~4.5B | Apache 2.0 (sources disagree; Gemma 3 had custom terms) | agents, tool calling |
| SmolLM3-3B | 3B | Apache 2.0 | 128K context, fully open training pipeline |
| Phi-4-mini | 3.8B | MIT | ~4 GB RAM; reasoning and maths; can be formulaic |
| DeepSeek-R1 distills | 1.5B, 8B | MIT | chain-of-thought |
| Mistral Small 4 | large | Apache 2.0 | needs a datacentre GPU |
| Llama 3.x / 4 | various | Llama licence | restrictions: 700M monthly-user clause, attribution; one source claimed EU restrictions for Llama 4 |

Runtimes: Ollama (local API on `localhost:11434`), LM Studio (GUI), Jan (open source, offline by default), llama.cpp (engine underneath most), Open WebUI (browser chat on Ollama).
SynthLayer default local model string: `qwen2.5-coder:7b`.

## 2. Purpose-built tools for tabular synthesis and text-to-SQL

`[SNIPPET]` unless noted.
- **MOSTLY AI SDK** (TabularARGN), Apache 2.0, runs locally; supports multi-table. Platform deploys on Kubernetes/OpenShift.
- **SDV** (Synthetic Data Vault): Gaussian Copula, CTGAN, TVAE; one source says it moved from MIT to a Business Source Licence (so avoid as a commercial dependency without legal review).
- **GReaT** (fine-tunes an LLM on a table), **TabGAN**, **Syda** (schema-driven, LLM-first), **AI Synthetic Data Studio** (offline with Ollama).
- Text-to-SQL models: **OmniSQL** (7B/14B/32B, fully released), **SQLCoder** (7B-2 about 3.1 GB at int4), **Arctic-Text2SQL-R1** (Snowflake), **Prem-1B-SQL**. App layers: WrenAI, Vanna, PremSQL. For large schemas, retrieving only the relevant tables beats pasting everything.
- Fine-tuning route: LoRA / QLoRA on a small base model (Unsloth on NVIDIA, MLX-LM on Mac) `[KNOWLEDGE]`. Fine-tuned text-to-SQL models often generalise poorly to new schemas, so per-customer fine-tuning is costly. SynthLayer does not fine-tune anything.

## 3. Market and competitor research

### 3.1 Generic synthetic-data vendors (crowded and consolidating) `[SNIPPET]`
- **MOSTLY AI**: open-source SDK plus enterprise platform. Reported self-serve tier about $3,000 per month, self-hosted enterprise climbing towards about $12,000 per month.
- **Tonic.ai**: Structural (database de-identification and synthesis), Fabricate (from schemas), Textual (text redaction and synthesis; self-hosted option). Closest commercial match to "swap real for fake before an LLM", but aimed at text and developer test data.
- **Gretel**: acquired by NVIDIA (now NeMo Data Designer). Multiple sources.
- **Hazy**: acquired by SAS. **YData**: one source says KPMG acquired it. **Syntho**: quote-only pricing, no free tier; one source says it acquired MOSTLY AI's brand assets in June 2026 (a later search summary still listed MOSTLY AI as active; treat as unconfirmed).
- **BlueGen.ai**, **Synthehol** (self-described compliance-first, on-premise, air-gapped-ready), **Synthesized**, **SDV Enterprise**.
- Consolidation is itself a signal: acquirers want this technology (exit route), and the large players can bundle it.
- UK private-AI consultancies found when searching "air-gapped / self-hosted": Flowing Mind, NIAXO, Aventail (services, not software).

### 3.2 Text redaction / LLM privacy gateways (a recognised pattern) `[SNIPPET]`
Microsoft Presidio, LLM Guard, Philter, Portkey, Requesty, Bifrost, LiteLLM (has a Presidio pre-call hook), Skyflow, Protecto, LLM-Shield, Lyzr Opencontroller, Tonic Textual. They mask or swap entities in text prompts (reversible token maps). They generally do not synthesise whole tables for analytics. Guides say none of them guarantees anonymisation or compliance.

### 3.3 Prior art for the SynthLayer architecture (so it is not novel) `[SNIPPET]`
- LADAL tutorial: local model makes a synthetic proxy, cloud AI writes code, researcher runs it locally on real data.
- VeilAnalytics (schema-only text-to-SQL, DuckDB-WASM in the browser), Enterprise AI Analyst (GitHub, AurelienB20: semantic layer, SQL allow-list, read-only role), LFEDS (hackathon school-district analytics with a local fine-tuned Qwen2.5-Coder-14B), llm-redactor, ShadowVault.
- Conclusion at the time: the architecture is known; the gap is a supported product combining structured-data synthesis, fidelity scoring, audit and a vertical focus. A caution: my searches were limited.

### 3.4 Retail analytics competition `[SNIPPET]`
POS vendors bundle AI for free: Lightspeed AI, Square AI, Shopify Sidekick. Inventory analytics apps (a roundup lists seven for independent retailers; Prediko offers 20+ reports). Their data already sits with the vendor, so privacy is a weak selling point for tiny shops; stronger for multi-store chains, spreadsheet-based shops, and shops that share data with consultants or lenders.

### 3.5 Market size (sources disagree wildly) `[SNIPPET]`
- Synthetic data generation market 2025: about $604M (one report, growing to about $6.9B by 2034 at 31.1% CAGR) versus about $3.62B (another). CAGRs quoted 27% to 46%.
- Technavio: BFSI is the largest end-user share (2024). Another source: healthcare about 16% in 2026; manufacturing fastest-growing at about 32% CAGR; tabular is the largest data type.
- One industry write-up claims 75% of large banks rely on synthetic data for AI projects (unverified).
- A VC would ignore top-down numbers and build bottom-up (illustration: 100 firms at 1,000 GBP per month is 1.2M GBP per year; the price is my untested assumption).

### 3.6 Regulators and law `[SNIPPET]`
- FCA with the Alan Turing Institute, Plenitude and Napier AI built a synthetic anti-money-laundering dataset for the FCA Digital Sandbox (a free dataset, so do not compete on generic AML data; it also shows regulator appetite).
- A search summary said that under UK GDPR and EDPB guidance, synthetic data is only outside data-protection scope if it can be shown to resist singling out, linkage and inference. Not verified at source; read the regulator guidance and get legal advice before any claim.

### 3.7 Power BI (for the dashboard idea) `[SNIPPET]`
- Power BI Desktop is Windows-only; on a Mac use the Power BI service in a browser or a Windows VM/remote PC (multiple sources).
- Power BI Projects (PBIP) store reports as text: PBIR (report) and TMDL (semantic model). Since January 2026 new reports use PBIR by default (Microsoft blog). A "Desktop Bridge" preview (June 2026 release) lets AI agents edit a PBIP and hot-reload it.
- A third-party tool (`pbix-mcp`) writes .pbix files without Desktop by reverse-engineering the format. Unofficial.
- Publishing to the Power BI service stores data in the customer's Microsoft tenant (a trust decision, `[KNOWLEDGE]`).

## 4. Papers

### 4.1 Read in full `[READ]`
1. **Achterberg, Haas, van Dijk, Spruit (2026). XGenBoost: Synthesizing Small and Large Tabular Datasets with XGBoost.** arXiv:2603.06904.
   - Autoregressive boosted trees (XGenB-AR): each column conditioned on earlier ones; numerics via equal-count rank bins and a hierarchical (binary meta-tree) classifier, de-quantised with an interpolated empirical quantile function; categoricals via multi-class classifier; low capacity (30 rounds, depth 3, tree height 5) for privacy.
   - Best fidelity and training time on the large benchmark, CPU-friendly; diffusion variant (XGenB-DF) better on small data but needs hundreds of models and has higher privacy risk.
   - ARF ranked low on relationships and downstream use in its benchmarks. This reversed my earlier suggestion to use ARF.
   - Warns that preserved rank-order structure can raise privacy risk and that DCR is debatable. Led to `tree.py`.
2. **Du and Li (2025). Systematic Assessment of Tabular Data Synthesis.** arXiv:2402.06806 (ACM CCS 2025).
   - No single generator wins. Strongest fidelity (diffusion models such as TabDDPM) came with the worst membership privacy; CTGAN performed poorly; statistical methods are competitive and safer; tuning matters a lot.
   - Distance-to-closest-record and common membership attacks are often too weak to separate privacy levels; a shadow-model approach is stronger. Inspired `shadow.py` (not a replication of their metric).

### 4.2 Seen only as abstracts or excerpts `[SNIPPET]` (verify before citing)
Latent copula maths:
- Fan, Liu, Ning, Zou (2017). *High Dimensional Semiparametric Latent Graphical Model for Mixed Data.* JRSS-B. arXiv:1404.7236. Kendall's-tau "bridge function" linking observed rank association to the latent Gaussian correlation, with explicit forms for continuous, binary and mixed pairs. Basis of `latent.py` (the explicit formulas I implemented are `[KNOWLEDGE]` and were verified numerically, see HANDOFF section 6).
- Hoff. *Extending the rank likelihood for semiparametric copula estimation.* arXiv:math/0610413. Bayesian method for mixed data; slower, not implemented.
- *Semiparametric Gaussian Copula Regression modeling for Mixed Data Types.* arXiv:2205.06868 (authors in my notes as Dey and Zipunnikov; verify).
- *Sparse semiparametric canonical correlation analysis for data of mixed types.* arXiv:1807.05274 (seen in results only).

Generators:
- Watson, Blesch, Kapar, Wright (2023). *Adversarial Random Forests for Density Estimation and Generative Modeling.* AISTATS. arXiv:2205.09435. (And a 2026 epidemiology replication study using ARF, PMC13525842.)
- *Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space* (TabSyn). arXiv:2310.09656. Its evaluation uses low-order statistics, classifier two-sample test, alpha-precision / beta-recall, DCR, downstream utility.
- Kotelnikov et al. *TabDDPM*, ICML 2023. Borisov et al. *GReaT*, arXiv:2210.06280. *TabularARGN*, arXiv:2501.12012.

Surveys and benchmarks:
- *Tabular Data Generation Models: An In-Depth Survey and Performance Benchmarks with Extensive Tuning.* arXiv:2406.12945.
- *A Survey on Deep Learning Approaches for Tabular Data Generation.* arXiv:2503.05954.
- *A Comprehensive Survey of Synthetic Tabular Data Generation.* arXiv:2504.16506.
- *Benchmarking Tabular Data Synthesis: Evaluating Tools, Metrics, and Datasets on Prosumer Hardware.* Data Science Journal 2025, doi:10.5334/dsj-2025-037.

Privacy evaluation:
- *The DCR Delusion: Measuring the Privacy Risk of Synthetic Data.* arXiv:2505.01524. Distance-based metrics fail to identify leakage; membership inference is the better test.
- *Synth-MIA: A Testbed for Auditing Privacy Leakage in Tabular Data Synthesis.* arXiv:2509.18014.
- *Sharing is CAIRing: Characterizing Principles and Assessing Properties of Universal Privacy Evaluation for Synthetic Tabular Data.* arXiv:2312.12216.
- Others seen in results, not read: *Risk In Context: Benchmarking Privacy Leakage of Foundation Models in Synthetic Tabular Data Generation* (arXiv:2507.17066); *Differentially Private Synthetic Data via APIs 4: Tabular Data* (arXiv:2606.08259); *Generating High-quality Privacy-preserving Synthetic Data* (arXiv:2602.06390); *Disjoint Generation of Synthetic Data* (arXiv:2507.19700); *On Privacy in Data-Space Tabular Diffusion Models* (arXiv:2605.06835). Differentially private synthesisers such as MST and PrivSyn were reported as strong among DP methods.

### 4.3 How to find more
Start with the surveys above, then follow references and "Cited by" in Google Scholar or Semantic Scholar. Search terms: "Gaussian copula mixed data", "latent Gaussian copula", "polychoric correlation", "membership inference synthetic tabular data", "distance to closest record", "TabDDPM", "tabular diffusion privacy", "differentially private synthetic tabular data", "text-to-SQL privacy". arXiv categories: stat.ML, cs.LG, cs.CR.

## 5. Datasets used for testing

Fake (generated by `synthlayer/demo.py`): loan applications (5,000 rows, with names, emails, phones); linked retail tables customers to orders to order_items with planted structure; a three-way interaction table (label = XOR of two signs).

Real public (seaborn-data on GitHub, `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/<name>.csv`): `diamonds` (53,940 rows; 12,000 sampled), `taxis` (6,433 rows; timestamps, 200 zones), `titanic` (891), `penguins` (344), `tips` (244, too small to hold out). None contain personal contact data.

## 6. Claims that came from my own knowledge (verify)
- Explicit bridge functions for binary and binary-continuous pairs in Fan et al.; the general ordinal version I derived and checked numerically.
- Plackett's identity and the substitution r = sin(theta) for the bivariate normal CDF; checked against SciPy to 1e-6.
- scikit-learn's histogram gradient boosting requires at least 2 members per class for a stratified validation split.
- Anthropic Messages API format (`x-api-key`, `anthropic-version: 2023-06-01`); only tested against a fake server.
- UCI datasets that could serve as finance benchmarks (credit-card default, German credit) and public retail datasets (M5, Rossmann, Instacart, Online Retail); not downloaded or tested.
