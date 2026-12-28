# Reading list (found via web search; I saw abstracts and excerpts, not every paper in full)

## The maths behind the synthesiser
- Fan, Liu, Ning, Zou (2017). *High Dimensional Semiparametric Latent Graphical Model for Mixed Data.* JRSS-B 79(2).
  arXiv:1404.7236. -> the Kendall's-tau bridge function used in `latent.py`.
- Hoff (2007/08). *Extending the rank likelihood for semiparametric copula estimation.* arXiv:math/0610413.
  -> Bayesian alternative for mixed discrete/continuous data; slower, more exact.
- Dey & Zipunnikov. *Semiparametric Gaussian Copula Regression modeling for Mixed Data Types.* arXiv:2205.06868.
  -> extends the latent-copula approach to ordinal data.

## Read these first (they decided what was built)
- Achterberg, Haas, van Dijk, Spruit (2026). *XGenBoost: Synthesizing Small and Large Tabular Datasets with XGBoost.*
  arXiv:2603.06904. -> the autoregressive boosted-tree generator in `tree.py`; also shows ARF ranking low on
  relationships and downstream use.
- Du & Li (2025). *Systematic Assessment of Tabular Data Synthesis.* arXiv:2402.06806 (ACM CCS). -> no single
  generator wins; strongest fidelity came with the worst membership privacy; published attacks are often too weak;
  tuning matters; its shadow-model approach is the stronger privacy test to add next.

## Better generators
- Watson, Blesch, Kapar, Wright (2023). *Adversarial Random Forests for Density Estimation and Generative Modeling.*
  AISTATS. arXiv:2205.09435. -> tree-based, fast, laptop-friendly; candidate second backend.
- *Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space* (TabSyn). arXiv:2310.09656.
- Kotelnikov et al. *TabDDPM: Modelling Tabular Data with Diffusion Models.* ICML 2023.
- Borisov et al. *Language Models are Realistic Tabular Data Generators* (GReaT). arXiv:2210.06280.
- *TabularARGN* (basis of the MOSTLY AI SDK). arXiv:2501.12012.

## Benchmarks and surveys (start here)
- *Systematic Assessment of Tabular Data Synthesis.* arXiv:2402.06806.
- *Tabular Data Generation Models: An In-Depth Survey and Performance Benchmarks with Extensive Tuning.* arXiv:2406.12945.
- *A Survey on Deep Learning Approaches for Tabular Data Generation.* arXiv:2503.05954.
- *Benchmarking Tabular Data Synthesis: Evaluating Tools, Metrics, and Datasets on Prosumer Hardware.*
  Data Science Journal (2025), doi:10.5334/dsj-2025-037.

## Privacy evaluation
- *The DCR Delusion: Measuring the Privacy Risk of Synthetic Data.* arXiv:2505.01524.
- *Synth-MIA: A Testbed for Auditing Privacy Leakage in Tabular Data Synthesis.* arXiv:2509.18014.
- *Sharing is CAIRing: Characterizing Principles and Assessing Properties of Universal Privacy Evaluation for
  Synthetic Tabular Data.* arXiv:2312.12216.

## Used in the privacy test
- Du & Li (2025), *Systematic Assessment of Tabular Data Synthesis* (above): the idea of comparing the same record across many
  shadow-trained generators, rather than relying on one attack. `shadow.py` is inspired by it and is not a replication.
