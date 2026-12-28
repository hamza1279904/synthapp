"""Compare the copula and tree generators on real public datasets (scored on held-out rows).

Usage:  python benchmarks/compare_backends.py data1.csv data2.csv ...
Example data (seaborn-data on GitHub): diamonds.csv, taxis.csv, titanic.csv, penguins.csv
Always includes two built-in fake tables: loans, and a three-way interaction that pairwise statistics cannot see.
Tables over 12,000 rows are subsampled to keep the run short."""
import sys
import warnings

import numpy as np
import pandas as pd

from synthlayer import PrivacyLayer
from synthlayer.demo import make_loans

warnings.filterwarnings("ignore")


def interaction_data(n=4000, seed=0):
    r = np.random.default_rng(seed)
    a, b, c = r.normal(size=n), r.normal(size=n), r.normal(size=n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "label": np.where((a > 0) ^ (b > 0), "pos", "neg")})


def main(paths, purpose="ai"):
    sets = [("loans (fake)", make_loans(5000)), ("three-way interaction (fake)", interaction_data())]
    for p in paths:
        d = pd.read_csv(p)
        sets.append((p.split("/")[-1], d.sample(12000, random_state=0) if len(d) > 12000 else d))
    print(f"{'dataset':30s} {'rows':>6s}  {'generator':8s} {'score':>6s} {'classifier AUC':>14s} {'assoc':>6s} {'single attacks':>16s} {'shadow effect':>14s} {'combined':>8s} {'sec':>5s}")
    for name, d in sets:
        pl = PrivacyLayer(d, backend="auto", purpose=purpose)
        if not pl.comparison:
            print(f"{name:30s} {len(d):6d}  (fewer than 300 rows: no held-out comparison; used {pl.backend})")
            continue
        for r in pl.comparison:
            if "error" in r:
                print(f"{name:30s} {len(d):6d}  {r['backend']:8s} ERROR {r['error']}")
                continue
            print(f"{name:30s} {len(d):6d}  {r['backend']:8s} {r['overall']:6.1f} {r['c2st_auc']:14.2f} {r['association']:6.3f} "
                  f"{r['privacy']:>16s} {r['shadow_effect']:+8.2f} ({r['shadow'][:5]}) {r['score']:8.1f} {r['seconds']:5.1f}{'  <- chosen' if r['chosen'] else ''}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args, "share" if "--share" in sys.argv else "ai")
