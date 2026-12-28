import json

import numpy as np
import pandas as pd
import pytest

from synthlayer import AskError, PrivacyLayer
from synthlayer.demo import make_loans
from synthlayer.llm import AuditLog, CallableLLM
from synthlayer.profile import profile_dataframe
from synthlayer.sqlguard import SQLRejected, validate_sql


@pytest.fixture(scope="module")
def df():
    return make_loans(4000)


@pytest.fixture(scope="module")
def pl(df):
    return PrivacyLayer(df, backend="copula")


def test_profile_flags_identifiers(df):
    p = profile_dataframe(df)
    for c in ("customer_id", "customer_name", "email", "phone"):
        assert p[c].kind == "identifier", c
    assert p["term_months"].kind == "categorical"
    assert p["annual_income"].kind == "numeric"
    assert p["application_date"].kind == "datetime"


def test_synthetic_has_no_real_identifiers(df, pl):
    s = pl.synthetic
    assert list(s.columns) == list(df.columns)
    assert len(s) == len(df)
    for c in ("customer_id", "customer_name", "email", "phone"):
        assert not set(s[c].astype(str)) & set(df[c].astype(str))


def test_fidelity_is_high_on_demo(pl):
    f = pl.fidelity()
    assert f["holdout"] and f["overall"] >= 85
    assert f["query"]["within_tol"] >= 0.85
    assert f["c2st_auc"] < 0.70
    assert f["privacy_status"] == "no leakage found", f["flags"]
    assert f["privacy"]["exact_match_rate"] < 0.01


def test_rare_categories_merged():
    d = make_loans(3000)
    d.loc[:2, "region"] = "Rare Place"  # 3 rows, below threshold
    assert "Rare Place" not in PrivacyLayer(d, backend="copula").synthetic["region"].unique()


@pytest.mark.parametrize("sql", [
    "DROP TABLE data", "SELECT 1; SELECT 2", "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM other_table", "UPDATE data SET age = 1", "COPY data TO 'x.csv'",
    "ATTACH 'x.db'", "",
])
def test_sql_guard_rejects(sql):
    with pytest.raises(SQLRejected):
        validate_sql(sql)


def test_sql_guard_accepts_cte():
    validate_sql("WITH t AS (SELECT region, AVG(loan_amount) a FROM data GROUP BY 1) SELECT * FROM t ORDER BY a")


def test_ask_end_to_end_and_audit(df, pl, tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    sql = "SELECT region, AVG(defaulted) AS default_rate FROM data GROUP BY region ORDER BY region"
    llm = CallableLLM(lambda s, u: f"```sql\n{sql}\n```", audit)
    r = pl.ask("default rate by region?", llm)
    expected = df.groupby("region")["defaulted"].mean().sort_index()
    assert np.allclose(r.real.set_index("region")["default_rate"].sort_index(), expected)
    assert r.comparison["comparable"] and r.comparison["verdict"] in ("close", "moderate")
    logged = (tmp_path / "audit.jsonl").read_text()
    assert json.loads(logged.splitlines()[0])["sha256"]
    assert not any(e in logged for e in df["email"].head(200))  # real emails never left


def test_ask_repairs_bad_sql(df, pl, tmp_path):
    calls = []

    def fn(system, user):
        calls.append(user)
        return "SELECT nope FROM data" if len(calls) == 1 else "SELECT COUNT(*) AS n FROM data"

    r = pl.ask("how many rows?", CallableLLM(fn))
    assert len(calls) == 2 and int(r.real["n"][0]) == len(df)
    assert "Error when tested on synthetic data" in calls[1]


def test_ask_rejects_unsafe_sql(pl):
    with pytest.raises(AskError):
        pl.ask("x", CallableLLM(lambda s, u: "DROP TABLE data"), max_repairs=1)


def test_leak_check_blocks_real_identifier(df, pl):
    with pytest.raises(AskError):
        pl.preview(f"tell me about {df['email'][0]}")


def test_category_to_numeric_relationships_preserved():
    """Retail-style data: price/stock depend strongly on category."""
    rng = np.random.default_rng(1)
    n = 3000
    cat = rng.choice(["Dairy", "Bakery", "Frozen", "Pharmacy"], n, p=[.3, .3, .25, .15])
    cost = np.round(rng.lognormal(1.2, .6, n), 2) * np.where(cat == "Pharmacy", 3, 1)
    stock = np.where(cat == "Frozen", rng.poisson(20, n), rng.poisson(40, n))
    real = pd.DataFrame({"sku": [f"S{i:05d}" for i in range(n)], "category": cat, "unit_cost": cost, "stock": stock})
    syn = PrivacyLayer(real, backend="copula").synthetic
    for col in ("unit_cost", "stock"):
        a, b = real.groupby("category")[col].mean(), syn.groupby("category")[col].mean()
        assert ((a - b).abs() / a).max() < 0.10, col


# ---- statistical machinery -------------------------------------------------------------
from scipy.stats import multivariate_normal, norm  # noqa: E402

from synthlayer.fidelity import c2st, evaluate, membership  # noqa: E402
from synthlayer.latent import _phi2, latent_corr_ordinal  # noqa: E402
from synthlayer.synth import CopulaSynthesizer  # noqa: E402


@pytest.mark.parametrize("h,k,r", [(0.3, -0.5, 0.6), (1.2, 0.8, -0.7), (-1.0, 0.0, 0.9)])
def test_bivariate_normal_cdf_matches_scipy(h, k, r):
    ref = multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([h, k])
    assert abs(float(_phi2(h, k, r)) - ref) < 1e-6


@pytest.mark.parametrize("r_true", [0.2, 0.5, -0.6, 0.8])
def test_bridge_recovers_latent_correlation(r_true):
    rng = np.random.default_rng(0)
    z = rng.multivariate_normal([0, 0], [[1, r_true], [r_true, 1]], 30000)
    binary = (z[:, 0] > norm.ppf(0.9)).astype(int)
    ordinal = np.digitize(z[:, 0], norm.ppf([0.25, 0.5, 0.9]))
    bins = np.digitize(z[:, 1], np.quantile(z[:, 1], np.linspace(0, 1, 25)[1:-1]))
    assert abs(latent_corr_ordinal(binary, bins) - r_true) < 0.05
    assert abs(latent_corr_ordinal(ordinal, bins) - r_true) < 0.05
    assert abs(np.corrcoef(binary, z[:, 1])[0, 1]) < abs(r_true) * 0.8  # naive Pearson is attenuated


@pytest.fixture(scope="module")
def split():
    d = make_loans(5000)
    prof = profile_dataframe(d)
    idx = np.random.default_rng(0).permutation(len(d))
    train, hold = d.iloc[idx[:4000]].reset_index(drop=True), d.iloc[idx[4000:]].reset_index(drop=True)
    cols = [c for c, i in prof.items() if i.kind in ("numeric", "datetime", "categorical")]
    return train, hold, prof, cols, CopulaSynthesizer().fit(train, prof).sample(4000)


def test_c2st_detects_broken_generator(split):
    train, hold, prof, cols, good = split
    broken = good.copy()
    for i, c in enumerate(cols):  # independent shuffle per column: right marginals, no relationships
        broken[c] = good[c].sample(frac=1, random_state=100 + i).to_numpy()
    assert c2st(hold, good, prof, cols) < 0.65
    assert c2st(hold, broken, prof, cols) > 0.72


def test_membership_attack_detects_leaky_generator(split):
    train, hold, prof, cols, good = split
    leaky = train.copy()
    rng = np.random.default_rng(1)
    for c in cols:
        if prof[c].kind == "numeric":
            leaky[c] = leaky[c] * (1 + rng.normal(0, 0.01, len(leaky)))
    assert membership(train, hold, good, prof, cols)["auc"] < 0.60
    assert membership(train, hold, leaky, prof, cols)["auc"] > 0.90


def test_partial_leak_is_flagged(split):
    train, hold, prof, cols, good = split
    partial = pd.concat([train.iloc[:400], good.iloc[400:]], ignore_index=True)
    res = evaluate(train, hold, partial, prof)
    assert res["privacy_status"] in ("warning", "fail")


def test_small_table_skips_holdout():
    res = PrivacyLayer(make_loans(120), backend="copula").fidelity()
    assert res["holdout"] is False and res["privacy"] is None and res["privacy_status"] == "not tested"
    assert any("Fewer than" in f for f in res["flags"])


# ---- tree generator, difference wrapper, dependency wrapper, automatic selection ----------
from synthlayer.delta import DeltaWrapper, FDWrapper  # noqa: E402
from synthlayer.tree import TreeSynthesizer  # noqa: E402


def _interaction(n=4000, seed=0):
    r = np.random.default_rng(seed)
    a, b, c = r.normal(size=n), r.normal(size=n), r.normal(size=n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "label": np.where((a > 0) ^ (b > 0), "pos", "neg")})


def test_tree_captures_interaction_that_copula_cannot():
    d = _interaction()
    prof = profile_dataframe(d)
    idx = np.random.default_rng(0).permutation(len(d))
    train, hold = d.iloc[idx[:3200]], d.iloc[idx[3200:]]
    cols = list(d.columns)
    a_tree = c2st(hold, TreeSynthesizer().fit(train, prof).sample(3200), prof, cols)
    a_cop = c2st(hold, CopulaSynthesizer().fit(train, prof).sample(3200), prof, cols)
    assert a_tree < 0.58 and a_cop > 0.60 and a_tree < a_cop


def test_tree_output_schema_and_no_real_identifiers(df):
    prof = profile_dataframe(df)
    s = TreeSynthesizer().fit(df, prof).sample(1000)
    assert list(s.columns) == list(df.columns) and len(s) == 1000
    for c in ("customer_id", "customer_name", "email", "phone"):
        assert not set(s[c].astype(str)) & set(df[c].astype(str))
    a, b = df.groupby("region")["annual_income"].mean(), s.groupby("region")["annual_income"].mean()
    assert ((a - b).abs() / a).max() < 0.15


def test_high_cardinality_category_frequencies_are_calibrated():
    r = np.random.default_rng(0)
    n = 5000
    zipf = r.zipf(1.6, n).clip(max=60)
    d = pd.DataFrame({"zone": [f"Z{k}" for k in zipf], "x": r.normal(size=n) + zipf * 0.1, "y": r.normal(size=n)})
    s = TreeSynthesizer().fit(d, profile_dataframe(d)).sample(n)
    p, q = d.zone.value_counts(normalize=True), s.zone.value_counts(normalize=True)
    idx = p.index.union(q.index)
    assert 0.5 * (p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum() < 0.12


@pytest.mark.parametrize("backend", ["copula", "tree"])
def test_difference_wrapper_keeps_end_after_start(backend):
    r = np.random.default_rng(0)
    n = 3000
    start = pd.Timestamp("2024-03-01") + pd.to_timedelta(r.integers(0, 30 * 86400, n), unit="s")
    d = pd.DataFrame({"start": start, "end": start + pd.to_timedelta(r.gamma(2, 300, n), unit="s"),
                      "fare": r.gamma(3, 5, n).round(2)})
    gen = DeltaWrapper(BACKENDS_FOR_TEST[backend]()).fit(d, profile_dataframe(d))
    s = gen.sample(n)
    dur_r = (d.end - d.start).dt.total_seconds()
    dur_s = (s.end - s.start).dt.total_seconds()
    assert (dur_s < 0).mean() < 0.01
    assert abs(dur_s.median() - dur_r.median()) / dur_r.median() < 0.15


def test_dependency_wrapper_never_creates_impossible_combinations():
    r = np.random.default_rng(0)
    n = 4000
    zone = r.zipf(1.4, n).clip(max=120)
    d = pd.DataFrame({"zone": [f"Z{k:03d}" for k in zone], "borough": [f"B{k % 5}" for k in zone],
                      "amount": r.gamma(2, 10, n).round(2)})
    gen = FDWrapper(DeltaWrapper(TreeSynthesizer())).fit(d, profile_dataframe(d))
    assert gen.deps == {"borough": "zone"}
    s = gen.sample(n)
    ok = set(map(tuple, d[["zone", "borough"]].drop_duplicates().values))
    named = s[~s.zone.str.startswith("OTHER")]
    assert pd.Series(list(zip(named.zone, named.borough))).isin(ok).all()
    other = s[s.zone.str.startswith("OTHER")]
    assert (other.zone.str.extract(r"\((.*)\)")[0] == other.borough).all()  # bucket keeps its parent


def test_auto_backend_compares_and_reports():
    pl = PrivacyLayer(make_loans(2500), backend="auto")
    assert pl.backend in ("copula", "tree") and len(pl.comparison) == 2
    assert sum(r["chosen"] for r in pl.comparison) == 1
    assert "Generators compared" in pl.report()


def test_auto_backend_falls_back_to_copula_for_tiny_tables():
    pl = PrivacyLayer(make_loans(120), backend="auto")
    assert pl.backend == "copula" and pl.comparison == []


BACKENDS_FOR_TEST = {"copula": CopulaSynthesizer, "tree": TreeSynthesizer}


# ---- AI connectors against a local fake server (checks request and response formats) ----
import http.server  # noqa: E402
import threading  # noqa: E402

from synthlayer.llm import AnthropicLLM, OllamaLLM  # noqa: E402


class _Fake(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        sql = "```sql\nSELECT region, COUNT(*) AS n FROM data GROUP BY region ORDER BY region\n```"
        if self.headers.get("x-api-key") == "bad":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"invalid x-api-key"}')
            return
        out = ({"content": [{"type": "text", "text": sql}]} if self.path == "/v1/messages"
               else {"message": {"role": "assistant", "content": sql}})
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def fake_server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_anthropic_connector_request_format_and_end_to_end(df, pl, fake_server, tmp_path):
    _Fake.seen.clear()
    llm = AnthropicLLM(api_key="k-test", model="m-test", audit=AuditLog(tmp_path / "a.jsonl"), base_url=fake_server)
    r = pl.ask("how many per region?", llm)
    path, headers, body = _Fake.seen[0]
    assert path == "/v1/messages" and headers["x-api-key"] == "k-test" and headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == "m-test" and body["messages"][0]["role"] == "user" and "system" in body and body["max_tokens"] > 0
    assert r.real.set_index("region")["n"].to_dict() == df["region"].value_counts().to_dict()
    assert "k-test" not in (tmp_path / "a.jsonl").read_text()          # key never logged
    assert not any(e in json.dumps(body) for e in df["email"].head(300))  # no real identifiers sent


def test_ollama_connector_end_to_end(df, pl, fake_server, tmp_path):
    _Fake.seen.clear()
    r = pl.ask("how many per region?", OllamaLLM("q-test", url=fake_server, audit=AuditLog(tmp_path / "o.jsonl")))
    assert _Fake.seen[0][0] == "/api/chat" and _Fake.seen[0][2]["stream"] is False
    assert int(r.real["n"].sum()) == len(df)


def test_connector_errors_are_clear_and_do_not_leak_the_key(fake_server, tmp_path):
    with pytest.raises(RuntimeError) as e:
        AnthropicLLM(api_key="bad", audit=AuditLog(tmp_path / "x.jsonl"), base_url=fake_server).complete("s", "u")
    assert "401" in str(e.value) and "bad" not in str(e.value).replace("invalid x-api-key", "")
    with pytest.raises(RuntimeError, match="Could not reach"):
        OllamaLLM("m", url="http://127.0.0.1:9", audit=AuditLog(tmp_path / "y.jsonl")).complete("s", "u")
    with pytest.raises(RuntimeError, match="No API key"):
        AnthropicLLM(api_key="", audit=AuditLog(tmp_path / "z.jsonl")).complete("s", "u")


# ---- shadow-model privacy test ------------------------------------------------------
from synthlayer.engine import make_synthesizer  # noqa: E402
from synthlayer.shadow import shadow_test  # noqa: E402


class _Memoriser:
    def fit(self, df, profile):
        self.df = df.reset_index(drop=True)
        return self

    def sample(self, n=None, seed=None, known=None):
        r = np.random.default_rng(1)
        return self.df.iloc[r.integers(0, len(self.df), n or len(self.df))].reset_index(drop=True)


class _PartialCopier:
    def __init__(self, frac=0.10):
        self.g, self.frac = make_synthesizer("copula", None), frac

    def fit(self, df, profile):
        self.df = df.reset_index(drop=True)
        self.g.fit(df, profile)
        return self

    def sample(self, n=None, seed=None, known=None):
        n = n or len(self.df)
        s, k = self.g.sample(n), int(self.frac * n)
        return pd.concat([self.df.sample(k, random_state=2), s.iloc[k:]], ignore_index=True)


@pytest.fixture(scope="module")
def shadow_data():
    d = make_loans(3000)
    prof = profile_dataframe(d)
    return d, prof, [c for c, i in prof.items() if i.kind in ("numeric", "datetime", "categorical")]


def test_shadow_test_flags_full_memorisation(shadow_data):
    d, prof, cols = shadow_data
    assert shadow_test(d, prof, _Memoriser, cols, n_shadow=10)["status"] == "strong leakage"


def test_shadow_test_flags_partial_copying(shadow_data):
    d, prof, cols = shadow_data
    r = shadow_test(d, prof, _PartialCopier, cols, n_shadow=12)
    assert r["status"] in ("moderate leakage", "strong leakage") and r["p_mean"] < 0.01


def test_shadow_test_clean_generator_is_at_most_a_small_effect(shadow_data):
    d, prof, cols = shadow_data
    r = shadow_test(d, prof, lambda: make_synthesizer("copula", None), cols, n_shadow=12)
    assert r["status"] in ("none detected", "small effect") and r["mean_effect"] < 0.4


def test_purpose_changes_the_privacy_weight():
    assert PrivacyLayer(make_loans(400), backend="copula", purpose="ai").privacy_weight < \
        PrivacyLayer(make_loans(400), backend="copula", purpose="share").privacy_weight
    with pytest.raises(ValueError):
        PrivacyLayer(make_loans(400), backend="copula", purpose="nonsense")


def test_conditional_sampling_keeps_known_columns_and_follows_them():
    d = make_loans(5000)
    cols = ["region", "employment_status", "annual_income", "credit_score"]
    g = make_synthesizer("tree", None).fit(d[cols], profile_dataframe(d[cols]))
    known = pd.DataFrame({"region": ["London"] * 1500 + ["Wales"] * 1500, "employment_status": ["employed"] * 3000})
    s = g.sample(known=known)
    assert (s["region"].to_numpy() == known["region"].to_numpy()).all()
    real = d[d.employment_status == "employed"].groupby("region")["annual_income"].mean()
    got = s.groupby("region")["annual_income"].mean()
    for r in ("London", "Wales"):
        assert abs(got[r] - real[r]) / real[r] < 0.12


# ---- linked tables ---------------------------------------------------------------------
from synthlayer.demo import make_retail_multi  # noqa: E402
from synthlayer.multitable import Link, MultiTableLayer, detect_links, parse_link  # noqa: E402


@pytest.fixture(scope="module")
def multi():
    t = make_retail_multi(1200)
    return t, MultiTableLayer(t)


def test_links_are_detected_and_parsed():
    t = make_retail_multi(300)
    got = {str(l) for l in detect_links(t)}
    assert got == {"orders.customer_id -> customers.customer_id", "order_items.order_id -> orders.order_id"}
    assert parse_link("orders.customer_id = customers.customer_id") == Link("orders", "customer_id", "customers", "customer_id")


def test_linked_tables_have_valid_keys_and_no_real_values(multi):
    t, m = multi
    s = m.synthetic
    assert s["customers"].customer_id.is_unique and s["orders"].order_id.is_unique
    assert s["orders"].customer_id.isin(s["customers"].customer_id).all()
    assert s["order_items"].order_id.isin(s["orders"].order_id).all()
    for tab, col in (("customers", "customer_name"), ("customers", "email"), ("customers", "customer_id"), ("orders", "order_id")):
        assert not set(s[tab][col].astype(str)) & set(t[tab][col].astype(str))
    assert list(s["orders"].columns) == list(t["orders"].columns) and "__n_orders" not in s["customers"].columns


def test_parent_attributes_shape_their_children(multi):
    t, m = multi

    def stats(T):
        seg = T["customers"].set_index("customer_id").segment
        per = T["orders"].groupby("customer_id").size().reindex(T["customers"].customer_id).fillna(0)
        n = per.groupby(T["customers"].segment.to_numpy()).mean()
        amt = T["orders"].assign(seg=T["orders"].customer_id.map(seg)).groupby("seg").amount.mean()
        ch = T["order_items"].merge(T["orders"][["order_id", "channel"]], on="order_id").groupby("channel").size() / \
            T["orders"].groupby("channel").size()
        return n, amt, ch

    (rn, ra, rc), (sn, sa, sc) = stats(t), stats(m.synthetic)
    assert ((rn - sn).abs() / rn).max() < 0.15      # orders per customer, by segment
    assert ((ra - sa).abs() / ra).max() < 0.12      # average order amount, by segment
    assert ((rc - sc).abs() / rc).max() < 0.15      # items per order, by channel


def test_linked_tables_fidelity(multi):
    _, m = multi
    f = m.fidelity()
    assert f["holdout"] and f["overall"] >= 80
    assert all(v["auc"] < 0.70 for v in f["tables"].values())
    assert all(v["orphans"] == 0 for v in f["links"].values())
    assert "linked tables" in m.report()


def test_ask_across_linked_tables(multi):
    t, m = multi
    sql = ("SELECT c.segment, AVG(o.amount) AS avg_amount FROM orders o JOIN customers c "
           "ON o.customer_id = c.customer_id GROUP BY c.segment ORDER BY c.segment")
    r = m.ask("average order amount by customer segment?", CallableLLM(lambda s, u: f"```sql\n{sql}\n```"))
    exp = t["orders"].merge(t["customers"][["customer_id", "segment"]], on="customer_id").groupby("segment").amount.mean()
    assert np.allclose(r.real.set_index("segment")["avg_amount"].sort_index(), exp.sort_index())
    assert r.comparison["comparable"] and r.comparison["verdict"] in ("close", "moderate")
    with pytest.raises(AskError):
        m.ask("x", CallableLLM(lambda s, u: "SELECT * FROM secrets"), max_repairs=1)
    with pytest.raises(AskError):
        m.preview(f"what did {t['customers'].customer_name[0]} buy?")


def test_linked_table_validation_errors():
    t = make_retail_multi(200)
    with pytest.raises(ValueError, match="more than one parent"):
        MultiTableLayer(t, ["orders.customer_id -> customers.customer_id", "orders.order_id -> order_items.order_id"] +
                        ["orders.customer_id -> customers.customer_id"])
    with pytest.raises(ValueError, match="no column"):
        MultiTableLayer(t, ["orders.nope -> customers.customer_id"])
    with pytest.raises(ValueError, match="unique"):
        MultiTableLayer(t, ["customers.region -> orders.channel"])
    broken = dict(t)
    broken["orders"] = pd.concat([t["orders"], t["orders"].head(5).assign(customer_id="C99999")], ignore_index=True)
    m = MultiTableLayer(broken)
    assert any("no matching parent" in n for n in m.notes) and len(m.real["orders"]) == len(t["orders"])


def test_small_root_table_uses_the_copula_and_stays_consistent():
    m = MultiTableLayer(make_retail_multi(300))
    s = m.synthetic
    assert s["orders"].customer_id.isin(s["customers"].customer_id).all()


# ---- readiness check, numeric-text cleaning, the app launcher ---------------------------
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

from synthlayer.check import check_table, render_check  # noqa: E402
from synthlayer.profile import clean_numeric_text  # noqa: E402


def _messy(n=400):
    r = np.random.default_rng(0)
    return pd.DataFrame({
        "price": [f"£{v:,.2f}" for v in r.lognormal(6, 1, n)], "discount": [f"{v}%" for v in r.integers(0, 40, n)],
        "loss": [f"({v:,})" if v % 5 == 0 else f"{v:,}" for v in r.integers(100, 90000, n)],
        "postcode": [f"{v:05d}" for v in r.integers(0, 99999, n)], "const": 1, "region": r.choice(["N", "S"], n),
        "sparse": [None] * 300 + [1.0] * 100})


def test_numbers_written_as_text_are_converted_but_codes_are_not():
    d, notes = clean_numeric_text(_messy())
    assert d["price"].dtype == float and d["discount"].between(0, 40).all() and len(notes) == 3
    assert (d["loss"] < 0).any()                                   # accounting negatives "(1,200)"
    assert d["postcode"].dtype != float                             # plain digit strings stay as codes
    layer = PrivacyLayer(_messy(), backend="copula")
    assert layer.profile["price"].kind == "numeric" and layer.prep_notes and "Data preparation" in layer.report()


def test_check_explains_problems_in_plain_english():
    res = check_table(_messy(), "messy")
    text = render_check(res)
    assert res["verdict"] == "usable, with notes" and "postcode" in res["identifiers"]
    assert "single value" in text and "75% empty" in text and "converted to numbers" in text
    assert check_table(make_loans(3000))["verdict"] == "ready"
    assert check_table(make_loans(50))["verdict"] == "not ready"
    assert check_table(pd.DataFrame({"email": [f"a{i}@x.com" for i in range(300)]}))["problems"]


def test_app_server_starts_healthy_and_listens_on_this_computer_only():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "synthlayer.cli", "ui", "--no-browser", "--port", str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        ok = False
        for _ in range(240):  # up to 2 minutes: a cold, busy machine can be slow to start
            try:
                ok = urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1).read() == b"ok"
                break
            except Exception:
                time.sleep(0.5)
        assert ok, "app did not become healthy"
        import os
        if os.path.exists("/proc/net/tcp"):  # Linux: read the listening socket's bind address directly
            listening = []
            for f in ("/proc/net/tcp", "/proc/net/tcp6"):
                if os.path.exists(f):
                    for line in open(f).read().splitlines()[1:]:
                        cols = line.split()
                        addr, prt = cols[1].rsplit(":", 1)
                        if cols[3] == "0A" and int(prt, 16) == port:
                            listening.append(addr)
            assert listening and all(a in ("0100007F", "00000000000000000000000001000000") for a in listening), listening
    finally:
        proc.terminate()
        proc.wait(timeout=15)


from synthlayer.kpi import parse_kpi_file, render_kpis, run_kpis  # noqa: E402


def test_kpi_file_parsing_names_and_splits_queries():
    q = parse_kpi_file("-- name: Rows\nSELECT COUNT(*) FROM data;\n\n-- name: By region\nSELECT region, COUNT(*) FROM data GROUP BY region;\nSELECT 1 FROM data")
    assert [n for n, _ in q] == ["Rows", "By region", "Query 3"] and q[0][1].startswith("SELECT COUNT")


def test_kpi_check_compares_real_and_synthetic_and_reports_errors(pl):
    text = ("-- name: Default rate by region\nSELECT region, AVG(defaulted) AS r FROM data GROUP BY region ORDER BY region;\n"
            "-- name: Total loans\nSELECT SUM(loan_amount) AS total FROM data;\n-- name: Bad\nSELECT * FROM somewhere_else;\n"
            "-- name: Unsafe\nDROP TABLE data")
    rows = run_kpis(pl.real, pl.synthetic, ("data",), parse_kpi_file(text))
    by = {r["name"]: r for r in rows}
    assert by["Total loans"]["verdict"] == "close" and by["Default rate by region"]["verdict"] in ("close", "moderate")
    assert by["Bad"]["verdict"] == "error" and by["Unsafe"]["verdict"] == "error"
    out = render_kpis(rows)
    assert "queries match within 10%" in out and "could not be compared" in out


def test_launcher_script_is_runnable():
    import os
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "SynthLayer.command"
    assert p.exists() and os.access(p, os.X_OK)
    assert subprocess.run(["bash", "-n", str(p)]).returncode == 0
    text = p.read_text()
    assert "pip install" in text and "synthlayer\" ui" in text and "python3.10" in text


# ---- v2 upgrades: Gemini connector, smart column ordering, BI dashboard + Excel/HTML ----
from synthlayer.dashboard import add_local_narrative, build_dashboard, export_excel, export_html  # noqa: E402
from synthlayer.llm import GeminiLLM  # noqa: E402


def test_gemini_connector_and_audit(df, pl, tmp_path):
    class _GemFake(http.server.BaseHTTPRequestHandler):
        seen = []
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            _GemFake.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            out = {"candidates": [{"content": {"parts": [{"text": "```sql\nSELECT COUNT(*) AS n FROM data\n```"}]}}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())
    srv = http.server.HTTPServer(("127.0.0.1", 0), _GemFake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = GeminiLLM(api_key="gem-secret", model="gemini-helium", audit=AuditLog(tmp_path / "g.jsonl"),
                        base_url=f"http://127.0.0.1:{srv.server_port}")
        r = pl.ask("how many rows?", llm, glossary="active = defaulted == 0")
        assert int(r.real["n"][0]) == len(df)
        path, headers, body = _GemFake.seen[0]
        assert ":generateContent" in path and headers["x-goog-api-key"] == "gem-secret"
        assert "CREATE TABLE data" in body["contents"][0]["parts"][0]["text"]
        assert "active = defaulted == 0" in body["contents"][0]["parts"][0]["text"]
        assert "gem-secret" not in (tmp_path / "g.jsonl").read_text()
    finally:
        srv.shutdown()


def test_dashboard_blueprint_hydration_and_exports(df, pl):
    spec = {
        "title": "Loan Book Overview",
        "subtitle": "Executive summary",
        "kpis": [{"label": "Total Loans", "sql": "SELECT SUM(loan_amount) AS value FROM data", "format": "currency"}],
        "charts": [{"title": "Default Rate by Region", "type": "bar",
                    "sql": "SELECT region, AVG(defaulted) AS rate FROM data GROUP BY region ORDER BY region",
                    "x": "region", "y": "rate", "note": "Regional risk"}],
    }
    llm = CallableLLM(lambda s, u: f"```json\n{json.dumps(spec)}\n```")
    dash = build_dashboard("overview", llm, pl.schema, pl.real, pl.synthetic, ("data",), pl.leak_check)
    assert abs(float(dash.kpis[0]["value"]) - float(df["loan_amount"].sum())) < 1e-3
    assert len(dash.charts) == 1 and len(dash.charts[0]["real"]) == df["region"].nunique()
    add_local_narrative(dash, CallableLLM(lambda s, u: "- Bullet 1\n- Bullet 2"))
    assert "Bullet 1" in dash.narrative
    xlsx = export_excel(dash)
    assert xlsx[:2] == b"PK" and len(xlsx) > 1000
    doc = export_html(dash)
    assert "Loan Book Overview" in doc and "Bullet 1" in doc


def test_gemini_full_synthetic_csv_attachment_and_code_execution(df, pl, tmp_path):
    class _GemAttFake(http.server.BaseHTTPRequestHandler):
        seen = []
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            _GemAttFake.seen.append(body)
            spec = {
                "title": "Full Exploration",
                "subtitle": "From full synthetic CSV",
                "insights": ["London has higher average income."],
                "kpis": [{"label": "Total Loans", "sql": "SELECT SUM(loan_amount) AS value FROM data", "format": "currency"}],
                "charts": [{"title": "By Region", "type": "bar",
                            "sql": "SELECT region, AVG(defaulted) AS rate FROM data GROUP BY region ORDER BY region",
                            "x": "region", "y": "rate", "note": "Regional risk"}],
            }
            out = {"candidates": [{"content": {"parts": [{"text": f"```json\n{json.dumps(spec)}\n```"}]}}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())
    srv = http.server.HTTPServer(("127.0.0.1", 0), _GemAttFake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = GeminiLLM(api_key="gem-k", model="gemini-helium", audit=AuditLog(tmp_path / "ga.jsonl"),
                        base_url=f"http://127.0.0.1:{srv.server_port}")
        dash = build_dashboard("explore all", llm, pl.schema, pl.real, pl.synthetic, ("data",), pl.leak_check,
                               send_full_synthetic=True, code_execution=True)
        assert dash.sent_full_synthetic and "London has higher average income." in dash.insights
        req_body = _GemAttFake.seen[0]
        assert req_body["tools"] == [{"codeExecution": {}}]
        parts = req_body["contents"][0]["parts"]
        assert parts[0]["inlineData"]["mimeType"] == "text/csv" and len(parts[0]["inlineData"]["data"]) > 1000
        audit_entry = json.loads((tmp_path / "ga.jsonl").read_text().splitlines()[0])
        assert audit_entry["attachments"][0]["filename"] == "synthetic_data.csv"
    finally:
        srv.shutdown()


# ---- v4 security & validation fixes (from Claude audit) ----
def test_excel_formula_injection_is_neutralized():
    import io
    from openpyxl import load_workbook
    from synthlayer.dashboard import DashboardResult, export_excel

    evil_df = pd.DataFrame({"region": ["=HYPERLINK(\"http://evil\",\"click\")", "+1+1", "London"], "rate": [0.1, 0.2, 0.3]})
    dash = DashboardResult(
        title="=1+1",
        subtitle="@SUM(A1:A2)",
        insights=["-cmd|' /C calc'!A0"],
        kpis=[{"label": "=2+2", "value": 100.0, "format": "number", "sql": "SELECT 1", "comparison": {"verdict": "close"}}],
        charts=[{"title": "Chart", "type": "bar", "x": "region", "y": "rate", "note": "", "sql": "SELECT 1",
                 "real": evil_df, "synthetic": evil_df, "comparison": {"verdict": "close"}}],
    )
    wb = load_workbook(io.BytesIO(export_excel(dash)))
    assert wb["Dashboard"]["A1"].value == "'=1+1"
    assert wb["Dashboard"]["A2"].value == "'@SUM(A1:A2)"
    assert wb["Dashboard"]["A4"].value == "'=2+2"
    assert wb["Data_1"]["A2"].value.startswith("'=HYPERLINK")
    assert wb["Data_1"]["A3"].value == "'+1+1"
    assert wb["Data_1"]["A4"].value == "London"


def test_remote_ollama_blocked_for_local_narrative():
    from synthlayer.dashboard import DashboardResult, add_local_narrative
    dash = DashboardResult(title="T", subtitle="S")
    with pytest.raises(AskError, match="not local"):
        add_local_narrative(dash, OllamaLLM("qwen", url="http://203.0.113.9:11434"))


def test_dashboard_rejects_too_many_widgets_and_non_numeric_kpi(df, pl):
    bad_spec = {
        "title": "Bad", "subtitle": "",
        "kpis": [{"label": "Text KPI", "sql": "SELECT region FROM data GROUP BY region", "format": "number"}],
        "charts": [],
    }
    with pytest.raises(AskError, match="must return exactly 1 row"):
        build_dashboard("x", CallableLLM(lambda s, u: json.dumps(bad_spec)), pl.schema, pl.real, pl.synthetic, ("data",), pl.leak_check, max_repairs=0)

    huge_spec = {
        "title": "Huge", "subtitle": "",
        "kpis": [{"label": f"K{i}", "sql": "SELECT 1 AS v FROM data LIMIT 1", "format": "number"} for i in range(10)],
        "charts": [],
    }
    with pytest.raises(AskError, match="Too many KPIs"):
        build_dashboard("x", CallableLLM(lambda s, u: json.dumps(huge_spec)), pl.schema, pl.real, pl.synthetic, ("data",), pl.leak_check, max_repairs=0)


# ---- v5 multi-turn Chat with Fake Data ----
def test_chat_turn_multi_turn_and_local_sql(df, pl, tmp_path):
    from synthlayer.chat import chat_turn, run_chat_sql_local

    seen = []
    def fake_llm(sys_msg, transcript, attachments=None, code_execution=False):
        seen.append((transcript, attachments))
        return "London has higher average income.\n```sql\nSELECT region, AVG(income) AS avg_inc FROM data GROUP BY region\n```"

    llm = CallableLLM(fake_llm, audit=AuditLog(tmp_path / "chat.jsonl"))
    t1 = chat_turn([], "Explore the data", llm, pl.schema, pl.synthetic, ("data",), pl.leak_check, send_full_synthetic=True)
    assert len(t1.sql_queries) == 1
    assert seen[0][1][0][0] == "synthetic_data.csv"

    history = [{"role": "user", "content": "Explore the data"}, {"role": "assistant", "content": t1.reply}]
    t2 = chat_turn(history, "Now break down by region", llm, pl.schema, pl.synthetic, ("data",), pl.leak_check, send_full_synthetic=True)
    assert "Explore the data" in seen[1][0] and "Now break down by region" in seen[1][0]

    local_out = run_chat_sql_local(pl.real, pl.synthetic, t1.sql_queries[0], ("data",))
    assert not local_out["real"].empty and "verdict" in local_out["comparison"]

    # Leak check must block real names in chat messages
    real_name = str(df["full_name"].iloc[0])
    with pytest.raises(AskError):
        chat_turn(history, f"Check {real_name}", llm, pl.schema, pl.synthetic, ("data",), pl.leak_check)
