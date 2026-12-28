"""Fake loan-application data (with personal data columns) for trying the tool."""
from __future__ import annotations

import numpy as np
import pandas as pd

FIRST = ["Oliver", "Amelia", "Noah", "Isla", "Arthur", "Ava", "Leo", "Mia", "Muhammad", "Fatima",
         "Harry", "Grace", "Jack", "Ruby", "Freddie", "Ivy", "Hamza", "Aisha", "Theo", "Lily"]
LAST = ["Smith", "Jones", "Taylor", "Brown", "Williams", "Wilson", "Davies", "Evans", "Thomas",
        "Roberts", "Khan", "Ali", "Patel", "Walker", "Wright", "Green", "Hall", "Wood", "Clarke", "Hughes"]


def make_loans(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    region = rng.choice(["London", "South West", "North West", "Scotland", "Wales", "East Midlands"], n,
                        p=[.30, .18, .17, .12, .08, .15])
    emp = rng.choice(["employed", "self-employed", "retired", "unemployed"], n, p=[.62, .18, .14, .06])
    income = rng.lognormal(10.2, 0.45, n) * np.where(region == "London", 1.25, 1.0)
    income = income * np.where(emp == "unemployed", 0.4, 1.0) * (1 + (age - 40) / 200)
    credit = np.clip(rng.normal(640, 70, n) + (income / 1000 - 30) * 1.2 - (emp == "unemployed") * 60, 300, 850)
    amount = np.clip(income * rng.uniform(0.1, 0.9, n), 500, 80000)
    term = rng.choice([12, 24, 36, 48, 60], n, p=[.1, .25, .3, .2, .15])
    rate = np.clip(18 - (credit - 300) / 60 + rng.normal(0, .8, n) + term / 60, 2.5, 29.9)
    logit = -3.2 + (amount / income) * 2.0 - (credit - 640) / 120 + (emp == "unemployed") * 1.0
    defaulted = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    first, last = rng.choice(FIRST, n), rng.choice(LAST, n)
    df = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(1, n + 1)],
        "customer_name": [f"{a} {b}" for a, b in zip(first, last)],
        "email": [f"{a.lower()}.{b.lower()}{i}@mail.example" for i, (a, b) in enumerate(zip(first, last))],
        "phone": [f"07{rng.integers(100000000, 999999999)}" for _ in range(n)],
        "age": age,
        "region": region,
        "employment_status": emp,
        "annual_income": income.round(0),
        "credit_score": credit.round(0).astype(int),
        "loan_amount": amount.round(0),
        "term_months": term,
        "interest_rate": rate.round(2),
        "application_date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, n), unit="D"),
        "defaulted": defaulted,
    })
    df.loc[rng.random(n) < 0.02, "annual_income"] = np.nan
    return df


def make_retail_multi(n_customers: int = 1500, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Fake customers -> orders -> order_items with planted structure: premium customers order more and spend more,
    young customers use the app, web orders have more items, categories differ in price."""
    rng = np.random.default_rng(seed)
    seg = rng.choice(["basic", "plus", "premium"], n_customers, p=[.6, .3, .1])
    age = rng.integers(18, 75, n_customers)
    region = rng.choice(["London", "South West", "North West", "Scotland", "Wales"], n_customers, p=[.3, .2, .2, .2, .1])
    first, last = rng.choice(FIRST, n_customers), rng.choice(LAST, n_customers)
    cust = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n_customers + 1)],
        "customer_name": [f"{a} {b}" for a, b in zip(first, last)],
        "email": [f"{a.lower()}.{b.lower()}{i}@mail.example" for i, (a, b) in enumerate(zip(first, last))],
        "region": region, "segment": seg, "age": age,
        "income": (rng.lognormal(10.2, .4, n_customers) * np.where(seg == "premium", 1.8, 1.0)).round(0)})
    n_orders = rng.poisson(np.select([seg == "basic", seg == "plus"], [2, 5], 10))
    oc = np.repeat(np.arange(n_customers), n_orders)
    m = len(oc)
    app_p = np.clip(1.2 - age[oc] / 60, .05, .8)
    channel = np.where(rng.random(m) < app_p, "app", np.where(rng.random(m) < .6, "web", "store"))
    amount = rng.lognormal(3.4, .5, m) * np.select([seg[oc] == "basic", seg[oc] == "plus"], [1.0, 1.5], 2.2) * \
        np.where(channel == "store", 1.2, 1.0)
    orders = pd.DataFrame({
        "order_id": [f"O{i:06d}" for i in range(1, m + 1)], "customer_id": cust.customer_id.to_numpy()[oc],
        "order_date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, m), unit="D"),
        "channel": channel, "amount": amount.round(2)})
    k = 1 + rng.poisson(np.where(channel == "web", 1.4, 0.6))
    oi = np.repeat(np.arange(m), k)
    ch = channel[oi]
    probs = {"web": [.2, .4, .25, .15], "app": [.4, .1, .35, .15], "store": [.45, .1, .2, .25]}
    cat = np.array([rng.choice(["grocery", "electronics", "clothing", "home"], p=probs[c]) for c in ch])
    price = rng.lognormal(np.select([cat == "electronics", cat == "home"], [5.0, 3.8], 2.8), .4)
    items = pd.DataFrame({
        "item_id": np.arange(1, len(oi) + 1), "order_id": orders.order_id.to_numpy()[oi], "category": cat,
        "quantity": 1 + rng.poisson(np.where(cat == "grocery", 2.0, 0.3)), "unit_price": price.round(2)})
    return {"customers": cust, "orders": orders, "order_items": items}
