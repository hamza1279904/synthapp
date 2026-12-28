"""Column profiling: infer column kinds and flag identifiers / personal data."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import pandas as pd

PII_PATTERNS = {
    "email": re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$"),
    "phone": re.compile(r"^\+?\d[\d\s().-]{8,15}$"),
    "iban": re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$"),
    "ni_number": re.compile(r"^[A-Za-z]{2}\d{6}[A-Za-z]$"),
    "card_number": re.compile(r"^\d{13,19}$"),
}
NAME_HINTS = (
    "name", "email", "phone", "mobile", "address", "postcode", "zip", "iban",
    "sort_code", "account_no", "account_number", "ssn", "nino", "passport",
    "card_number", "ip_address", "client", "customer", "contact", "staff",
    "employee", "adviser", "advisor", "note", "comment", "memo", "patient",
    "medical", "health", "diagnosis",
)
EMBEDDED_PII = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+|\+?\d[\d\s().-]{8,15}|\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b|\b[A-Za-z]{2}\d{6}[A-Za-z]\b"
)
ID_NAME = re.compile(r"(^|_)id$|^id_|uuid|guid", re.I)


@dataclass
class ColumnInfo:
    name: str
    kind: str  # numeric | categorical | datetime | identifier | text
    dtype: str
    n_unique: int
    null_frac: float
    reason: str = ""


def is_text_dtype(s: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)


def _looks_datetime(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if is_text_dtype(s):
        sample = s.dropna().astype(str).head(200)
        if len(sample) == 0 or sample.str.contains(r"[-/:]").mean() < 0.9:
            return False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce", utc=True)
        return bool(parsed.notna().mean() >= 0.9)
    return False


def _pattern_hit(s: pd.Series) -> str | None:
    sample = s.dropna().astype(str).head(500)
    if len(sample) == 0:
        return None
    for label, pat in PII_PATTERNS.items():
        if sample.map(lambda v: bool(pat.match(v.strip()))).mean() >= 0.5:
            return label
    if sample.map(lambda v: bool(EMBEDDED_PII.search(v))).mean() >= 0.05:
        return "embedded_pii"
    return None


def profile_dataframe(df: pd.DataFrame) -> dict[str, ColumnInfo]:
    out: dict[str, ColumnInfo] = {}
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        nu = int(nn.nunique())
        ratio = nu / max(len(nn), 1)
        lname = str(c).lower()
        hint = any(h in lname for h in NAME_HINTS)
        kind, reason = "categorical", ""

        if _looks_datetime(s):
            if "birth" in lname or "dob" in lname:
                kind, reason = "identifier", "date of birth is a quasi-identifier"
            else:
                kind = "datetime"
        elif is_text_dtype(s):
            hit = _pattern_hit(s)
            avg_len = nn.astype(str).str.len().mean() if len(nn) else 0
            if hit:
                kind, reason = "identifier", f"values look like {hit}"
            elif hint:
                kind, reason = "identifier", "column name suggests personal or sensitive data"
            elif avg_len > 25 and ratio > 0.3:
                kind, reason = "text", "free text cannot be synthesised safely; dropped"
            elif ratio > 0.9 and nu > 50:
                kind, reason = "identifier", "unique per row"
            else:
                kind = "categorical"
        elif pd.api.types.is_bool_dtype(s):
            kind = "categorical"
        elif pd.api.types.is_numeric_dtype(s):
            is_int = bool((nn % 1 == 0).all()) if len(nn) else True
            if ID_NAME.search(lname) and ratio > 0.95:
                kind, reason = "identifier", "id-like column"
            elif hint and is_int and ratio > 0.5:
                kind, reason = "identifier", "column name suggests personal data"
            elif nu > 20 or not is_int:
                kind = "numeric"
            else:
                kind = "categorical"
        out[c] = ColumnInfo(str(c), kind, str(s.dtype), nu, float(s.isna().mean()), reason)
    return out


_NUMTEXT = re.compile(r"^\(?-?[£$€]?\s*-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?%?$|^\(?-?[£$€]?\s*-?\d+(?:\.\d+)?\)?%?$")


def _to_number(x):
    s = str(x).strip()
    if not _NUMTEXT.match(s):
        return float("nan")
    neg = s.startswith("(") and s.endswith(")") or "-" in s
    v = float(re.sub(r"[£$€,%()\s-]", "", s))
    return -v if neg else v


def clean_numeric_text(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Real exports often hold numbers as text ('£1,200.50', '12%', '(300)'). Left alone they would be mistaken for
    identifiers or categories. Convert a column only when almost every value is such a number AND many carry a
    currency sign, thousands comma, decimal point or percent sign (plain digit strings may be codes: left alone)."""
    out, notes = df.copy(), []
    for c in df.columns:
        s = df[c]
        if not is_text_dtype(s):
            continue
        v = s.dropna().astype(str).str.strip()
        if len(v) < 20 or v.map(lambda x: bool(_NUMTEXT.match(x))).mean() < 0.95:
            continue
        if v.map(lambda x: any(ch in x for ch in "£$€,%.()")).mean() < 0.2:
            continue
        out[c] = s.map(lambda x: _to_number(x) if pd.notna(x) else float("nan")).astype(float)
        notes.append(f"Column '{c}' held numbers written as text (for example '{v.iloc[0]}'); converted to numbers.")
    return out, notes
