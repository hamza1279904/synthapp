"""Multi-turn exploratory chat on synthetic data.
The AI only ever sees the synthetic dataset (schema + 5 rows OR full synthetic CSV).
Any DuckDB SQL block the AI writes can be executed locally on the real data with one click,
without ever sending real rows back to the AI."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .dashboard import _synthetic_attachments
from .engine import compare_results
from .sqlguard import SQLRejected, run_sql, validate_sql

CHAT_SYSTEM = (
    "You are an interactive data analyst helping the user explore a SYNTHETIC (fake) copy of their dataset. "
    "Answer their questions, spot patterns, suggest follow-up angles, and play with the synthetic data freely. "
    "Whenever a finding or calculation should be verified on the user's real data locally, include a read-only "
    "DuckDB SELECT query inside a ```sql fenced block using ONLY the listed tables and columns. "
    "Never ask the user to paste real personal data. Keep answers clear and concise."
)

_SQL_BLOCK_RE = re.compile(r"```sql\s*(.*?)\s*```", re.S | re.I)


@dataclass
class ChatTurnResult:
    reply: str
    sql_queries: list[str] = field(default_factory=list)
    rejected_sql: list[str] = field(default_factory=list)


def preview_chat_context(
    schema: str,
    synthetic,
    leak_check,
    glossary: str = "",
    send_full_synthetic: bool = False,
    max_synthetic_rows: int | None = None,
) -> tuple[str, str, list[tuple[str, str, bytes]] | None]:
    """Build and leak-check the system prompt, context prefix, and optional synthetic CSV attachments."""
    extra = f"\nBusiness rules / definitions:\n{glossary.strip()}\n" if glossary and glossary.strip() else ""
    attachments = None
    mode_note = ""
    if send_full_synthetic:
        attachments = _synthetic_attachments(synthetic, max_rows=max_synthetic_rows)
        for _, _, b in attachments:
            leak_check(b.decode("utf-8", errors="replace"))
        file_list = ", ".join(fn for fn, _, _ in attachments)
        mode_note = f"\nAttached full synthetic CSV file(s): {file_list}.\n"
    context = f"{schema}{extra}{mode_note}"
    leak_check(CHAT_SYSTEM, context)
    return CHAT_SYSTEM, context, attachments


def extract_valid_sql(text: str, allowed_tables: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Extract ```sql blocks and validate each against sqlguard."""
    valid, rejected = [], []
    for raw in _SQL_BLOCK_RE.findall(text):
        try:
            valid.append(validate_sql(raw, allowed_tables=allowed_tables))
        except SQLRejected as e:
            rejected.append(f"{e}: {raw.strip()[:120]}")
    return valid, rejected


def chat_turn(
    history: list[dict[str, str]],
    user_message: str,
    llm,
    schema: str,
    synthetic,
    allowed: tuple[str, ...],
    leak_check,
    glossary: str = "",
    send_full_synthetic: bool = False,
    code_execution: bool = False,
    max_synthetic_rows: int | None = None,
) -> ChatTurnResult:
    """Send a multi-turn chat message using only synthetic data, leak-checking every outbound turn."""
    leak_check(user_message)
    system, context, attachments = preview_chat_context(
        schema, synthetic, leak_check,
        glossary=glossary, send_full_synthetic=send_full_synthetic, max_synthetic_rows=max_synthetic_rows,
    )
    api_messages: list[dict[str, str]] = []
    prior = [{"role": m["role"], "content": m["content"]} for m in history if m.get("role") in ("user", "assistant")]
    all_turns = prior + [{"role": "user", "content": user_message}]
    for idx, m in enumerate(all_turns):
        content = f"{context}\nUser message: {m['content']}" if idx == 0 else m["content"]
        api_messages.append({"role": m["role"], "content": content})

    reply = llm.chat(system, api_messages, attachments=attachments, code_execution=code_execution)
    valid_sql, rejected_sql = extract_valid_sql(reply, allowed)
    return ChatTurnResult(reply=reply, sql_queries=valid_sql, rejected_sql=rejected_sql)


def run_chat_sql_local(real, synthetic, sql: str, allowed: tuple[str, ...]) -> dict:
    """Run a validated SQL query locally on real and synthetic data (never sent back to the AI)."""
    safe = validate_sql(sql, allowed_tables=allowed)
    r_df = run_sql(real, safe)
    s_df = run_sql(synthetic, safe)
    return {"sql": safe, "real": r_df, "synthetic": s_df, "comparison": compare_results(r_df, s_df)}
