"""LLM connectors. Every outbound request is written to a local audit log first."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("SYNTHLAYER_AUDIT", Path.home() / ".synthlayer" / "audit.jsonl"))

    def record(self, provider: str, model: str, system: str, user: str,
               attachments: list[tuple[str, str, bytes]] | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        att_meta = [
            dict(filename=fn, mime=mime, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            for fn, mime, data in (attachments or [])
        ]
        entry = dict(
            ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
            provider=provider,
            model=model,
            sha256=hashlib.sha256((system + user).encode()).hexdigest(),
            system=system,
            user=user,
            attachments=att_meta,
        )
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass


def _post(url: str, headers: dict, body: dict, timeout: int = 180, who: str = "AI service", bypass_proxy: bool = False) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if bypass_proxy else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # never include request headers: they hold the API key
        raise RuntimeError(f"{who} returned HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach {who} at {url}: {e.reason}") from None


def _inline_csv_fallback(user: str, attachments: list[tuple[str, str, bytes]] | None, max_chars: int = 120_000) -> str:
    """Append synthetic CSV attachments into text prompt for providers without binary inlineData."""
    if not attachments:
        return user
    blocks = [user]
    for fn, _, data in attachments:
        text = data.decode("utf-8", errors="replace")
        if len(text) > max_chars:
            lines = text[:max_chars].splitlines()[:-1]
            text = "\n".join(lines) + f"\n... (truncated to {len(lines)} rows for prompt limit)"
        blocks.append(f"\n--- Full synthetic dataset file: {fn} ---\n{text}")
    return "\n".join(blocks)


class GeminiLLM:
    """Google Gemini API connector (default cloud provider).
    Supports attaching full synthetic CSV files via inlineData and optional Gemini Code Execution."""
    provider = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None, audit: AuditLog | None = None,
                 base_url: str = "https://generativelanguage.googleapis.com"):
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")).strip()
        self.model = model or os.getenv("SYNTHLAYER_MODEL", "gemini-helium")
        self.audit = audit or AuditLog()

    def _upload_file(self, filename: str, mime: str, data: bytes) -> str:
        """Upload synthetic CSV > 15 MB via Gemini Files API and return fileUri."""
        req = urllib.request.Request(
            f"{self.base_url}/upload/v1beta/files",
            data=data,
            headers={
                "x-goog-api-key": self.api_key,
                "X-Goog-Upload-Protocol": "raw",
                "X-Goog-Upload-Header-Content-Type": mime,
                "Content-Type": mime,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
                return out["file"]["uri"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Gemini File Upload returned HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None

    def complete(self, system: str, user: str,
                 attachments: list[tuple[str, str, bytes]] | None = None,
                 code_execution: bool = False) -> str:
        if not self.api_key:
            raise RuntimeError("No API key: set GEMINI_API_KEY or enter it in the app.")
        self.audit.record(self.provider, self.model, system, user, attachments=attachments)
        parts: list[dict] = []
        for fn, mime, data in (attachments or []):
            if len(data) <= 15 * 1024 * 1024:
                parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}})
            else:
                uri = self._upload_file(fn, mime, data)
                parts.append({"fileData": {"mimeType": mime, "fileUri": uri}})
        parts.append({"text": user})
        body: dict = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"maxOutputTokens": 8192},
        }
        if code_execution:
            body["tools"] = [{"codeExecution": {}}]
        out = _post(
            f"{self.base_url}/v1beta/models/{self.model}:generateContent",
            {"x-goog-api-key": self.api_key, "content-type": "application/json"},
            body,
            timeout=240,
            who="Gemini API",
        )
        cands = out.get("candidates") or []
        if not cands:
            raise RuntimeError("Gemini returned no candidates (possibly blocked by safety filter).")
        cand = cands[0]
        if cand.get("finishReason") == "MAX_TOKENS":
            raise RuntimeError("Gemini response was truncated (MAX_TOKENS). Try asking for a simpler query or fewer charts.")
        reply_parts = cand.get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in reply_parts if "text" in p)

    def chat(self, system: str, messages: list[dict[str, str]],
             attachments: list[tuple[str, str, bytes]] | None = None,
             code_execution: bool = False) -> str:
        if not self.api_key:
            raise RuntimeError("No API key: set GEMINI_API_KEY or enter it in the app.")
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        self.audit.record(self.provider, self.model, system, transcript, attachments=attachments)
        contents = []
        for idx, m in enumerate(messages):
            role = "model" if m["role"] == "assistant" else "user"
            parts: list[dict] = []
            if idx == 0 and role == "user" and attachments:
                for fn, mime, data in attachments:
                    if len(data) <= 15 * 1024 * 1024:
                        parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}})
                    else:
                        uri = self._upload_file(fn, mime, data)
                        parts.append({"fileData": {"mimeType": mime, "fileUri": uri}})
            parts.append({"text": m["content"]})
            contents.append({"role": role, "parts": parts})
        body: dict = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": {"maxOutputTokens": 8192},
        }
        if code_execution:
            body["tools"] = [{"codeExecution": {}}]
        out = _post(
            f"{self.base_url}/v1beta/models/{self.model}:generateContent",
            {"x-goog-api-key": self.api_key, "content-type": "application/json"},
            body,
            timeout=240,
            who="Gemini API",
        )
        cands = out.get("candidates") or []
        if not cands:
            raise RuntimeError("Gemini returned no candidates (possibly blocked by safety filter).")
        cand = cands[0]
        if cand.get("finishReason") == "MAX_TOKENS":
            raise RuntimeError("Gemini response was truncated (MAX_TOKENS). Try asking a simpler question.")
        reply_parts = cand.get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in reply_parts if "text" in p)


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None, audit: AuditLog | None = None,
                 base_url: str = "https://api.anthropic.com"):
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or os.getenv("ANTHROPIC_API_KEY", "")).strip()
        self.model = model or os.getenv("SYNTHLAYER_MODEL", "claude-sonnet-5-5")
        self.audit = audit or AuditLog()

    def complete(self, system: str, user: str,
                 attachments: list[tuple[str, str, bytes]] | None = None,
                 code_execution: bool = False) -> str:
        if not self.api_key:
            raise RuntimeError("No API key: set ANTHROPIC_API_KEY or enter it in the app.")
        self.audit.record(self.provider, self.model, system, user, attachments=attachments)
        full_user = _inline_csv_fallback(user, attachments)
        out = _post(f"{self.base_url}/v1/messages",
                    {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                    {"model": self.model, "max_tokens": 2500, "system": system,
                     "messages": [{"role": "user", "content": full_user}]}, who="Anthropic API")
        if out.get("stop_reason") == "max_tokens":
            raise RuntimeError("Anthropic response was truncated (max_tokens). Try a simpler request.")
        return "".join(b.get("text", "") for b in out.get("content", []))

    def chat(self, system: str, messages: list[dict[str, str]],
             attachments: list[tuple[str, str, bytes]] | None = None,
             code_execution: bool = False) -> str:
        if not self.api_key:
            raise RuntimeError("No API key: set ANTHROPIC_API_KEY or enter it in the app.")
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        self.audit.record(self.provider, self.model, system, transcript, attachments=attachments)
        api_msgs = []
        for idx, m in enumerate(messages):
            content = _inline_csv_fallback(m["content"], attachments) if (idx == 0 and m["role"] == "user" and attachments) else m["content"]
            api_msgs.append({"role": m["role"], "content": content})
        out = _post(
            f"{self.base_url}/v1/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {"model": self.model, "max_tokens": 4096, "system": system, "messages": api_msgs},
            who="Anthropic API",
        )
        if out.get("stop_reason") == "max_tokens":
            raise RuntimeError("Anthropic response was truncated (max_tokens). Try a simpler request.")
        return "".join(b.get("text", "") for b in out.get("content", []))


class OllamaLLM:
    """Fully local model: nothing leaves the machine."""
    provider = "ollama"

    def __init__(self, model: str = "qwen2.5-coder:7b", url: str = "http://localhost:11434", audit: AuditLog | None = None):
        self.model, self.url, self.audit = model, url.rstrip("/"), audit or AuditLog()

    def complete(self, system: str, user: str,
                 attachments: list[tuple[str, str, bytes]] | None = None,
                 code_execution: bool = False) -> str:
        self.audit.record(self.provider, self.model, system, user, attachments=attachments)
        full_user = _inline_csv_fallback(user, attachments, max_chars=40_000)
        out = _post(f"{self.url}/api/chat", {"content-type": "application/json"},
                    {"model": self.model, "stream": False,
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": full_user}]},
                    timeout=600, who="Ollama")
        return out["message"]["content"]

    def chat(self, system: str, messages: list[dict[str, str]],
             attachments: list[tuple[str, str, bytes]] | None = None,
             code_execution: bool = False) -> str:
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        self.audit.record(self.provider, self.model, system, transcript, attachments=attachments)
        api_msgs = [{"role": "system", "content": system}]
        for idx, m in enumerate(messages):
            content = _inline_csv_fallback(m["content"], attachments, max_chars=40_000) if (idx == 0 and m["role"] == "user" and attachments) else m["content"]
            api_msgs.append({"role": m["role"], "content": content})
        out = _post(
            f"{self.url}/api/chat",
            {"content-type": "application/json"},
            {"model": self.model, "stream": False, "messages": api_msgs},
            timeout=600,
            who="Ollama",
            bypass_proxy=True,
        )
        return out["message"]["content"]


class CallableLLM:
    """Wrap any function(system, user) -> str. Used for tests."""
    provider = "callable"

    def __init__(self, fn, audit: AuditLog | None = None):
        self.fn, self.audit, self.model = fn, audit, "callable"

    def complete(self, system: str, user: str,
                 attachments: list[tuple[str, str, bytes]] | None = None,
                 code_execution: bool = False) -> str:
        if self.audit:
            self.audit.record(self.provider, self.model, system, user, attachments=attachments)
        try:
            return self.fn(system, user, attachments=attachments, code_execution=code_execution)
        except TypeError:
            return self.fn(system, user)

    def chat(self, system: str, messages: list[dict[str, str]],
             attachments: list[tuple[str, str, bytes]] | None = None,
             code_execution: bool = False) -> str:
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        if self.audit:
            self.audit.record(self.provider, self.model, system, transcript, attachments=attachments)
        try:
            return self.fn(system, transcript, attachments=attachments, code_execution=code_execution)
        except TypeError:
            return self.fn(system, transcript)
