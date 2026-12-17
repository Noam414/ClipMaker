"""Optional LLM re-ranking of candidate clips. Off by default.

Enabled only when CLIPMAKER_LLM_SCORING=1 and the chosen provider's key is set (see
NEEDS_HUMAN H-004). The top-K heuristic candidates go to the model in one
request; its 0..1 virality scores are blended with the heuristic score. Any
failure (network, bad JSON) leaves the heuristic scores unchanged.

Providers (D-055, the plan tiers' "Basic = low-cost API, Pro = Claude"), picked with
`CLIPMAKER_LLM_PROVIDER`: `anthropic` (default, `ANTHROPIC_API_KEY`), `google` (Gemini,
`GEMINI_API_KEY`) or `xai` (Grok, `XAI_API_KEY`). `CLIPMAKER_LLM_MODEL` overrides the
provider's default model. Plain HTTPS with the standard library; keys only from the
environment. Each excerpt is cut to `MAX_EXCERPT_CHARS`, so one video costs at most about
TOP_K * MAX_EXCERPT_CHARS / 4 input tokens; the tokens used are logged per request.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from typing import Callable, Protocol

from clipmaker.segment import Candidate

log = logging.getLogger(__name__)

API_URL = "https://api.anthropic.com/v1/messages"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
XAI_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_MODEL = "claude-haiku-4-5"
DEFAULT_MODELS = {"anthropic": DEFAULT_MODEL, "google": "gemini-2.5-flash", "xai": "grok-3-mini"}
KEY_ENV = {"anthropic": ("ANTHROPIC_API_KEY",), "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
           "xai": ("XAI_API_KEY",)}
MAX_EXCERPT_CHARS = 1500  # ~375 tokens; candidates are at most ~60 s of speech anyway
MAX_TOKENS = 256
TOP_K = 12
BLEND = 0.5  # weight of the LLM score in the final score

PROMPT = """You rate excerpts from a long video as standalone short-form clips (TikTok/Reels/Shorts).
For each numbered excerpt, give a score from 0 to 1 for how well it works on its own:
a strong opening hook in the first sentence, a complete thought, and a payoff.
Reply with only a JSON array of numbers, one per excerpt, in order.

{excerpts}"""


class Scorer(Protocol):
    def score(self, texts: list[str]) -> list[float]: ...


Transport = Callable[[str, dict, dict], dict]


def _http_post(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def _prompt(texts: list[str]) -> str:
    excerpts = "\n\n".join(f"[{i + 1}] {t[:MAX_EXCERPT_CHARS]}" for i, t in enumerate(texts))
    return PROMPT.format(excerpts=excerpts)


class _HttpScorer:
    """One request per video: build the provider's body, read its text and token usage."""
    provider = ""

    def __init__(self, api_key: str, model: str | None = None, transport: Transport = _http_post):
        self.api_key, self.transport = api_key, transport
        self.model = model or DEFAULT_MODELS[self.provider]
        self.last_usage: dict = {}

    def request(self, prompt: str) -> tuple[str, dict, dict]:
        raise NotImplementedError

    def reply(self, data: dict) -> tuple[str, dict]:
        raise NotImplementedError

    def score(self, texts: list[str]) -> list[float]:
        url, headers, body = self.request(_prompt(texts))
        text, usage = self.reply(self.transport(url, headers, body))
        self.last_usage = {"provider": self.provider, "model": self.model, **usage}
        log.info("LLM scoring: %s", self.last_usage)
        return parse_scores(text, len(texts))


class AnthropicScorer(_HttpScorer):
    provider = "anthropic"

    def request(self, prompt: str) -> tuple[str, dict, dict]:
        body = {"model": self.model, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": prompt}]}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        return API_URL, headers, body

    def reply(self, data: dict) -> tuple[str, dict]:
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        return text, {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens")}


class GeminiScorer(_HttpScorer):
    provider = "google"

    def request(self, prompt: str) -> tuple[str, dict, dict]:
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": MAX_TOKENS}}
        headers = {"x-goog-api-key": self.api_key, "content-type": "application/json"}
        return GEMINI_URL.format(model=self.model), headers, body

    def reply(self, data: dict) -> tuple[str, dict]:
        cands = data.get("candidates") or [{}]
        parts = (cands[0].get("content") or {}).get("parts") or []
        u = data.get("usageMetadata") or {}
        return ("".join(p.get("text", "") for p in parts),
                {"input_tokens": u.get("promptTokenCount"), "output_tokens": u.get("candidatesTokenCount")})


class XaiScorer(_HttpScorer):
    provider = "xai"

    def request(self, prompt: str) -> tuple[str, dict, dict]:
        body = {"model": self.model, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": prompt}]}
        headers = {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        return XAI_URL, headers, body

    def reply(self, data: dict) -> tuple[str, dict]:
        choices = data.get("choices") or [{}]
        u = data.get("usage") or {}
        return ((choices[0].get("message") or {}).get("content") or "",
                {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")})


SCORERS = {"anthropic": AnthropicScorer, "google": GeminiScorer, "xai": XaiScorer}


def parse_scores(text: str, n: int) -> list[float]:
    match = re.search(r"\[[^\[\]]*\]", text)
    if not match:
        raise ValueError("no JSON array in reply")
    values = json.loads(match.group(0))
    if len(values) != n:
        raise ValueError(f"expected {n} scores, got {len(values)}")
    return [min(max(float(v), 0.0), 1.0) for v in values]


def scorer_from_env() -> Scorer | None:
    if os.environ.get("CLIPMAKER_LLM_SCORING") != "1":
        return None
    provider = os.environ.get("CLIPMAKER_LLM_PROVIDER", "anthropic").strip().lower() or "anthropic"
    if provider not in SCORERS:
        log.warning("unknown CLIPMAKER_LLM_PROVIDER %r (use one of %s); using heuristics only",
                    provider, sorted(SCORERS))
        return None
    key = next((os.environ[k] for k in KEY_ENV[provider] if os.environ.get(k)), None)
    if not key:
        log.warning("CLIPMAKER_LLM_SCORING=1 but %s is not set; using heuristics only", KEY_ENV[provider][0])
        return None
    return SCORERS[provider](key, os.environ.get("CLIPMAKER_LLM_MODEL") or None)


def blend_scores(candidates: list[Candidate], scorer: Scorer | None, top_k: int = TOP_K) -> dict[int, float]:
    """Re-rank the top_k candidates in place. Returns id(candidate) -> llm score."""
    if scorer is None or not candidates:
        return {}
    top = sorted(candidates, key=lambda c: -c.score)[:top_k]
    try:
        llm = scorer.score([c.text for c in top])
    except Exception as exc:  # never fail the pipeline because of the optional scorer
        log.warning("LLM scoring failed, keeping heuristic scores: %s", exc)
        return {}
    out = {}
    for c, s in zip(top, llm):
        c.score = round((1 - BLEND) * c.score + BLEND * s, 4)
        out[id(c)] = s
    return out
