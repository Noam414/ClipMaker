import pytest

from clipmaker.llm_scoring import AnthropicScorer, blend_scores, parse_scores, scorer_from_env
from clipmaker.segment import Candidate


def _cands():
    return [Candidate(0, 20, 0, 1, "Here is the thing.", 0.8), Candidate(30, 50, 2, 3, "Welcome back.", 0.7)]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("CLIPMAKER_LLM_SCORING", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert scorer_from_env() is None


def test_needs_key(monkeypatch):
    monkeypatch.setenv("CLIPMAKER_LLM_SCORING", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert scorer_from_env() is None


def test_parse_scores():
    assert parse_scores("Sure: [0.9, 1.4, -1]", 3) == [0.9, 1.0, 0.0]
    with pytest.raises(ValueError):
        parse_scores("[0.5]", 2)


def test_anthropic_scorer_with_fake_transport():
    seen = {}

    def fake(url, headers, body):
        seen.update(url=url, headers=headers, body=body)
        return {"content": [{"type": "text", "text": "[0.2, 1.0]"}]}

    cands = _cands()
    llm = blend_scores(cands, AnthropicScorer("k", transport=fake))
    assert seen["headers"]["x-api-key"] == "k"
    assert "[1] Here is the thing." in seen["body"]["messages"][0]["content"]
    assert cands[0].score == pytest.approx(0.5) and cands[1].score == pytest.approx(0.85)
    assert len(llm) == 2


def test_failure_keeps_heuristic_scores():
    def broken(url, headers, body):
        raise OSError("network down")

    cands = _cands()
    assert blend_scores(cands, AnthropicScorer("k", transport=broken)) == {}
    assert [c.score for c in cands] == [0.8, 0.7]


# --- providers (D-055) ---------------------------------------------------------------

def _recorder(reply: dict):
    calls = []

    def transport(url, headers, body):
        calls.append((url, headers, body))
        return reply
    return transport, calls


def test_gemini_scorer_request_and_reply():
    from clipmaker.llm_scoring import GeminiScorer

    t, calls = _recorder({"candidates": [{"content": {"parts": [{"text": "[0.2, 0.9]"}]}}],
                          "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 8}})
    s = GeminiScorer("g-key", transport=t)
    assert s.score(["one", "two"]) == [0.2, 0.9]
    url, headers, body = calls[0]
    assert url.endswith("/models/gemini-2.5-flash:generateContent")
    assert headers["x-goog-api-key"] == "g-key" and "g-key" not in url  # key never in the URL (logs)
    assert "[2] two" in body["contents"][0]["parts"][0]["text"]
    assert s.last_usage == {"provider": "google", "model": "gemini-2.5-flash", "input_tokens": 120, "output_tokens": 8}


def test_xai_scorer_request_and_reply():
    from clipmaker.llm_scoring import XaiScorer

    t, calls = _recorder({"choices": [{"message": {"content": "Scores: [1, 0.5]"}}],
                          "usage": {"prompt_tokens": 90, "completion_tokens": 6}})
    s = XaiScorer("x-key", model="grok-custom", transport=t)
    assert s.score(["a", "b"]) == [1.0, 0.5]
    url, headers, body = calls[0]
    assert url == "https://api.x.ai/v1/chat/completions" and headers["authorization"] == "Bearer x-key"
    assert body["model"] == "grok-custom" and body["max_tokens"] == 256
    assert s.last_usage["input_tokens"] == 90


def test_excerpts_are_capped():
    from clipmaker.llm_scoring import MAX_EXCERPT_CHARS, AnthropicScorer

    t, calls = _recorder({"content": [{"type": "text", "text": "[0.5]"}], "usage": {"input_tokens": 1}})
    AnthropicScorer("k", transport=t).score(["x" * (MAX_EXCERPT_CHARS * 3)])
    prompt = calls[0][2]["messages"][0]["content"]
    assert "x" * MAX_EXCERPT_CHARS in prompt and "x" * (MAX_EXCERPT_CHARS + 1) not in prompt


def test_provider_from_env(monkeypatch):
    from clipmaker.llm_scoring import AnthropicScorer, GeminiScorer, XaiScorer, scorer_from_env

    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY", "CLIPMAKER_LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CLIPMAKER_LLM_SCORING", "1")
    monkeypatch.setenv("CLIPMAKER_LLM_PROVIDER", "google")
    assert scorer_from_env() is None  # no key for this provider
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert scorer_from_env() is None  # another provider's key doesn't count
    monkeypatch.setenv("GOOGLE_API_KEY", "g")
    assert isinstance(scorer_from_env(), GeminiScorer)
    monkeypatch.setenv("CLIPMAKER_LLM_PROVIDER", "xai")
    monkeypatch.setenv("XAI_API_KEY", "x")
    monkeypatch.setenv("CLIPMAKER_LLM_MODEL", "grok-other")
    s = scorer_from_env()
    assert isinstance(s, XaiScorer) and s.model == "grok-other"
    monkeypatch.setenv("CLIPMAKER_LLM_PROVIDER", "nope")
    assert scorer_from_env() is None
    monkeypatch.delenv("CLIPMAKER_LLM_PROVIDER")
    monkeypatch.delenv("CLIPMAKER_LLM_MODEL")
    s = scorer_from_env()
    assert isinstance(s, AnthropicScorer) and s.model == "claude-haiku-4-5"
