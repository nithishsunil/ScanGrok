"""Tests for the Gemini client and structured market analyst."""

import json
from types import SimpleNamespace

import pytest

from scangrok.intelligence.llm_client import (
    LLMConfig,
    LLMGenerationError,
    GeminiLLMClient,
)
from scangrok.intelligence.market_analyst import (
    MarketAnalyst,
    MarketAnalysisError,
)


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


class FakeClient:
    def __init__(self, outcomes):
        self.models = FakeModels(outcomes)


def test_fast_tier_uses_primary_model_and_json_schema():
    fake = FakeClient(['{"ok": true}'])
    client = GeminiLLMClient(client=fake)

    result = client.generate("prompt", json_schema={"type": "object"})

    assert result.model == "gemini-3.8-flash"
    assert result.fallback_used is False
    assert fake.models.calls[0]["config"]["response_mime_type"] == "application/json"
    assert fake.models.calls[0]["config"]["response_json_schema"] == {"type": "object"}


def test_primary_failure_uses_fallback_model():
    fake = FakeClient([RuntimeError("primary unavailable"), "fallback response"])
    client = GeminiLLMClient(client=fake)

    result = client.generate("prompt", tier="fast")

    assert result.model == "gemini-4-hydrogen"
    assert result.fallback_used is True
    assert [call["model"] for call in fake.models.calls] == [
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
    ]


def test_all_model_failures_raise_generation_error():
    fake = FakeClient([RuntimeError("primary"), RuntimeError("fallback")])
    client = GeminiLLMClient(client=fake)

    with pytest.raises(LLMGenerationError, match="All configured fast models failed"):
        client.generate("prompt")


def test_empty_prompt_rejected():
    client = GeminiLLMClient(client=FakeClient(["ok"]))

    with pytest.raises(ValueError, match="Prompt"):
        client.generate("  ")


def test_invalid_model_tier_rejected():
    client = GeminiLLMClient(client=FakeClient(["ok"]))

    with pytest.raises(ValueError, match="tier"):
        client.generate("prompt", tier="unknown")


def test_invalid_llm_config_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        LLMConfig(max_output_tokens=0)


def valid_payload():
    return {
        "ai_score": 82,
        "confidence": "MEDIUM",
        "summary": "Momentum and trend agree.",
        "positive_factors": ["RSI in bullish zone"],
        "risk_factors": ["Volume is declining"],
        "veto": False,
        "veto_reason": "",
    }


def test_market_analyst_returns_validated_result():
    fake = FakeClient([json.dumps(valid_payload())])
    analyst = MarketAnalyst(GeminiLLMClient(client=fake))

    result = analyst.analyze({"ticker": "AAPL", "quant_score": 78})

    assert result.ai_score == 82
    assert result.confidence == "MEDIUM"
    assert result.veto is False
    assert result.model == "gemini-3.8-flash"
    assert "NOT a probability" in fake.models.calls[0]["contents"]


def test_market_analyst_records_advisory_veto():
    payload = valid_payload()
    payload["veto"] = True
    payload["veto_reason"] = "Input data conflicts."
    fake = FakeClient([json.dumps(payload)])

    result = MarketAnalyst(GeminiLLMClient(client=fake)).analyze(
        {"ticker": "AAPL"}
    )

    assert result.veto is True
    assert result.veto_reason == "Input data conflicts."


@pytest.mark.parametrize("score", [-1, 101, True, float("nan")])
def test_invalid_ai_score_rejected(score):
    payload = valid_payload()
    payload["ai_score"] = score
    fake = FakeClient([json.dumps(payload)])

    with pytest.raises(MarketAnalysisError, match="ai_score"):
        MarketAnalyst(GeminiLLMClient(client=fake)).analyze({"ticker": "AAPL"})


def test_veto_requires_reason():
    payload = valid_payload()
    payload["veto"] = True
    fake = FakeClient([json.dumps(payload)])

    with pytest.raises(MarketAnalysisError, match="veto_reason"):
        MarketAnalyst(GeminiLLMClient(client=fake)).analyze({"ticker": "AAPL"})


def test_invalid_json_from_primary_uses_fallback():
    fake = FakeClient(["not json", json.dumps(valid_payload())])

    result = MarketAnalyst(GeminiLLMClient(client=fake)).analyze(
        {"ticker": "AAPL"}
    )

    assert result.fallback_used is True
    assert result.model == "gemini-4-hydrogen"


def test_invalid_json_from_all_models_raises_generation_error():
    fake = FakeClient(["not json", "still not json"])

    with pytest.raises(LLMGenerationError, match="All configured fast models failed"):
        MarketAnalyst(GeminiLLMClient(client=fake)).analyze({"ticker": "AAPL"})


def test_non_json_candidate_rejected_before_api_call():
    fake = FakeClient(["unused"])
    analyst = MarketAnalyst(GeminiLLMClient(client=fake))

    with pytest.raises(ValueError, match="JSON-safe"):
        analyst.analyze({"bad": object()})

    assert fake.models.calls == []



def test_client_loads_models_from_application_settings(monkeypatch):
    monkeypatch.setenv("SCAN_GEMINI_KEY", "test-key")
    fake = FakeClient(["ok"])
    client = GeminiLLMClient.from_settings(
        {
            "ai": {
                "enabled": True,
                "provider": "gemini",
                "api_key_env": "SCAN_GEMINI_KEY",
                "models": {
                    "fast": "custom-fast",
                    "fast_fallback": "custom-fallback",
                },
                "generation": {
                    "temperature": 0.1,
                    "max_output_tokens": 500,
                },
            }
        },
        client=fake,
    )

    result = client.generate("prompt")

    assert result.model == "custom-fast"
    assert fake.models.calls[0]["config"]["temperature"] == 0.1
    assert fake.models.calls[0]["config"]["max_output_tokens"] == 500


def test_client_rejects_disabled_ai_settings():
    with pytest.raises(ValueError, match="disabled"):
        GeminiLLMClient.from_settings({"ai": {"enabled": False}}, client=FakeClient(["ok"]))


def test_client_rejects_unsupported_provider():
    with pytest.raises(ValueError, match="Only the Gemini"):
        GeminiLLMClient.from_settings(
            {"ai": {"enabled": True, "provider": "openai"}},
            client=FakeClient(["ok"]),
        )
