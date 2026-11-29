from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from src.inference.llm_client import FinancialSynthesizer
from src.inference.prompts import SYSTEM_PROMPT, build_user_prompt
from src.schemas import RetrievedArticle


class FakeOpenAIClient:
    """Minimal mock of openai.OpenAI for fast, offline unit tests."""

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.last_kwargs: dict | None = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply_text))]
        )


def _make_retrieved(title: str = "Apple gains US smartphone share") -> RetrievedArticle:
    return RetrievedArticle(
        article_id="abc123",
        ticker="AAPL",
        title=title,
        publisher="Reuters",
        link="https://example.com/aapl",
        publish_time=datetime(2026, 11, 27, 13, 0, tzinfo=timezone.utc),
        document=f"{title}\n\nShipments rose to 57% in the US.",
        semantic_score=0.82,
        recency_score=0.95,
        final_score=0.86,
    )


def test_build_user_prompt_includes_numbered_sources():
    article = _make_retrieved()
    prompt = build_user_prompt("What is driving Apple right now?", [article])

    assert "What is driving Apple right now?" in prompt
    assert "[1] Apple gains US smartphone share" in prompt
    assert "Publisher: Reuters" in prompt
    assert "Score: 0.86" in prompt


def test_synthesizer_calls_llm_and_returns_report():
    fake_client = FakeOpenAIClient("**Executive Takeaway**\nApple gained share [1].")
    synth = FinancialSynthesizer(model="openai/gpt-4o-mini", client=fake_client)
    article = _make_retrieved()

    report = synth.synthesize("Why is AAPL moving?", [article], ticker="AAPL")

    assert report.ticker == "AAPL"
    assert report.model == "openai/gpt-4o-mini"
    assert "[1]" in report.answer
    assert len(report.sources) == 1
    assert fake_client.last_kwargs is not None
    assert fake_client.last_kwargs["model"] == "openai/gpt-4o-mini"
    assert fake_client.last_kwargs["messages"][0]["content"] == SYSTEM_PROMPT


def test_synthesizer_returns_fallback_when_no_context():
    fake_client = FakeOpenAIClient("Should not be called")
    synth = FinancialSynthesizer(model="openai/gpt-4o-mini", client=fake_client)

    report = synth.synthesize("Any updates?", [], ticker="AAPL")

    assert "No indexed news articles" in report.answer
    assert fake_client.last_kwargs is None


def test_synthesizer_requires_api_key_without_injected_client():
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        FinancialSynthesizer(api_key="")
