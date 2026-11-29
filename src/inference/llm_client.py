"""OpenAI-compatible LLM client for synthesizing financial due diligence briefs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from openai import OpenAI

from src.config import settings
from src.inference.prompts import SYSTEM_PROMPT, build_user_prompt
from src.schemas import RetrievedArticle, StockSnapshot, SynthesisReport


class FinancialSynthesizer:
    """Generates cited financial synthesis reports from retrieved news and live snapshots."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model or settings.llm_model
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_tokens = max_tokens if max_tokens is not None else settings.llm_max_tokens

        if client is not None:
            self._client = client
        else:
            resolved_key = api_key if api_key is not None else settings.llm_api_key
            if not resolved_key:
                raise ValueError(
                    "LLM_API_KEY is not set. Add your Groq (or OpenAI-compatible) API key to .env."
                )
            self._client = OpenAI(
                base_url=base_url or settings.llm_base_url,
                api_key=resolved_key,
            )

    def synthesize(
        self,
        query: str,
        articles: list[RetrievedArticle],
        snapshot: StockSnapshot | None = None,
        ticker: str | None = None,
    ) -> SynthesisReport:
        """Calls the LLM to produce a grounded, cited brief from the provided context."""
        resolved_ticker = (
            ticker.upper()
            if ticker
            else (snapshot.ticker.upper() if snapshot else (articles[0].ticker.upper() if articles else "MARKET"))
        )

        # Avoid wasting an API call or hallucinating when there is zero context
        if not articles and snapshot is None:
            return SynthesisReport(
                ticker=resolved_ticker,
                query=query,
                answer="No indexed news articles or market snapshot are available yet to answer this query.",
                sources=[],
                model=self.model,
                generated_at=datetime.now(timezone.utc),
            )

        user_prompt = build_user_prompt(query=query, articles=articles, snapshot=snapshot)
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        content = (response.choices[0].message.content or "").strip()
        return SynthesisReport(
            ticker=resolved_ticker,
            query=query,
            answer=content,
            sources=articles,
            model=self.model,
            generated_at=datetime.now(timezone.utc),
        )
