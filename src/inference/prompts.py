"""Prompt templates and context formatters for financial due diligence synthesis."""

from __future__ import annotations

from src.schemas import RetrievedArticle, StockSnapshot

SYSTEM_PROMPT = """You are a concise, objective equity research analyst inside a live market terminal.
Your job is to synthesize a grounded due diligence brief using ONLY the provided live market snapshot and retrieved news articles.

Rules:
1. Ground every factual claim in the provided context and cite articles inline using bracketed numbers like [1], [2].
2. Prioritize the most recent developments and highlight when older news conflicts with newer headlines.
3. Never invent numbers, earnings figures, dates, or events that are not present in the context.
4. If the provided articles do not contain enough information to answer the question, state that clearly.
5. Structure your response cleanly with three short sections:
   - **Executive Takeaway** (2-3 sentences)
   - **Key Catalysts & Risks** (concise bullet points with inline [n] citations)
   - **Data Gaps** (1 sentence only if relevant info is missing; otherwise omit)
"""


def format_snapshot(snapshot: StockSnapshot | None) -> str:
    """Formats a StockSnapshot into a readable block for the LLM prompt."""
    if snapshot is None:
        return "Live Market Snapshot: Unavailable"

    fields = snapshot.model_dump(exclude_none=True)
    lines = ["Live Market Snapshot:"]
    for key, value in fields.items():
        label = key.replace("_", " ").title()
        lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def format_articles(articles: list[RetrievedArticle]) -> str:
    """Formats retrieved articles as numbered context blocks for inline citations."""
    if not articles:
        return "Retrieved News Articles: None available."

    blocks: list[str] = ["Retrieved News Articles (ranked by semantic relevance + recency):"]
    for idx, article in enumerate(articles, start=1):
        published = article.publish_time.strftime("%Y-%m-%d %H:%M UTC")
        blocks.append(
            f"[{idx}] {article.title}\n"
            f"    Publisher: {article.publisher} | Published: {published} | "
            f"Score: {article.final_score:.2f} (sem={article.semantic_score:.2f}, rec={article.recency_score:.2f})\n"
            f"    Content: {article.document}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(
    query: str,
    articles: list[RetrievedArticle],
    snapshot: StockSnapshot | None = None,
) -> str:
    """Combines the user's question, live snapshot, and ranked articles into one prompt."""
    return (
        f"User Question: {query}\n\n"
        f"{format_snapshot(snapshot)}\n\n"
        f"{format_articles(articles)}\n\n"
        "Synthesize a grounded due diligence response following all system instructions."
    )
