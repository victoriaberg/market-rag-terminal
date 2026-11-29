from datetime import datetime, timezone

from rich.console import Console

from src.schemas import RetrievedArticle, StockSnapshot, SynthesisReport
from src.ui.components import (
    format_volume,
    render_sources_table,
    render_synthesis_report,
    render_watchlist_table,
)
from src.ui.terminal import MarketTerminalApp, detect_ticker


def _make_snapshot(ticker: str = "AAPL", price: float = 235.50) -> StockSnapshot:
    return StockSnapshot(
        ticker=ticker,
        current_price=price,
        day_high=price + 2.0,
        day_low=price - 3.0,
        volume=45_200_000,
        timestamp=datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc),
    )


def _make_retrieved(ticker: str = "NVDA", title: str = "Nvidia launches new AI chip") -> RetrievedArticle:
    return RetrievedArticle(
        article_id="art-1",
        ticker=ticker,
        title=title,
        publisher="Reuters",
        link="https://example.com/nvda",
        publish_time=datetime(2026, 11, 29, 11, 30, tzinfo=timezone.utc),
        document=f"{title}\n\nStrong demand reported across hyperscalers.",
        semantic_score=0.88,
        recency_score=0.98,
        final_score=0.91,
    )


class FakeVectorStore:
    def __init__(self, count: int = 12) -> None:
        self._count = count

    def count(self) -> int:
        return self._count


class FakePoller:
    def __init__(self, snapshots: dict[str, StockSnapshot]) -> None:
        self._snapshots = snapshots
        self.poll_calls = 0

    def get_snapshots(self) -> dict[str, StockSnapshot]:
        return dict(self._snapshots)

    def poll_once(self) -> list:
        self.poll_calls += 1
        return ["dummy_article"]

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class FakeRetriever:
    def __init__(self, articles: list[RetrievedArticle]) -> None:
        self._articles = articles
        self.last_call: dict | None = None

    def retrieve(self, query_text: str, ticker: str | None = None, top_k: int = 5):
        self.last_call = {"query_text": query_text, "ticker": ticker, "top_k": top_k}
        return self._articles


class FakeSynthesizer:
    model = "openai/gpt-oss-20b"

    def __init__(self) -> None:
        self.last_call: dict | None = None

    def synthesize(self, query, articles, snapshot=None, ticker=None) -> SynthesisReport:
        self.last_call = {
            "query": query,
            "articles": articles,
            "snapshot": snapshot,
            "ticker": ticker,
        }
        return SynthesisReport(
            ticker=ticker or "MARKET",
            query=query,
            answer="**Executive Takeaway**\nNvidia demand remains strong [1].",
            sources=articles,
            model=self.model,
            generated_at=datetime(2026, 11, 29, 12, 5, tzinfo=timezone.utc),
        )


def test_format_volume():
    assert format_volume(1_250_000_000) == "1.25B"
    assert format_volume(45_200_000) == "45.2M"
    assert format_volume(8_500) == "8.5K"
    assert format_volume(420) == "420"


def test_render_watchlist_table_highlights_active_and_handles_missing():
    console = Console(record=True, width=100)
    table = render_watchlist_table(
        tickers=["AAPL", "MSFT"],
        snapshots={"AAPL": _make_snapshot("AAPL", 235.50)},
        active_ticker="AAPL",
    )
    console.print(table)
    output = console.export_text()

    assert "▶ AAPL" in output
    assert "$235.50" in output
    assert "45.2M" in output
    assert "MSFT" in output
    assert "pending" in output


def test_render_report_and_sources():
    console = Console(record=True, width=120)
    article = _make_retrieved("NVDA")
    report = SynthesisReport(
        ticker="NVDA",
        query="Why is NVDA up?",
        answer="**Executive Takeaway**\nNew chip launch drives rally [1].",
        sources=[article],
        model="openai/gpt-oss-20b",
        generated_at=datetime(2026, 11, 29, 12, 5, tzinfo=timezone.utc),
    )

    console.print(render_synthesis_report(report))
    console.print(render_sources_table(report.sources))
    output = console.export_text()

    assert "NVDA Due Diligence Brief" in output
    assert "New chip launch drives rally [1]." in output
    assert "Nvidia launches new AI chip" in output
    assert "0.91" in output


def test_detect_ticker_matches_symbol_alias_and_fallback():
    tracked = ["AAPL", "NVDA", "MSFT"]
    assert detect_ticker("Why is $NVDA up today?", tracked, fallback="AAPL") == "NVDA"
    assert detect_ticker("What is driving Nvidia earnings?", tracked, fallback="AAPL") == "NVDA"
    assert detect_ticker("Any general earnings risks?", tracked, fallback="AAPL") == "AAPL"
    assert detect_ticker("Any general earnings risks?", tracked, fallback=None) is None


def test_terminal_app_commands_and_query_routing():
    console = Console(record=True, width=120)
    nvda_snap = _make_snapshot("NVDA", 142.00)
    aapl_snap = _make_snapshot("AAPL", 235.50)
    poller = FakePoller({"AAPL": aapl_snap, "NVDA": nvda_snap})
    store = FakeVectorStore(count=15)
    retriever = FakeRetriever([_make_retrieved("NVDA")])
    synth = FakeSynthesizer()

    app = MarketTerminalApp(
        tickers=["AAPL", "NVDA"],
        top_k=3,
        poller=poller,
        vector_store=store,
        retriever=retriever,
        synthesizer=synth,
        console=console,
    )

    assert app.active_ticker == "AAPL"
    assert app.handle_input("/ticker NVDA") is True
    assert app.active_ticker == "NVDA"

    assert app.handle_input("/refresh") is True
    assert poller.poll_calls == 1

    assert app.handle_input("/help") is True
    assert app.handle_input("Why is Nvidia rallying?") is True

    assert retriever.last_call == {
        "query_text": "Why is Nvidia rallying?",
        "ticker": "NVDA",
        "top_k": 3,
    }
    assert synth.last_call is not None
    assert synth.last_call["ticker"] == "NVDA"
    assert synth.last_call["snapshot"] == nvda_snap

    output = console.export_text()
    assert "NVDA Due Diligence Brief" in output
    assert "Nvidia demand remains strong [1]." in output

    assert app.handle_input("/ticker ALL") is True
    assert app.active_ticker is None
    assert app.handle_input("/quit") is False
