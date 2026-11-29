"""Interactive Rich terminal controller wiring ingestion, RAG, and LLM synthesis."""

from __future__ import annotations

import re
from typing import Any

from rich.console import Console
from rich.prompt import Prompt

from src.config import settings
from src.inference.llm_client import FinancialSynthesizer
from src.ingestion.poller import MarketPoller
from src.rag.retriever import TimeDecayRetriever
from src.rag.vector_store import NewsVectorStore
from src.ui.components import (
    render_header,
    render_help_panel,
    render_sources_table,
    render_synthesis_report,
    render_watchlist_table,
)


def detect_ticker(
    query: str,
    tracked_tickers: list[str],
    fallback: str | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> str | None:
    """Infers a tracked ticker from a user's natural-language query.

    Checks for explicit ticker symbols (e.g. ``AAPL`` or ``$AAPL``) first, then
    configured company aliases (e.g. ``Apple``, ``Nvidia``), falling back to the
    currently selected active ticker.
    """
    alias_map = aliases if aliases is not None else settings.ticker_aliases
    upper_tickers = [t.upper() for t in tracked_tickers]

    for ticker in upper_tickers:
        if re.search(rf"(?:\$|\b){re.escape(ticker)}\b", query, flags=re.IGNORECASE):
            return ticker

    for ticker in upper_tickers:
        for alias in alias_map.get(ticker, []):
            if re.search(rf"\b{re.escape(alias)}\b", query, flags=re.IGNORECASE):
                return ticker

    return fallback


class MarketTerminalApp:
    """Interactive terminal dashboard for real-time financial RAG due diligence."""

    def __init__(
        self,
        tickers: list[str] | None = None,
        top_k: int = 5,
        poller: Any | None = None,
        vector_store: Any | None = None,
        retriever: Any | None = None,
        synthesizer: Any | None = None,
        console: Console | None = None,
    ) -> None:
        self.tickers = [t.upper() for t in (tickers or settings.default_tickers)]
        self.top_k = top_k
        self.active_ticker: str | None = self.tickers[0] if self.tickers else None
        self.console = console or Console()

        self.vector_store = vector_store if vector_store is not None else NewsVectorStore()
        self.retriever = (
            retriever if retriever is not None else TimeDecayRetriever(self.vector_store)
        )
        self.poller = (
            poller
            if poller is not None
            else MarketPoller(
                tickers=self.tickers,
                on_new_articles=self.vector_store.upsert_articles,
            )
        )

        self._synthesizer = synthesizer
        self._llm_init_error: str | None = None
        if self._synthesizer is None:
            try:
                self._synthesizer = FinancialSynthesizer()
            except ValueError as exc:
                self._llm_init_error = str(exc)

    @property
    def model_name(self) -> str:
        if self._synthesizer is not None:
            return str(getattr(self._synthesizer, "model", settings.llm_model))
        return settings.llm_model

    def _print_dashboard(self) -> None:
        self.console.print(
            render_header(
                tickers=self.tickers,
                indexed_count=self.vector_store.count(),
                model=self.model_name,
                active_ticker=self.active_ticker,
            )
        )
        self.console.print(
            render_watchlist_table(
                tickers=self.tickers,
                snapshots=self.poller.get_snapshots(),
                active_ticker=self.active_ticker,
            )
        )

    def _handle_ticker_command(self, args: str) -> None:
        target = args.strip().upper()
        if not target:
            self.console.print(
                f"[yellow]Active ticker:[/yellow] {self.active_ticker or 'ALL'}. "
                "Usage: /ticker <SYMBOL|ALL>"
            )
            return
        if target == "ALL":
            self.active_ticker = None
            self.console.print("[green]Switched focus to ALL tracked tickers.[/green]")
            return
        if target not in self.tickers:
            self.console.print(
                f"[yellow]'{target}' is not in the current watchlist ({', '.join(self.tickers)}).[/yellow]"
            )
            return
        self.active_ticker = target
        self.console.print(f"[green]Active ticker switched to {target}.[/green]")

    def _handle_refresh_command(self) -> None:
        with self.console.status("[bold cyan]Polling live prices & news...[/bold cyan]"):
            new_articles = self.poller.poll_once()
        self.console.print(
            f"[green]Refresh complete:[/green] {len(new_articles)} new article(s) indexed "
            f"(total: {self.vector_store.count()})."
        )
        self.console.print(
            render_watchlist_table(
                tickers=self.tickers,
                snapshots=self.poller.get_snapshots(),
                active_ticker=self.active_ticker,
            )
        )

    def _handle_query(self, query: str) -> None:
        if self._synthesizer is None:
            self.console.print(
                f"[bold red]LLM unavailable:[/bold red] {self._llm_init_error or 'Missing API key.'}"
            )
            return

        target_ticker = detect_ticker(
            query=query,
            tracked_tickers=self.tickers,
            fallback=self.active_ticker,
        )
        snapshots = self.poller.get_snapshots()
        snapshot = snapshots.get(target_ticker) if target_ticker else None

        label = target_ticker or "ALL"
        try:
            with self.console.status(
                f"[bold cyan]Retrieving context & synthesizing {label} brief...[/bold cyan]"
            ):
                articles = self.retriever.retrieve(
                    query_text=query,
                    ticker=target_ticker,
                    top_k=self.top_k,
                )
                report = self._synthesizer.synthesize(
                    query=query,
                    articles=articles,
                    snapshot=snapshot,
                    ticker=target_ticker,
                )
        except Exception as exc:
            self.console.print(f"[bold red]Synthesis failed:[/bold red] {exc}")
            return

        self.console.print(render_synthesis_report(report))
        if report.sources:
            self.console.print(render_sources_table(report.sources))

    def handle_input(self, raw_input: str) -> bool:
        """Processes a single line of user input. Returns False to exit the app."""
        text = raw_input.strip()
        if not text:
            return True

        if text.startswith("/"):
            parts = text.split(maxsplit=1)
            cmd = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit", "/q"):
                return False
            if cmd in ("/help", "/h"):
                self.console.print(render_help_panel())
                return True
            if cmd in ("/watchlist", "/w"):
                self._print_dashboard()
                return True
            if cmd in ("/refresh", "/r"):
                self._handle_refresh_command()
                return True
            if cmd in ("/ticker", "/t"):
                self._handle_ticker_command(args)
                return True

            self.console.print(
                f"[yellow]Unknown command '{cmd}'. Type /help to see available commands.[/yellow]"
            )
            return True

        self._handle_query(text)
        return True

    def run(self, initial_poll: bool = True) -> None:
        """Starts background polling and enters the interactive prompt loop."""
        if initial_poll:
            with self.console.status(
                "[bold cyan]Fetching initial market snapshots & news...[/bold cyan]"
            ):
                self.poller.poll_once()

        self.poller.start()
        try:
            self._print_dashboard()
            if self._llm_init_error:
                self.console.print(
                    f"[bold yellow]Warning:[/bold yellow] {self._llm_init_error}"
                )

            while True:
                focus = self.active_ticker or "ALL"
                try:
                    user_input = Prompt.ask(
                        f"\n[bold cyan][{focus}][/bold cyan] Ask",
                        console=self.console,
                    )
                except (KeyboardInterrupt, EOFError):
                    self.console.print("\n[dim]Exiting Market RAG Terminal...[/dim]")
                    break

                if not self.handle_input(user_input):
                    self.console.print("[dim]Shutting down background poller. Goodbye![/dim]")
                    break
        finally:
            self.poller.stop()
