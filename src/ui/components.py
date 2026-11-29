"""Pure Rich UI renderables for the Market RAG Terminal."""

from __future__ import annotations

from rich import box
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.schemas import RetrievedArticle, StockSnapshot, SynthesisReport


def format_volume(volume: int) -> str:
    """Formats share volume compactly (e.g. 45.2M, 1.12B)."""
    if volume >= 1_000_000_000:
        return f"{volume / 1_000_000_000:.2f}B"
    if volume >= 1_000_000:
        return f"{volume / 1_000_000:.1f}M"
    if volume >= 1_000:
        return f"{volume / 1_000:.1f}K"
    return str(volume)


def render_header(
    tickers: list[str],
    indexed_count: int,
    model: str,
    active_ticker: str | None = None,
) -> Panel:
    """Builds the top status banner for the terminal."""
    focus = active_ticker or "ALL"
    content = Text.assemble(
        ("MARKET RAG TERMINAL", "bold cyan"),
        ("  |  ", "dim"),
        ("Focus: ", "dim"),
        (focus, "bold yellow"),
        ("  |  ", "dim"),
        ("Indexed Articles: ", "dim"),
        (str(indexed_count), "bold green"),
        ("  |  ", "dim"),
        ("Model: ", "dim"),
        (model, "bold magenta"),
        ("\n", ""),
        ("Watchlist: ", "dim"),
        (", ".join(tickers), "white"),
        ("   •   ", "dim"),
        ("Type a question or /help for commands", "italic dim"),
    )
    return Panel(content, box=box.ROUNDED, border_style="cyan", padding=(0, 1))


def render_watchlist_table(
    tickers: list[str],
    snapshots: dict[str, StockSnapshot],
    active_ticker: str | None = None,
) -> Table:
    """Builds a live market snapshot table for all tracked tickers."""
    table = Table(
        title="Live Watchlist",
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
        expand=True,
    )
    table.add_column("Ticker", style="bold", no_wrap=True)
    table.add_column("Price", justify="right")
    table.add_column("Day Range", justify="right")
    table.add_column("Volume", justify="right")
    table.add_column("Updated (UTC)", justify="right", style="dim")

    for ticker in tickers:
        symbol = ticker.upper()
        is_active = active_ticker is not None and symbol == active_ticker.upper()
        label = f"▶ {symbol}" if is_active else f"  {symbol}"
        row_style = "bold yellow" if is_active else ""

        snap = snapshots.get(symbol)
        if snap is None:
            table.add_row(label, "—", "—", "—", "pending", style=row_style)
        else:
            table.add_row(
                label,
                f"${snap.current_price:,.2f}",
                f"${snap.day_low:,.2f} – ${snap.day_high:,.2f}",
                format_volume(snap.volume),
                snap.timestamp.strftime("%H:%M:%S"),
                style=row_style,
            )
    return table


def render_synthesis_report(report: SynthesisReport) -> Panel:
    """Renders an LLM-generated SynthesisReport as formatted Markdown inside a Panel."""
    timestamp = report.generated_at.strftime("%Y-%m-%d %H:%M UTC")
    return Panel(
        Markdown(report.answer),
        title=f"[bold cyan]{report.ticker} Due Diligence Brief[/bold cyan]",
        subtitle=f"[dim]{report.model}  •  {timestamp}[/dim]",
        box=box.ROUNDED,
        border_style="green",
        padding=(1, 2),
    )


def render_sources_table(sources: list[RetrievedArticle]) -> Table:
    """Renders the numbered sources table matching inline [1], [2] citations."""
    table = Table(
        title="Retrieved Sources (Time-Decay Ranked)",
        box=box.SIMPLE,
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("#", style="bold cyan", width=4, no_wrap=True)
    table.add_column("Headline", ratio=3)
    table.add_column("Publisher", style="dim", ratio=1)
    table.add_column("Published (UTC)", justify="right", style="dim", no_wrap=True)
    table.add_column("Score (sem / rec)", justify="right", no_wrap=True)

    for idx, article in enumerate(sources, start=1):
        table.add_row(
            f"[{idx}]",
            article.title,
            article.publisher,
            article.publish_time.strftime("%Y-%m-%d %H:%M"),
            f"[bold]{article.final_score:.2f}[/bold] ({article.semantic_score:.2f} / {article.recency_score:.2f})",
        )
    return table


def render_help_panel() -> Panel:
    """Renders a concise command reference for the interactive terminal."""
    help_text = (
        "[bold cyan]<your question>[/bold cyan]       Ask about the active ticker "
        "(or mention any tracked ticker/company name)\n"
        "[bold cyan]/ticker <SYMBOL|ALL>[/bold cyan]  Switch active ticker focus (alias: [dim]/t[/dim])\n"
        "[bold cyan]/watchlist[/bold cyan]            Display latest market snapshots (alias: [dim]/w[/dim])\n"
        "[bold cyan]/refresh[/bold cyan]              Poll yfinance & index new articles now (alias: [dim]/r[/dim])\n"
        "[bold cyan]/help[/bold cyan]                 Show this command guide (alias: [dim]/h[/dim])\n"
        "[bold cyan]/quit[/bold cyan]                 Stop background poller and exit (alias: [dim]/q[/dim])"
    )
    return Panel(
        help_text,
        title="[bold cyan]Commands[/bold cyan]",
        box=box.ROUNDED,
        border_style="blue",
        padding=(0, 1),
    )
