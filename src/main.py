"""CLI entry point for Market RAG Terminal (`python -m src.main`)."""

from __future__ import annotations

import argparse
import logging

from src.ui.terminal import MarketTerminalApp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="market-rag-terminal",
        description="Real-time stock due diligence terminal powered by local RAG.",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Optional list of ticker symbols to track (overrides default_tickers).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top time-decay ranked articles to pass to the LLM (default: 5).",
    )
    parser.add_argument(
        "--no-initial-poll",
        action="store_true",
        help="Skip the blocking initial yfinance poll on startup (use existing ChromaDB cache).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show verbose background poller and library logs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Keep background poller & yfinance logs from breaking the interactive Rich prompt
    log_level = logging.INFO if args.debug else logging.CRITICAL
    logging.basicConfig(level=log_level, format="%(levelname)s %(name)s: %(message)s")
    app = MarketTerminalApp(tickers=args.tickers, top_k=args.top_k)
    app.run(initial_poll=not args.no_initial_poll)


if __name__ == "__main__":
    main()
