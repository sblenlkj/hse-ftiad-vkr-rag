"""Console entry point: uv run vkr-searcher [options]."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from vkr_searcher.core.logger import setup_logger
from vkr_searcher.application.preprocessing.parsing.searcher import DEFAULT_OUTPUT, collect


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect HSE FinTech theses to a single JSONL file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-pages", type=int, default=34)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--start-year", type=int, default=2017)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    setup_logger(level=logging.INFO)
    result = collect(**vars(args))
    print(f"Done: {result['total']} unique VKRs ({result['new']} downloaded in this run).")


if __name__ == "__main__":
    main()
