"""Centralized standard-library logging setup.

The public boundary deliberately remains setup_logger / get_logger so
a future backend change does not affect application modules.
"""
from __future__ import annotations

import logging

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logger(level: int = logging.INFO) -> None:
    """Configure logging at the entrypoint, preserving pre-existing handlers."""
    logging.basicConfig(level=level, format=DEFAULT_LOG_FORMAT)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
