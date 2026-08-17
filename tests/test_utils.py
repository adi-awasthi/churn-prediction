"""Unit tests for utility modules."""

import logging

from src.utils.config import TARGET_COLUMN
from src.utils.logger import setup_logging


def test_setup_logging() -> None:
    """Test that logger configures correctly."""
    setup_logging()
    logger = logging.getLogger()
    assert logger.level == logging.INFO


def test_config() -> None:
    """Test config constants."""
    assert TARGET_COLUMN == "Churn"
