"""Project-wide logging configuration for ChurnSense AI.

Call ``setup_logging()`` once at application startup (e.g. in
``train_pipeline.main()``) to configure the root logger. Every
module should then obtain its own logger with::

    import logging
    logger = logging.getLogger(__name__)
"""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger for the entire application.

    Sets a consistent format and directs output to ``stdout`` so
    that log messages are visible in both terminals and CI runners.

    Args:
    ----
        level: Logging threshold. Defaults to ``logging.INFO``.

    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
