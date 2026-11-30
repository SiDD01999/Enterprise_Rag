import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


def setup_logger(name: str = "llm_service") -> logging.Logger:
    """Configures and returns a logger that outputs structured JSON lines to stdout."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

    return logger


def log_event(logger: logging.Logger, level: str = "info", **kwargs: Any) -> None:
    """Emits a structured log entry with UTC ISO timestamp as a single JSON line."""
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        **kwargs,
    }
    log_func = getattr(logger, level.lower(), logger.info)
    log_func(json.dumps(payload))
