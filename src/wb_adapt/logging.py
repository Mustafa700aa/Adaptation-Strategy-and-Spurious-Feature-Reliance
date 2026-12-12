"""Structured logging: console plus optional JSONL event file."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOGGER_NAME = "wb_adapt"


def _json_formatter(record: logging.LogRecord) -> str:
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": record.levelname,
        "logger": record.name,
        "message": record.getMessage(),
    }
    extra = getattr(record, "event_fields", None)
    if isinstance(extra, dict):
        payload.update(extra)
    if record.exc_info:
        payload["exception"] = logging.Formatter().formatException(record.exc_info)
    return json.dumps(payload, default=str, sort_keys=True)


class _JsonFileHandler(logging.FileHandler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = _json_formatter(record) + "\n"
            stream = self.stream
            stream.write(msg)
            self.flush()
        except Exception:  # pragma: no cover - logging must never crash runs
            self.handleError(record)


def setup_logging(
    level: str = "INFO",
    json_log_path: str | Path | None = None,
) -> logging.Logger:
    """Configure console logging and an optional JSONL event log."""
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(console)

    if json_log_path is not None:
        path = Path(json_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = _JsonFileHandler(path, mode="a", encoding="utf-8")
        logger.addHandler(file_handler)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME)


def log_event(message: str, **fields: Any) -> None:
    """Log a message with structured fields (rendered in the JSONL log)."""
    logger = get_logger()
    # Attach fields so the JSON formatter can pick them up.
    record = logger.makeRecord(
        _LOGGER_NAME, logging.INFO, __file__, 1, message, None, None
    )
    record.event_fields = fields
    for handler in logger.handlers:
        if isinstance(handler, _JsonFileHandler):
            handler.emit(record)
    logger.info("%s %s", message, json.dumps(fields, default=str, sort_keys=True))
