# -*- coding: utf-8 -*-
"""
Logging-based methods and helpers.
"""

import logging
import sys
from logging.handlers import TimedRotatingFileHandler

FORMATTER = logging.Formatter("%(asctime)s - %(name)s — %(levelname)s — %(message)s")
LOG_FILE = "training.log"


class _ConsoleHandler(logging.StreamHandler):
    """Keep redirected console messages readable on legacy code pages."""

    def format(self, record):
        text = super().format(record)
        encoding = getattr(self.stream, "encoding", None)
        errors = getattr(self.stream, "errors", None) or "strict"
        if encoding and errors in ("strict", "surrogateescape"):
            try:
                text.encode(encoding, errors)
            except UnicodeEncodeError:
                return text.encode(encoding, "backslashreplace").decode(encoding)
        return text


def get_console_handler():
    handler = _ConsoleHandler(sys.stdout)
    handler.setFormatter(FORMATTER)
    return handler

def get_file_handler():
    handler = TimedRotatingFileHandler(LOG_FILE, when="midnight", delay=True)
    handler.setFormatter(FORMATTER)
    return handler

def get_logger(logger_name: str):
    logger = logging.getLogger(logger_name)
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        logger.addHandler(get_console_handler())
        logger.addHandler(get_file_handler())
        logger.propagate = False
    return logger