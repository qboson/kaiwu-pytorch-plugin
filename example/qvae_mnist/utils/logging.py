# -*- coding: utf-8 -*-
"""
Logging-based methods and helpers.
"""

import logging
import os
import sys
import threading
import weakref
from logging.handlers import TimedRotatingFileHandler

FORMATTER = logging.Formatter("%(asctime)s - %(name)s — %(levelname)s — %(message)s")
LOG_FILE = "training.log"
_SETUP_LOCK = threading.RLock()
_FILE_HANDLERS = weakref.WeakValueDictionary()


def get_console_handler():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(FORMATTER)
    return handler

def get_file_handler():
    handler = TimedRotatingFileHandler(LOG_FILE, when="midnight", delay=True)
    handler.setFormatter(FORMATTER)
    return handler

def get_logger(logger_name: str):
    """Keep one rollover owner per log path across training components."""
    logger = logging.getLogger(logger_name)
    with _SETUP_LOCK:
        if not logger.handlers:
            path = os.path.normcase(os.path.abspath(LOG_FILE))
            handler = _FILE_HANDLERS.get(path)
            if handler is None:
                handler = get_file_handler()
                _FILE_HANDLERS[path] = handler
            logger.setLevel(logging.DEBUG)
            logger.addHandler(get_console_handler())
            logger.addHandler(handler)
            logger.propagate = False
    return logger