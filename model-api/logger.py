import os
import logging
from logging.handlers import TimedRotatingFileHandler
import sys

# ensure log directory exists
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# log format
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# log level mapping
LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}

# default log level
DEFAULT_LOG_LEVEL = "debug"


def get_logger(name, level=None, log_file=None, console=True):
    """
    get logger

    Args:
        name: logger name
        level: log level (debug, info, warning, error, critical)
        log_file: log file name (without path and extension)
        console: whether to output to console

    Returns:
        logger: logger instance
    """
    # get log level
    log_level = LOG_LEVELS.get(level or DEFAULT_LOG_LEVEL, logging.INFO)

    # create logger
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    # clear existing handlers
    if logger.handlers:
        logger.handlers.clear()

    # create formatter
    formatter = logging.Formatter(LOG_FORMAT)

    # add console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # add file handler (by date rotation)
    if log_file:
        # use unified app.log as log file name
        log_file = "app"

        # log file path
        log_path = os.path.join(LOG_DIR, f"{log_file}.log")

        # create file handler (by date rotation)
        file_handler = TimedRotatingFileHandler(
            log_path,
            when="midnight",  # rotate by midnight
            interval=1,  # interval is 1 day
            backupCount=30,  # keep 30 days of logs
            encoding="utf-8",
        )

        # set suffix format to .YYYY-MM-DD
        file_handler.suffix = "%Y-%m-%d"

        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# create default logger (using unified app.log)
default_logger = get_logger("one-api-qa", log_file=True, console=True)


# convenient log function
def debug(msg, *args, **kwargs):
    default_logger.debug(msg, *args, **kwargs)


def info(msg, *args, **kwargs):
    default_logger.info(msg, *args, **kwargs)


def warning(msg, *args, **kwargs):
    default_logger.warning(msg, *args, **kwargs)


def error(msg, *args, **kwargs):
    default_logger.error(msg, *args, **kwargs)


def critical(msg, *args, **kwargs):
    default_logger.critical(msg, *args, **kwargs)


# alias
warn = warning
