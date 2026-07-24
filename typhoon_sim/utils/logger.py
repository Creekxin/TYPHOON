"""Structured logging via loguru — zero boilerplate."""

import sys
from loguru import logger


def setup_logger(level: str = "INFO") -> None:
    """Configure loguru with coloured console output.

    Parameters
    ----------
    level : str
        One of TRACE, DEBUG, INFO, SUCCESS, WARNING, ERROR, CRITICAL.
    """
    logger.remove()  # remove default handler
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=level,
        colorize=True,
    )
