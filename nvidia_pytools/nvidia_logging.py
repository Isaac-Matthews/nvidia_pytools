# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Logging utilities - Centralized logging configuration for library and CLI usage.

"""
Logging utilities for nvidia_pytools

This module provides centralized logging configuration for both library and CLI usage.
"""

import copy
import logging
import sys
from typing import Optional, Union


class ColoredFormatter(logging.Formatter):
    """Formatter that adds colors to log levels (for CLI mode)."""

    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
        "RESET": "\033[0m",
    }

    def format(self, record):
        record = copy.copy(record)
        if record.levelname in self.COLORS:
            record.levelname = f"{self.COLORS[record.levelname]}{record.levelname}{self.COLORS['RESET']}"
        return super().format(record)


def setup_logging(
    name: str = "nvidia_pytools",
    level: Union[str, int] = logging.INFO,
    cli_mode: bool = False,
    verbose: bool = False,
    quiet: bool = False,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """
    Set up logging with the specified configuration.

    Args:
        name: Logger name (default: "gpu_pytools")
        level: Logging level (default: INFO)
        cli_mode: Whether running in CLI mode (affects formatting)
        verbose: Enable verbose logging (sets level to DEBUG)
        quiet: Enable quiet mode (sets level to WARNING)
        log_file: Optional file path to write logs to
        format_string: Custom format string (if None, uses appropriate default)

    Returns:
        Configured logger instance
    """
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.WARNING
    elif isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    # Use a named logger — never modify the root logger
    pkg_logger = logging.getLogger(name)
    pkg_logger.handlers.clear()
    pkg_logger.setLevel(level)

    if format_string is None:
        if cli_mode:
            format_string = "%(name)s - %(levelname)s: %(message)s"
        else:
            format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    if cli_mode:
        formatter = ColoredFormatter(format_string)
    else:
        formatter = logging.Formatter(format_string)

    console_handler.setFormatter(formatter)
    pkg_logger.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        pkg_logger.addHandler(file_handler)

    return pkg_logger


def get_logger(name: str = "nvidia_pytools") -> logging.Logger:
    """
    Get a logger instance with the given name.

    Args:
        name: Logger name (default: "nvidia_pytools")

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


def setup_cli_logging(
    verbose: bool = False, quiet: bool = False, log_file: Optional[str] = None
) -> logging.Logger:
    """
    Convenience function to set up logging for CLI tools.

    Args:
        verbose: Enable verbose logging
        quiet: Enable quiet mode
        log_file: Optional log file path

    Returns:
        Configured logger instance
    """
    return setup_logging(cli_mode=True, verbose=verbose, quiet=quiet, log_file=log_file)


def setup_library_logging(
    level: Union[str, int] = logging.INFO, log_file: Optional[str] = None
) -> logging.Logger:
    """
    Convenience function to set up logging for library usage.

    Args:
        level: Logging level
        log_file: Optional log file path

    Returns:
        Configured logger instance
    """
    return setup_logging(cli_mode=False, level=level, log_file=log_file)


logger = get_logger(__name__)


def log_function_entry(func_name: str, *args, **kwargs) -> None:
    """Log function entry with arguments (for debugging)."""
    args_str = ", ".join(str(arg) for arg in args)
    kwargs_str = ", ".join(f"{k}={v}" for k, v in kwargs.items())
    all_args = ", ".join(filter(None, [args_str, kwargs_str]))
    logger.debug(f"Entering {func_name}({all_args})")


def log_function_exit(func_name: str, result=None) -> None:
    """Log function exit with result (for debugging)."""
    if result is not None:
        logger.debug(f"Exiting {func_name} with result: {result}")
    else:
        logger.debug(f"Exiting {func_name}")


def log_verification_step(
    step: str, status: str, details: str = "", log: Optional[logging.Logger] = None
) -> None:
    """Log a verification step with status."""
    _log = log or logger
    status_upper = status.upper()
    detail_str = f" {details}" if details else ""
    if status_upper in ["PASS", "SUCCESS", "OK"]:
        _log.info(f"✓ {step}:{detail_str} {status}")
    elif status_upper in ["FAIL", "FAILED", "ERROR"]:
        _log.error(f"! {step}:{detail_str} {status}")
    elif status_upper in ["SKIP", "SKIPPED"]:
        _log.warning(f"- {step}:{detail_str} {status}")
    else:
        _log.info(f"  {step}:{detail_str} {status}")


def log_policy_validation(policy_name: str, status: str, details: str = "") -> None:
    """Log policy validation results."""
    log_verification_step(f"Policy '{policy_name}' validation", status, details)


def log_network_request(
    url: str, method: str = "GET", status_code: Optional[int] = None
) -> None:
    """Log network requests."""
    msg = f"{method} {url}"
    if status_code is not None:
        msg += f" - Status: {status_code}"
    logger.debug(msg)


def log_section_header(title: str) -> None:
    """Log a section header."""
    logger.debug(f"Section: {title}")
