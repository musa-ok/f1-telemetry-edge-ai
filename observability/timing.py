"""Execution timing utilities for observability."""

import functools
import time
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from observability.logger import get_logger

P = ParamSpec("P")
R = TypeVar("R")

logger = get_logger(__name__)


def log_execution_time(
    operation: str,
    duration_ms: float,
    **extra: Any,
) -> None:
    """Emit a structured log entry for a timed operation.

    Args:
        operation: Human-readable name of the operation.
        duration_ms: Elapsed time in milliseconds.
        **extra: Additional key-value pairs for context.
    """
    logger.info(
        "operation_completed",
        operation=operation,
        duration_ms=round(duration_ms, 2),
        **extra,
    )


def timed(operation: str | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that logs execution time of a callable.

    Args:
        operation: Optional override for the operation name. Defaults to
            the qualified name of the wrapped function.

    Returns:
        A decorator that wraps the target function with timing instrumentation.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        op_name = operation or func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000
                log_execution_time(op_name, elapsed_ms)

        return wrapper

    return decorator
