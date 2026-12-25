"""A small retry decorator with exponential backoff, used for LLM and CRM calls."""
from __future__ import annotations

import functools
import time
from typing import Callable, TypeVar

T = TypeVar("T")


def retry(attempts: int = 3, base_delay: float = 0.5, exceptions: tuple[type[Exception], ...] = (Exception,)):
    """Retry a call up to `attempts` times, waiting base_delay, 2x, 4x ... between tries.

    The last error is re-raised, so the caller can fall back to something else.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == attempts:
                        raise
                    time.sleep(base_delay * 2 ** (attempt - 1))
            raise AssertionError("unreachable")
        return wrapper
    return decorator
