"""Restore an operation's standard diagnostic carrier around physical calls."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from runtime_trace import attach, detach, extract


@contextmanager
def operation_trace_context(carrier: Mapping[str, str]) -> Iterator[None]:
    """Keep propagation failure independent from the single physical invocation."""
    token = None
    try:
        token = attach(extract(carrier))
    except Exception:  # noqa: BLE001 - diagnostic propagation cannot reject physical work.
        pass
    try:
        yield
    finally:
        if token is not None:
            try:
                detach(token)
            except Exception:  # noqa: BLE001 - diagnostic cleanup cannot replace a result.
                pass
