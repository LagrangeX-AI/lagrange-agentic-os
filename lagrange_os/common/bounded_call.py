"""Bound caller waiting while preserving the actual provider stack until return."""

from collections.abc import Callable
from concurrent.futures import Future
from contextvars import ContextVar, copy_context
from threading import Thread, get_ident
from time import monotonic
from typing import TypeVar

_T = TypeVar("_T")
_CALL_DEADLINE: ContextVar[tuple[float, int] | None] = ContextVar("call_deadline", default=None)


def current_call_deadline() -> float | None:
    """Read the actual caller's fixed monotonic budget; this grants no execution authority."""
    original = _CALL_DEADLINE.get()
    return original[0] if original is not None and original[1] == get_ident() else None


def bounded_call(call: Callable[[], _T], timeout_s: float, *, name: str) -> _T:
    """Call once with captured diagnostics; timeout never claims the worker stopped.

    The supplied call must own its real invocation/drain lease. A timeout does
    not cancel that lease or dispatch a replacement. Daemon threads keep a broken
    third-party call from holding process exit hostage; Runtime retains cleanup.
    """
    completion: Future[_T] = Future()
    deadline = monotonic() + timeout_s
    inherited = current_call_deadline()
    if inherited is not None:
        deadline = min(deadline, inherited)

    def invoke() -> None:
        _CALL_DEADLINE.set((deadline, get_ident()))
        try:
            completion.set_result(call())
        except BaseException as error:
            completion.set_exception(error)

    context = copy_context()
    Thread(target=context.run, args=(invoke,), name=name, daemon=True).start()
    return completion.result(max(0.0, deadline - monotonic()))
