"""Bounded governance failure evidence without provider messages, locals or absolute paths."""

from collections import deque
from concurrent.futures import TimeoutError as FutureTimeoutError
from itertools import islice
from pathlib import Path
from traceback import walk_tb
from types import TracebackType
from typing import cast

from lagrange_os.common.errors import StructuredError

_OS_SOURCE = Path(__file__).parents[3]
_KNOWN_EXCEPTION_TYPES = frozenset(
    [
        ("builtins", name)
        for name in (
            "TimeoutError",
            "RuntimeError",
            "ValueError",
            "TypeError",
            "KeyError",
            "AssertionError",
            "BufferError",
            "OSError",
            "ConnectionError",
            "PermissionError",
            "MemoryError",
        )
    ]
    + [
        ("lagrange_os.runtime.control.errors", name)
        for name in (
            "InvocationAdmissionSealed",
            "InvocationInputPending",
            "ResourceUseSealed",
            "ControlDecisionUnavailable",
            "ResultBindingRetired",
        )
    ]
    + [
        ("lagrange_os.harness.session.state_port", name)
        for name in (
            "RunEvidencePending",
            "RunDispatchPending",
            "RunRevisionConflict",
        )
    ]
    + [("concurrent.futures._base", "TimeoutError")]
)


def governance_failure(error: Exception) -> StructuredError:
    """Retain controlled types and OS stack/cause locations for a failed review.

    Only TimeoutError denotes timeout. Unknown provider exception types are redacted;
    exception messages, source lines, locals and provider paths are never retained.
    Evidence is diagnostic and conveys no execution or stopping proof.
    """
    timeout = issubclass(type(error), (TimeoutError, FutureTimeoutError))
    chain: list[dict[str, object]] = []
    current: BaseException | None = error
    seen: set[int] = set()
    relation = "raised"
    while current is not None and id(current) not in seen and len(chain) < 4:
        seen.add(id(current))
        chain.append(
            {
                "relation": relation,
                "exception_type": _exception_type(current),
                "stack": _os_stack(current),
            }
        )
        cause = cast(BaseException | None, BaseException.__dict__["__cause__"].__get__(current))
        if cause is not None:
            current, relation = cause, "cause"
        elif not BaseException.__dict__["__suppress_context__"].__get__(current):
            current = cast(
                BaseException | None, BaseException.__dict__["__context__"].__get__(current)
            )
            relation = "context"
        else:
            current = None
    return StructuredError(
        "guardrail.call_timeout" if timeout else "guardrail.exception",
        "Governance call budget exhausted." if timeout else "Governance provider failed.",
        source="harness.kernel",
        details={
            "stage": "guardrail_review",
            "exception_type": _exception_type(error),
            "exception_chain": chain,
        },
    )


def _exception_type(error: BaseException) -> str:
    exception_class = type(error)
    module = type.__dict__["__module__"].__get__(exception_class)
    name = type.__dict__["__name__"].__get__(exception_class)
    if type(module) is not str or type(name) is not str:
        return "ExternalException"
    return name if (module, name) in _KNOWN_EXCEPTION_TYPES else "ExternalException"


def _os_stack(error: BaseException) -> list[dict[str, object]]:
    frames: deque[dict[str, object]] = deque(maxlen=16)
    traceback = cast(TracebackType | None, BaseException.__dict__["__traceback__"].__get__(error))
    for frame, line in islice(walk_tb(traceback), 64):
        filename = frame.f_code.co_filename
        if type(filename) is not str:
            continue
        try:
            relative = Path(filename).relative_to(_OS_SOURCE)
        except ValueError:
            continue
        relative_file = relative.as_posix()
        if len(relative_file) > 256:
            continue
        if not all(part.isidentifier() for part in relative.with_suffix("").parts):
            continue
        function = frame.f_code.co_name
        if type(function) is not str or len(function) > 128 or not function.isidentifier():
            function = "expression"
        frames.append({"file": relative_file, "function": function, "line": line})
    return list(frames)
