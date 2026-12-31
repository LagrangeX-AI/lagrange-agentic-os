"""Contain deployment-supplied calls across Runtime construction and execution.

Whether a message may leave this process is decided by *where the call came
from*, not by the type of exception it raised. ``RuntimeContractError`` is a
public export, so a factory, provider or adapter can raise one and have its
text treated as OS-authored: credentials, connection strings and private
configuration then travel to whoever settles the creation.

So every third-party call is contained at its boundary and re-raised as an
OS-owned failure carrying a stable code and the original exception type. The
original exception chain is suppressed rather than logged, because a structured
log can be shipped off the node just as a returned error can.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from lagrange_os.runtime.storage.contracts import StorageError

ExternalCallCode = str

# One neutral sentence per boundary. The code identifies which input to fix; the
# text never describes what the third party actually said.
_MESSAGES: dict[ExternalCallCode, str] = {
    "runtime.delegate.criteria_failed": "A SubAgent provider failed to supply child criteria.",
    "runtime.registration.child_failed": "Child registration confirmation is unavailable.",
    "runtime.device.provider_create_failed": "A device_integration provider failed to create.",
    "runtime.extension.provider_create_failed": "An extension provider failed to create.",
    "runtime.extension.child_create_failed": "A SubAgent provider failed to create its child loop.",
}


class ExternalCallFailed(Exception):
    """A deployment-supplied call failed; its text is never exported or logged."""

    def __init__(self, code: ExternalCallCode, origin: BaseException) -> None:
        super().__init__(code)
        self.code = code
        self.origin_type = type(origin).__name__
        self.retryable = isinstance(origin, StorageError) and origin.code in (
            "storage_timeout",
            "backend_unavailable",
        )

    @property
    def neutral_message(self) -> str:
        """Return the OS-authored description of this boundary failure."""

        return _MESSAGES.get(self.code, "A deployment-supplied call failed.")


@contextmanager
def external_call(code: ExternalCallCode) -> Iterator[None]:
    """Run one deployment-supplied call, converting any failure it raises.

    ``BaseException`` is deliberately not caught: a cancellation or a process
    level failure is not a configuration fault and must not be repackaged as a
    settled creation attempt.
    """

    if code not in _MESSAGES:
        raise ValueError(f"Unknown external call boundary: {code}")
    try:
        yield
    except Exception as exc:
        # Provider-raised ExternalCallFailed is untrusted too. Suppress its chain
        # so callers can log a standard traceback without exporting vendor text.
        raise ExternalCallFailed(code, exc) from None
