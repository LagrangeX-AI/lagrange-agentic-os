"""Bound hook calls while retaining the Runtime's plugin resources until actual exit."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeout
from threading import BoundedSemaphore
from time import monotonic
from typing import TYPE_CHECKING, TypeVar

from lagrange_os.common.bounded_call import bounded_call, current_call_deadline

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_Result = TypeVar("_Result")


class HookCallbackTimeoutError(Exception):
    """The hook call exhausted its budget. A late return cannot authorize execution."""


class HookCallbacks:
    """Track in-process plugin calls against the selected Runtime's resources and capacity."""

    def __init__(self, runtime: AgentRuntime) -> None:
        self.runtime = runtime
        self.slots = BoundedSemaphore(runtime._scene_profile.max_control_calls)

    def call(
        self,
        key: str,
        callback: Callable[[], _Result],
        *,
        after_exit: Callable[[], None] | None = None,
    ) -> _Result:
        """Stop waiting at the Profile limit; release the plugin only upon actual return."""
        deadline = monotonic() + self.runtime._scene_profile.call_timeout_s
        inherited = current_call_deadline()
        if inherited is not None:
            deadline = min(deadline, inherited)
        if not self.slots.acquire(timeout=max(0.0, deadline - monotonic())):
            if after_exit is not None:
                after_exit()
            raise HookCallbackTimeoutError("No hook callback slot became available in time.")
        entered = False

        def release() -> None:
            try:
                if after_exit is not None:
                    after_exit()
            finally:
                self.slots.release()

        def invoke() -> tuple[_Result] | Exception:
            nonlocal entered
            entered = True
            try:
                return self._invoke_with_resources(key, callback)
            finally:
                release()
                self.runtime._notify_resource_settled()

        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise HookCallbackTimeoutError("Hook callback budget expired before invocation.")
            result = bounded_call(invoke, remaining, name="lagrange-hook")
        except FutureTimeout as error:
            raise HookCallbackTimeoutError("Hook callback exceeded its call budget.") from error
        except BaseException:
            if not entered:
                release()  # The callback thread could not be started.
            raise
        if isinstance(result, Exception):
            raise result
        return result[0]

    def _invoke_with_resources(
        self, key: str, callback: Callable[[], _Result]
    ) -> tuple[_Result] | Exception:
        runtime = self.runtime
        resources = runtime._control.resources
        try:
            ids = runtime._extension_resources.resource_ids(runtime._runtime_resource_owner, key)
            ticket = resources.acquire_resources((runtime._storage_resource_id, *ids))
            try:
                return (callback(),)
            finally:
                resources.release_resources(ticket)
        except Exception as failure:
            # A provider-raised timeout is distinct from our caller's deadline.
            return failure
