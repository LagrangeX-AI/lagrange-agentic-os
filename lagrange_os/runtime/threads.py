"""Start a Runtime-owned thread as one committed state transition.

``Thread.start()` can fail - the OS refuses a new thread under load or under an
rlimit - and every site that starts one first records a handle or a reservation
so that other threads can find it. Between those two steps the recorded state
claims an owner that does not exist: a join waits for a thread that will never
run, a reservation blocks a retry that would have succeeded, and a lifecycle
that reads either one never converges.

Registering and starting are therefore one transition with an explicit failure
commit. The caller supplies how to register the handle and how to settle when
the start is refused; nothing here decides what that settlement should be,
because the right terminal state differs per site.
"""

from __future__ import annotations

from collections.abc import Callable
from threading import Thread


def start_tracked_thread(
    *,
    target: Callable[[], None],
    name: str,
    register: Callable[[Thread], None],
    on_start_failed: Callable[[BaseException], None],
    daemon: bool = False,
) -> bool:
    """Register and start one thread, committing a failure if it cannot run.

    Returns whether the thread is running. ``register`` is called before the
    start because a concurrent reader must not observe a gap where the work is
    claimed but unfindable; ``on_start_failed`` therefore has to undo whatever
    ``register`` published.

    ``BaseException`` is caught only to retract the registration - the state has
    to come back whatever the cause. A ``KeyboardInterrupt`` or ``SystemExit``
    is then re-raised: it is the process ending, not a thread the OS refused,
    and reporting it as an ordinary start failure would let a Runtime carry on
    settling against an interpreter that is shutting down.
    """

    thread = Thread(target=target, name=name, daemon=daemon)
    register(thread)
    try:
        thread.start()
    except BaseException as exc:  # noqa: BLE001 - retract, then re-raise if fatal.
        on_start_failed(exc)
        if not isinstance(exc, Exception):
            raise
        return False
    return True
