"""Run revocable jobs on reusable daemon workers without interpreter-exit joins."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack
from functools import partial
from queue import SimpleQueue
from threading import Condition, Thread, current_thread
from typing import ParamSpec, TypeVar, cast
from weakref import finalize

_P = ParamSpec("_P")
_T = TypeVar("_T")
_Job = tuple[Future[object], Callable[[], object]]


class _Workers:
    """The idle threads retain only this queue, so an unused executor can be collected."""

    def __init__(self, limit: int, name: str) -> None:
        self.limit = limit
        self.name = name
        self.changed = Condition()
        self.slots: dict[Thread, Future[object] | None] = {}
        self.queue: deque[_Job] = deque()
        self.closed = False
        self.ready: SimpleQueue[bool] = SimpleQueue()
        self.signaled = False

    def dispatch(self) -> None:
        idle = sum(job is None for job in self.slots.values())
        if len(self.queue) > idle and len(self.slots) < self.limit:
            thread = Thread(target=self._run, name=self.name, daemon=True)
            self.slots[thread] = None
            try:
                thread.start()
            except RuntimeError:
                del self.slots[thread]
                raise
        self._wake_next()

    def _wake_next(self) -> None:
        if self.queue and not self.signaled:
            self.signaled = True
            self.ready.put(True)

    def _run(self) -> None:
        thread = current_thread()
        while True:
            with self.changed:
                if thread not in self.slots:
                    return
                self.slots[thread] = None
            work_ready = self.ready.get()
            with self.changed:
                if work_ready:
                    self.signaled = False
                else:
                    # Each attached worker passes the retirement signal to the next.
                    self.closed = True
                    self.ready.put(False)
                if not self.queue:
                    if self.closed:
                        del self.slots[thread]
                        self.changed.notify_all()
                        return
                    continue
                future, action = self.queue.popleft()
                self.slots[thread] = future
                self._wake_next()
            try:
                if future.set_running_or_notify_cancel():
                    self._invoke(future, action)
            except BaseException:
                # A Future callback can terminate its worker after the job settled.
                with self.changed:
                    self.slots.pop(thread, None)
                    self.changed.notify_all()
                    self.dispatch()
                raise
            finally:
                # Do not retain a completed Runtime or provider stack in an idle thread.
                del future, action

    @staticmethod
    def _invoke(future: Future[object], action: Callable[[], object]) -> None:
        try:
            result = action()
        except BaseException as error:
            future.set_exception(error)
        else:
            future.set_result(result)


class DaemonExecutor:
    """Bound attached workers while each original native stack settles its own job."""

    def __init__(self, *, max_workers: int, thread_name_prefix: str) -> None:
        if max_workers < 1:
            raise ValueError("At least one daemon worker is required.")
        self._workers = _Workers(max_workers, thread_name_prefix)
        # GC may run while any Runtime or other executor lock is held. SimpleQueue.put
        # is reentrant and leaves all pool state transitions to an actual worker.
        finalize(self, self._workers.ready.put, False)

    def submit(
        self, action: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> Future[_T]:
        """Admit a job and return its exact completion."""
        future: Future[_T] = Future()
        self.schedule(future, partial(action, *args, **kwargs))
        return future

    def schedule(self, future: Future[_T], action: Callable[[], _T]) -> None:
        """Admit a completion already reserved by the original local owner."""
        job = cast(Future[object], future), action
        pool = self._workers
        with pool.changed:
            if pool.closed:
                raise RuntimeError("Software executor admission has closed.")
            if future.cancelled():
                return
            pool.queue.append(job)
            try:
                pool.dispatch()
            except RuntimeError:
                pool.queue.remove(job)
                raise

    def detach_thread(self, thread: Thread, release_workers: ExitStack) -> None:
        """Capture the current job so a deferred release cannot detach its successor."""
        with self._workers.changed:
            future = self._workers.slots.get(thread)
            if future is not None:
                release_workers.callback(self.detach, future)

    def detach(self, future: Future[object]) -> None:
        """Cancel unstarted work or give up only the slot running the original future."""
        future.cancel()
        pool = self._workers
        with pool.changed:
            for thread, job in pool.slots.items():
                if job is future:
                    del pool.slots[thread]
                    pool.changed.notify_all()
                    pool.dispatch()
                    return
            for queued in pool.queue:
                if queued[0] is future:
                    pool.queue.remove(queued)
                    pool.changed.notify_all()
                    return

    def shutdown(
        self, *, wait: bool, cancel_futures: bool = False, timeout_s: float | None = None
    ) -> None:
        """Seal admission, optionally cancel queued jobs and await only attached workers."""
        pool = self._workers
        with pool.changed:
            if not pool.closed:
                pool.closed = True
                pool.ready.put(False)
            queued = tuple(pool.queue) if cancel_futures else ()
            if cancel_futures:
                pool.queue.clear()
        for future, _ in queued:
            future.cancel()
        if wait:
            with pool.changed:
                pool.changed.wait_for(lambda: not pool.slots, timeout=timeout_s)
