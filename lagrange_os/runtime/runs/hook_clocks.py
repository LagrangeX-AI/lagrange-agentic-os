"""Project in-memory hook clock transitions to owned timers and original Root credits."""

from __future__ import annotations

from threading import Timer
from time import monotonic
from typing import TYPE_CHECKING

from lagrange_os.common.time import now, parse_iso
from lagrange_os.harness.session.state_port import RunEvidencePending, RunRevisionConflict

if TYPE_CHECKING:
    from lagrange_os.runtime.runs.hooks import RuntimeHooks


class HookClockProjection:
    """Serialize a single absolute budget publication per Root and schedule its capped thaw."""

    def __init__(self, host: RuntimeHooks) -> None:
        self.host = host

    def deadline(self, run_id: str, soft: str | None, hard: str | None, version: int) -> None:
        """Capture UTC deadlines on the monotonic axis outside RuntimeControl."""
        wall, sampled = now(), monotonic()

        def project(value: str | None) -> float | None:
            return (
                sampled + (parse_iso(value, "hook.deadline") - wall).total_seconds()
                if value is not None
                else None
            )

        deadlines = project(soft), project(hard)
        self.host.state.clocks.observe(run_id, soft, version, deadlines)

    def sync(self, root_id: str) -> None:
        """Transfer local decisions to one timer or owner only after releasing the lock."""
        clocks = self.host.state.clocks
        projection = clocks.project(root_id, monotonic())
        if projection is None:
            return
        if projection.timer_changed:
            self._replace_timer(root_id, projection.cap)
        if projection.credit is not None:
            self._publish(root_id, projection.credit)
        if projection.expired_soft:
            from lagrange_os.runtime.runs.wake import expire_deadline

            for expired in projection.expired_soft:
                expire_deadline(
                    self.host.runtime,
                    expired.run_id,
                    expired.due_at,
                    generation=expired.generation,
                    budget_version=expired.budget_version,
                    hard=False,
                )

    def _replace_timer(self, root_id: str, cap: float | None) -> None:
        timer = None
        if cap is not None:
            timer = Timer(max(0.0, cap - monotonic()), self._cap, args=(root_id,))
            timer.daemon = True
        old, start = self.host.state.clocks.replace_cap_timer(root_id, cap, timer)
        if old is not None:
            old.cancel()
        if timer is not None and start:
            timer.start()

    def _cap(self, root_id: str) -> None:
        self.sync(root_id)
        self.host.changed(root_id)

    def _retry(self, root_id: str, version: int) -> None:
        if self.host.state.clocks.consume_retry(root_id, version, monotonic()):
            self.sync(root_id)

    def _arm_retry_timer(self, root_id: str, version: int) -> None:
        retry = Timer(0.05, self._retry, args=(root_id, version))
        retry.daemon = True
        old, start = self.host.state.clocks.replace_retry_timer(root_id, version, retry)
        if old is not None:
            old.cancel()
        if start:
            retry.start()
        else:
            retry.cancel()

    def _publish(self, root_id: str, credit: tuple[int, float]) -> None:
        from lagrange_os.runtime.runs.hook_budget import credit_frozen_budget

        state = self.host.state
        try:
            credit_frozen_budget(
                self.host.runtime,
                root_id,
                budget_version=credit[0],
                paused_budget_total_s=credit[1],
            )
        except (RunEvidencePending, RunRevisionConflict, TimeoutError):
            state.clocks.published(root_id, confirmed=False)
            profile = self.host.runtime._scene_profile
            if state.clocks.reserve_retry(
                root_id,
                credit[0],
                monotonic(),
                limit=profile.max_control_calls,
                timeout_s=profile.call_timeout_s,
            ):
                self._arm_retry_timer(root_id, credit[0])
        except BaseException:
            state.clocks.published(root_id, confirmed=False)
            raise
        else:
            waiting, stale_retry = state.clocks.published(root_id, confirmed=True)
            if stale_retry is not None:
                stale_retry.cancel()
            self.host.changed(root_id)
            for run_id in waiting:
                local = state.owner.find_snapshot(run_id)
                if local and not local.blocked and not local.closing and local.terminal is None:
                    self.host.runtime._dispatcher._submit_followup(run_id)
