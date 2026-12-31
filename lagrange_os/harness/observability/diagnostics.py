"""Best-effort traces and lifecycle logs through host-provided diagnostics."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.metadata import version
from logging import Logger
from threading import RLock
from time import monotonic_ns, time_ns

from opentelemetry import baggage
from opentelemetry.context import Context
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import (
    INVALID_SPAN,
    NoOpTracerProvider,
    Span,
    get_current_span,
    set_span_in_context,
    use_span,
)
from runtime_trace import (
    HUB_ROOT_RUN_ID,
    HUB_RUN_ID,
    OS_ROOT_RUN_ID,
    OS_RUN_ID,
    RUNTIME_ACTION_ID,
    RUNTIME_APP_ID,
    RUNTIME_DEVICE_ID,
    RUNTIME_OPERATION_ID,
    RUNTIME_SCENE_EPOCH,
    RUNTIME_SCENE_ID,
    attach,
    capture,
    detach,
    get_tracer,
    links,
)

_IDENTITY_KEYS = {
    "operation_id": RUNTIME_OPERATION_ID,
    "action_id": RUNTIME_ACTION_ID,
    "device_id": RUNTIME_DEVICE_ID,
}
_REFERENCE_KEYS = frozenset(
    {
        "snapshot_id",
        "iteration_id",
        "group_id",
        "decision_index",
        "input_revision",
        "control_generation",
        "dispatch_epoch",
        "status",
        "state",
        "kind",
        "reason",
        "error_code",
        "exception_type",
        "sequence",
        "count",
        "stop_confirmed",
        "settlement_basis",
        "outcome",
        "fenced",
        "anomaly_id",
        "cycle_id",
        "version",
        "criterion_id",
        "stage",
        "call_id",
        "child_run_id",
        "commit_id",
        "wake_token",
        "wake_due_at",
    }
)
_LOG_EVENTS = frozenset(
    {
        "run_started",
        "run_succeeded",
        "run_failed",
        "run_cancelled",
        "operation_started",
        "operation_succeeded",
        "operation_failed",
        "operation_unknown",
        "operation_cancelled",
        "operation_observation_failed",
        "delegate_intake",
        "wake_delivery",
        "proposal_rejected",
        "decision_review_denied",
    }
)
_LOG_FIELDS = (
    "action_id",
    "operation_id",
    "operation_name",
    "target_id",
    "kind",
    "status",
    "state",
    "outcome",
    "stop_confirmed",
    "settlement_basis",
    "error_code",
    "stage",
    "call_id",
    "child_run_id",
    "commit_id",
    "iteration_id",
    "wake_token",
    "wake_due_at",
    "exception_type",
)


class RuntimeDiagnostics:
    """Use the host Provider, owning only the finite spans created by OS producers.

    Missing or failed diagnostics never reject business work. Run roots supply
    ancestry; events outside an active producer scope use their own short span,
    so a long Run does not defer export until its terminal transition.
    """

    def __init__(
        self,
        provider: TracerProvider | None = None,
        *,
        event_logger: Logger | None = None,
        app_id: str | None = None,
    ) -> None:
        self._lock = RLock()
        self._runs: dict[str, tuple[Span, dict[str, str | int]]] = {}
        self._closed = False
        self._failures = 0
        self._event_logger = event_logger
        self._app_attributes: dict[str, str] = {RUNTIME_APP_ID: app_id} if app_id else {}
        self._tracer = None
        if provider is not None and not isinstance(provider, NoOpTracerProvider):
            try:
                self._tracer = get_tracer(provider, "lagrange_os", version("lagrange-agentic-os"))
            except Exception:  # noqa: BLE001 - SDK setup cannot reject Runtime creation.
                self._failures += 1

    def register(
        self,
        run_id: str,
        *,
        root_run_id: str,
        scene_id: str,
        scene_epoch: int,
        external_run_id: str | None = None,
        external_root_run_id: str | None = None,
    ) -> None:
        """Start one OS Run root using only identities accepted by Runtime."""
        if self._tracer is None and self._event_logger is None:
            return
        attributes: dict[str, str | int] = {
            **self._app_attributes,
            OS_RUN_ID: run_id,
            OS_ROOT_RUN_ID: root_run_id,
            RUNTIME_SCENE_ID: scene_id,
            RUNTIME_SCENE_EPOCH: scene_epoch,
        }
        if external_run_id is not None:
            attributes[HUB_RUN_ID] = external_run_id
        if external_root_run_id is not None:
            attributes[HUB_ROOT_RUN_ID] = external_root_run_id
        try:
            with self._lock:
                if self._closed or run_id in self._runs:
                    return
                self._runs[run_id] = (
                    self._tracer.start_span("runtime.run", attributes=attributes)
                    if self._tracer is not None
                    else INVALID_SPAN,
                    attributes,
                )
        except Exception:  # noqa: BLE001 - diagnostics are never Run admission evidence.
            self._failures += 1

    def bind_external(self, run_id: str, external_run_id: str) -> None:
        """Enrich an existing diagnostic span without reopening a retired Run."""
        try:
            with self._lock:
                registered = self._runs.get(run_id)
                if registered is None or self._closed:
                    return
                span, attributes = registered
                attributes[HUB_RUN_ID] = external_run_id
                span.set_attribute(HUB_RUN_ID, external_run_id)
        except Exception:  # noqa: BLE001 - diagnostic failures cannot affect delivery.
            self._failures += 1

    def external_run_attributes(self, run_id: str) -> dict[str, str | int]:
        """Return the registered external identities for this Run's diagnostic carrier."""
        with self._lock:
            registered = self._runs.get(run_id)
        if registered is None:
            return {}
        attributes = registered[1]
        return {key: attributes[key] for key in (HUB_RUN_ID, HUB_ROOT_RUN_ID) if key in attributes}

    @contextmanager
    def stage(
        self,
        run_id: str | None,
        name: str,
        attributes: Mapping[str, object] | None = None,
    ) -> Iterator[Span]:
        """Bound a producer's scope, including errors and cancellation, without swallowing them."""
        if self._tracer is None or self._closed:
            yield INVALID_SPAN
            return
        wall_start = time_ns()
        start = monotonic_ns()
        span = self._start(run_id, name, attributes, start_time=wall_start)
        with use_span(
            span, end_on_exit=False, record_exception=False, set_status_on_exception=False
        ):
            with self._lock:
                registered = self._runs.get(run_id) if run_id is not None else None
            trusted = (
                dict(registered[1])
                if registered is not None
                else {OS_RUN_ID: run_id}
                if run_id is not None
                else {}
            )
            token = None
            try:
                token = attach(capture(trusted=trusted))
            except Exception:  # noqa: BLE001 - propagation cannot reject producer work.
                self._failures += 1
            try:
                yield span
            except BaseException as error:
                self._event(span, "failed", {"exception_type": type(error).__name__})
                raise
            finally:
                if token is not None:
                    try:
                        detach(token)
                    except Exception:  # noqa: BLE001 - context cleanup preserves the original result.
                        self._failures += 1
                try:
                    span.end(end_time=wall_start + (monotonic_ns() - start))
                except Exception:  # noqa: BLE001 - export failure must preserve the business result.
                    self._failures += 1

    def _start(
        self,
        run_id: str | None,
        name: str,
        attributes: Mapping[str, object] | None,
        *,
        start_time: int,
    ) -> Span:
        if self._tracer is None or self._closed:
            return INVALID_SPAN
        try:
            with self._lock:
                registered = self._runs.get(run_id) if run_id is not None else None
            current = get_current_span()
            trusted = (
                registered[1]
                if registered is not None
                else {OS_RUN_ID: run_id}
                if run_id is not None
                else {}
            )
            # An unregistered/late message never borrows another Run's ambient context.
            context = Context()
            if registered is not None:
                root = registered[0]
                parent = (
                    current
                    if current.get_span_context().trace_id == root.get_span_context().trace_id
                    and baggage.get_baggage(OS_RUN_ID) == run_id
                    else root
                )
                context = set_span_in_context(parent)
            return self._tracer.start_span(
                name,
                start_time=start_time,
                context=context,
                attributes={**self._attributes(attributes), **self._app_attributes, **trusted},
                links=links([capture()])
                if registered is None
                and run_id is not None
                and baggage.get_baggage(OS_RUN_ID) == run_id
                else (),
            )
        except Exception:  # noqa: BLE001 - malformed diagnostic attributes are isolated.
            self._failures += 1
            return INVALID_SPAN

    def delegate_stage(
        self,
        parent_run_id: str,
        action_id: str,
        child_run_id: str,
        stage: str,
        status: str,
        *,
        call_id: str | None = None,
        commit_id: str | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Correlate the original delegation across intake, storage and external registration."""
        self.emit(
            parent_run_id,
            "delegate_intake",
            {
                "action_id": action_id,
                "child_run_id": child_run_id,
                "operation_id": child_run_id,
                "stage": stage,
                "status": status,
                "call_id": call_id,
                "commit_id": commit_id,
                "exception_type": type(error).__name__ if error is not None else None,
            },
        )

    def emit(
        self, run_id: str, event_type: str, payload: Mapping[str, object] | None = None
    ) -> None:
        """Write a bounded diagnostic fragment, never returning authoritative facts."""
        if self._tracer is None:
            if self._event_logger is None or event_type not in _LOG_EVENTS:
                return
            with self._lock:
                registered = self._runs.get(run_id)
            if registered is not None:
                self._log(INVALID_SPAN, event_type, registered[1], payload or {})
            return
        with self._lock:
            registered = self._runs.get(run_id)
        current = get_current_span()
        current_id = current.get_span_context()
        root_id = (registered[0] if registered is not None else INVALID_SPAN).get_span_context()
        attributes = self._attributes(payload)
        if (
            registered is not None
            and current_id.is_valid
            and current_id.trace_id == root_id.trace_id
            and current_id.span_id != root_id.span_id
            and baggage.get_baggage(OS_RUN_ID) == run_id
        ):
            self._event(current, event_type, attributes)
            self._log(current, event_type, registered[1], payload or {})
            return
        with self.stage(run_id, event_type, payload) as span:
            self._event(span, event_type, attributes)
            if registered is not None:
                self._log(span, event_type, registered[1], payload or {})

    def _log(
        self,
        span: Span,
        event_type: str,
        identity: Mapping[str, str | int],
        payload: Mapping[str, object],
    ) -> None:
        if self._event_logger is None or event_type not in _LOG_EVENTS:
            return
        try:
            span_id = span.get_span_context()
            extra = {
                "run_id": identity.get(HUB_RUN_ID),
                "action_id": payload.get("action_id"),
                "trace_id": f"{span_id.trace_id:032x}" if span_id.is_valid else None,
            }
            if RUNTIME_APP_ID in identity:
                extra["app_id"] = identity[RUNTIME_APP_ID]
            details = " ".join(
                f"{key}={payload[key]}" for key in _LOG_FIELDS if payload.get(key) is not None
            )
            self._event_logger.info(
                "os.%s os_run_id=%s scene_epoch=%s%s",
                event_type,
                identity[OS_RUN_ID],
                identity[RUNTIME_SCENE_EPOCH],
                f" {details}" if details else "",
                extra=extra,
            )
        except Exception:  # noqa: BLE001 - committed facts remain authoritative.
            self._failures += 1

    def _event(
        self, span: Span, name: str, attributes: Mapping[str, str | int | bool | float]
    ) -> None:
        try:
            span.add_event(name, attributes=attributes)
        except Exception:  # noqa: BLE001 - invalid diagnostics cannot reject business work.
            self._failures += 1

    @staticmethod
    def _attributes(payload: Mapping[str, object] | None) -> dict[str, str | int | bool | float]:
        result = {
            _IDENTITY_KEYS.get(key, key): value
            for key, value in (payload or {}).items()
            if (key in _REFERENCE_KEYS or key in _IDENTITY_KEYS)
            and isinstance(value, (str, int, bool, float))
        }
        for field in ("error", "observation_error"):
            error = (payload or {}).get(field)
            if isinstance(error, Mapping) and isinstance(error.get("code"), str):
                result[f"{field}_code"] = error["code"]
        return result

    def finish(self, run_id: str) -> None:
        """End the original root once; retain no per-Run diagnostic history."""
        with self._lock:
            registered = self._runs.pop(run_id, None)
        if registered is not None:
            try:
                registered[0].end()
            except Exception:  # noqa: BLE001 - terminal business state is already authoritative.
                self._failures += 1

    def close(self) -> None:
        """End OS spans only; the host owns Provider flush and bounded shutdown."""
        with self._lock:
            self._closed = True
            runs = tuple(self._runs)
        for run_id in runs:
            self.finish(run_id)
