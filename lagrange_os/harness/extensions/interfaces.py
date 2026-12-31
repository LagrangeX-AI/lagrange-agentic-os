"""Extension provider interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, runtime_checkable

from lagrange_os.extensions.interfaces import ExtensionResourceRegistrar
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.session.run import RunResult


class ProposalFeedbackReader(Protocol):
    """Read isolated proposal dispositions for the injected Run only."""

    def acknowledge_inputs(self, message_ids: tuple[str, ...]) -> None:
        """Confirm input consumption after the loop's durable checkpoint."""
        ...

    def read_result(self) -> RunResult | None:
        """Return the Run's committed terminal result, if available."""
        ...

    def list_records(self) -> tuple[ProposalRecord, ...]:
        """Return committed records, including the final call without another next."""
        ...


@dataclass(frozen=True)
class ExtensionDeps:
    """Runtime-selected config passed to extension factories.

    Runtime resolves the fixed Profile and freezes the selected provider's
    `ExtensionManifest.default_config` before `create(...)`. Run factories receive their Run
    identity, resource registrar and scoped Proposal feedback reader.
    """

    config: Mapping[str, object]
    resources: ExtensionResourceRegistrar | None = None
    run_id: str | None = None
    proposal_feedback: ProposalFeedbackReader | None = None


@runtime_checkable
class ExtensionProvider(Protocol):
    """Provider factory registered in the extension catalog.

    The returned instance type depends on `ExtensionManifest.type`; Runtime
    composition validates the type-specific methods and attributes before the
    object can enter Harness components.
    """

    def create(self, deps: ExtensionDeps) -> object: ...
