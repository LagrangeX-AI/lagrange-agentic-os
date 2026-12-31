"""Public extension resource ownership and cleanup transfer contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class ExtensionResourceOwner:
    """Explicit Runtime or Run identity that owns an accepted resource."""

    kind: Literal["runtime", "run"]
    owner_id: str

    def __post_init__(self) -> None:
        if self.kind not in {"runtime", "run"}:
            raise ValueError("ExtensionResourceOwner.kind must be runtime or run.")
        if not isinstance(self.owner_id, str) or not self.owner_id.strip():
            raise ValueError("ExtensionResourceOwner.owner_id must be non-empty.")


class ResourceCleanup(Protocol):
    """Close one actual resource within the caller's remaining I/O budget."""

    def __call__(self, *, timeout_s: float) -> None:
        """Return only when the actual cleanup call exits; timeout does not release ownership."""
        ...


class ExtensionResourceRegistrar(Protocol):
    """Transfer synchronous cleanup to the injected Runtime or Run resource owner."""

    def register(
        self,
        resource_id: str,
        close: ResourceCleanup,
        *,
        resume: ResourceCleanup | None = None,
    ) -> None:
        """Transfer responsibility only when registration succeeds.

        Never register borrowed App resources. The initial close is invoked at
        most once, outside state locks and after users exit. An optional resume
        explicitly promises safe, repeatable continuation of that same cleanup;
        it is called only after a failed attempt. Failure retains responsibility
        and errors. Registration failure leaves responsibility with the provider.
        """
        ...
