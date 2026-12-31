"""Runtime-owned binding between OS runs and provider run identities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunBinding:
    """Record the local Run tree and an optional external provider association.

    Parent/trigger causality belongs to ``RunState`` and child registration;
    this record resolves local root membership and explicit provider identity.
    An external identity is neither a permission nor an idempotency key.
    """

    run_id: str
    root_run_id: str
    external_run_id: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "run_id",
            "root_run_id",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"RunBinding.{field_name} must be non-empty.")
        if self.external_run_id is not None and (
            not isinstance(self.external_run_id, str) or not self.external_run_id.strip()
        ):
            raise ValueError("RunBinding.external_run_id must be non-empty when provided.")
