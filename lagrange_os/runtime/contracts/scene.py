"""Immutable Scene and Runtime instance identity owned by one AgentRuntime.

One ``AgentRuntime`` serves exactly one Scene for its whole lifetime. The Scene
identity is supplied by trusted App composition and is never re-negotiated,
replaced or inferred from a Run. ``scene_epoch`` isolates requests, queued data
and object references across an activation of the
same ``scene_id``; it never authorizes two uncleaned controllers at once.

These are neutral OS-owned values: they carry no Hub claim, worker identity or
credential, and no lifecycle ``version``. Those stay in the App/integration
context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lagrange_os.runtime.contracts.errors import RuntimeContractError


@dataclass(frozen=True)
class RuntimeScene:
    """Fixed Scene identity of one Runtime instance.

    ``scene_id`` identifies the stable Scene; ``scene_epoch`` identifies its
    activation. Map content and provenance belong to the fixed map input, not
    this identity. Neither identity field can be swapped during this Runtime.
    """

    scene_id: str
    scene_epoch: int
    app_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise RuntimeContractError(
                "runtime.scene.invalid_scope",
                "RuntimeScene.scene_id must be a non-empty string.",
            )
        if not isinstance(self.scene_epoch, int) or isinstance(self.scene_epoch, bool):
            raise RuntimeContractError(
                "runtime.scene.invalid_scope",
                "RuntimeScene.scene_epoch must be an integer.",
            )
        if self.scene_epoch <= 0:
            raise RuntimeContractError(
                "runtime.scene.invalid_scope",
                "RuntimeScene.scene_epoch must be a positive integer.",
            )
        if self.app_id is not None and (
            not isinstance(self.app_id, str)
            or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", self.app_id)
        ):
            raise RuntimeContractError(
                "runtime.scene.invalid_scope", "RuntimeScene.app_id must be a public App ID."
            )

    def matches(self, scene_id: str | None, scene_epoch: int | None) -> bool:
        """Return whether a raw intake identity addresses this exact Runtime."""

        return scene_id == self.scene_id and scene_epoch == self.scene_epoch


@dataclass(frozen=True)
class RuntimeServiceContext:
    """Fixed identity handed to selected Runtime provider factories.

    The factory runs before any device is created, so this context cannot carry
    the local device catalogue. Adapters own Hub protocol and provenance checks;
    the local static catalogue is merged on the Runtime side.
    """

    scene_scope: RuntimeScene
    runtime_instance_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.scene_scope, RuntimeScene):
            raise RuntimeContractError(
                "runtime.scene.invalid_scope",
                "RuntimeServiceContext.scene_scope must be a RuntimeScene.",
            )
        if not isinstance(self.runtime_instance_id, str) or not self.runtime_instance_id.strip():
            raise RuntimeContractError(
                "runtime.scene.invalid_scope",
                "RuntimeServiceContext.runtime_instance_id must be a non-empty string.",
            )
