"""Explicit local qualification failures, separate from provider execution outcomes."""


class ControlDecisionUnavailable(RuntimeError):
    """An original candidate has no current terminal qualification and was not submitted."""


class ResultBindingRetired(RuntimeError):
    """The original Run result binding has completed its drain and no longer admits evidence."""


class InvocationAdmissionSealed(RuntimeError):
    """Control revoked an unentered invocation; no provider has been called."""


class InvocationInputPending(RuntimeError):
    """An original confirmed Action awaits incoming facts before its first provider enters."""


class ResourceUseSealed(RuntimeError):
    """The named actual resources have entered closure and cannot admit another user."""

    def __init__(self, resource_ids: tuple[str, ...]) -> None:
        self.resource_ids = resource_ids
        super().__init__("Resource use is sealed.")
