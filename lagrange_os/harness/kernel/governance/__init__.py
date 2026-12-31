"""Admission and Guardrail policy review, between a proposal and its execution.

This package owns the `admission / governance` step of the governed chain: it
validates what a proposal structurally is, runs the policy chain over it, and
carries any human approval the policies demand. It never dispatches a decision;
`lagrange_os.harness.kernel.execution` owns that.
"""

from lagrange_os.harness.kernel.governance.engine import EscalationResolution, GuardrailEngine

__all__ = ["EscalationResolution", "GuardrailEngine"]
