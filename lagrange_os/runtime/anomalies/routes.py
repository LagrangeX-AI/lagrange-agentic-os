"""Read original affected identities from canonical anomaly routing facts."""

from collections.abc import Mapping

from lagrange_os.harness.session.facts import RunFactSlice


def affected_operation_bindings(
    facts: tuple[RunFactSlice, ...],
) -> tuple[tuple[str, str, str, int], ...]:
    """Read only the original actual executions fixed before anomaly Stop side effects."""
    bindings = []
    for fact in facts:
        routes = fact.header.metadata.get("anomaly_routes", {})
        if not isinstance(routes, Mapping):
            raise TypeError("Canonical anomaly routes must be a mapping.")
        for report in fact.header.recovery_anomalies:
            route = routes.get(report.anomaly_id, {})
            if not isinstance(route, Mapping):
                raise TypeError("Canonical anomaly route must be a mapping.")
            originals = route.get("affected_operations", ())
            if not isinstance(originals, (tuple, list)):
                raise TypeError("Original anomaly executions must be a sequence.")
            for original in originals:
                if not isinstance(original, Mapping):
                    raise TypeError("Original anomaly execution must be a mapping.")
                run_id, operation_id = original.get("run_id"), original.get("operation_id")
                device_id, epoch = original.get("device_id"), original.get("dispatch_epoch")
                if (
                    not all(
                        isinstance(value, str) and value
                        for value in (run_id, operation_id, device_id)
                    )
                    or type(epoch) is not int
                    or epoch < 1
                ):
                    raise ValueError("Original anomaly execution identity is invalid.")
                assert (
                    isinstance(run_id, str)
                    and isinstance(operation_id, str)
                    and isinstance(device_id, str)
                )
                bindings.append((run_id, operation_id, device_id, epoch))
    return tuple(dict.fromkeys(bindings))


def affected_branch_run_ids(facts: tuple[RunFactSlice, ...]) -> tuple[str, ...]:
    """A closed reason does not undo an original branch interruption."""
    branches: list[str] = []
    for fact in facts:
        routes = fact.header.metadata.get("anomaly_routes", {})
        if not isinstance(routes, Mapping):
            raise TypeError("Canonical anomaly routes must be a mapping.")
        for report in fact.header.recovery_anomalies:
            route = routes.get(report.anomaly_id, {})
            if not isinstance(route, Mapping):
                raise TypeError("Canonical anomaly route must be a mapping.")
            originals = route.get("affected_run_ids", ())
            if not isinstance(originals, (tuple, list)) or not all(
                isinstance(value, str) and value for value in originals
            ):
                raise TypeError("Original affected branches must be Run identities.")
            branches.extend(originals)
    return tuple(dict.fromkeys(branches))
