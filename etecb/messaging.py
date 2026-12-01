"""A remote cache can be updated only by a report that has arrived."""

from dataclasses import dataclass
from ._validation import identifier, integer, number


@dataclass(frozen=True)
class StateReport:
    node_id: str
    sequence: int
    generated_round: int
    battery_j: float
    capacity_j: float
    cumulative_bill_j: float
    known_epoch: int = -1

    def __post_init__(self):
        identifier("node_id", self.node_id)
        integer("sequence", self.sequence)
        integer("generated_round", self.generated_round)
        number("capacity_j", self.capacity_j, positive=True)
        number("battery_j", self.battery_j)
        number("cumulative_bill_j", self.cumulative_bill_j)
        if isinstance(self.known_epoch, bool) or not isinstance(self.known_epoch, int):
            raise ValueError("known_epoch must be int")
        if self.battery_j > self.capacity_j:
            raise ValueError("reported battery exceeds capacity")


@dataclass(frozen=True)
class CachedState:
    report: StateReport
    received_round: int

    def battery_interval(self, now: int, *, max_harvest_j: float, max_consumption_j: float):
        integer("now", now)
        if now < self.received_round:
            raise ValueError("cannot use a report before its arrival")
        # Reports can be generated before other actions in the same round.
        # Cover the remaining partial round instead of assuming an exact end state.
        elapsed = now - self.report.generated_round + 1
        lower = max(0.0, self.report.battery_j - elapsed * number("max_consumption_j", max_consumption_j))
        upper = min(self.report.capacity_j,
                    self.report.battery_j + elapsed * number("max_harvest_j", max_harvest_j))
        return lower, upper


class RemoteStateCache:
    def __init__(self):
        self._states: dict[str, CachedState] = {}
        self._clock = 0

    def receive(self, report: StateReport, arrived_round: int) -> bool:
        integer("arrived_round", arrived_round)
        if arrived_round < max(self._clock, report.generated_round):
            raise ValueError("delivery must be causal and time must not go backwards")
        self._clock = arrived_round
        previous = self._states.get(report.node_id)
        if previous:
            old = previous.report
            if report.sequence <= old.sequence:
                return False
            if (report.generated_round < old.generated_round
                    or report.cumulative_bill_j < old.cumulative_bill_j
                    or report.capacity_j != old.capacity_j):
                raise ValueError("new report has inconsistent time, counter, or capacity")
        self._states[report.node_id] = CachedState(report, arrived_round)
        return True

    def get(self, node_id: str, now: int) -> CachedState | None:
        integer("now", now)
        if now < self._clock:
            raise ValueError("cannot query historical state from this online cache")
        self._clock = now
        return self._states.get(node_id)
