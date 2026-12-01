"""Service debt, lagged bill reference and source-only spending allowance."""

from dataclasses import dataclass
import math
from ._validation import integer, number


class ServiceDebt:
    def __init__(self, target_ratio: float, initial: float = 0.0,
                 decay: float = 0.0, max_debt: float | None = None):
        self.target_ratio = number("target_ratio", target_ratio)
        if self.target_ratio > 1:
            raise ValueError("target_ratio must be in [0, 1]")
        self.decay = number("decay", decay)
        if self.decay > 1:
            raise ValueError("decay must be in [0, 1]")
        self.max_debt = number("max_debt", max_debt, positive=True) if max_debt is not None else None
        self.value = number("initial", initial)
        if self.max_debt is not None and self.value > self.max_debt:
            self.value = self.max_debt
        self.offered = 0
        self.delivered = 0

    def update(self, offered: int, delivered: int, *, allow_async: bool = False) -> float:
        integer("offered", offered)
        integer("delivered", delivered)
        if allow_async:
            if self.delivered + delivered > self.offered + offered:
                raise ValueError("cumulative deliveries cannot exceed cumulative offered tasks")
        elif delivered > offered:
            raise ValueError("fresh-task deliveries cannot exceed offered tasks")
        nxt = max(0.0, (1.0 - self.decay) * self.value + self.target_ratio * offered - delivered)
        if self.max_debt is not None and nxt > self.max_debt:
            nxt = self.max_debt
        self.value = nxt
        self.offered += offered
        self.delivered += delivered
        return self.value


class BillReference:
    def __init__(self, gain: float = 0.3, initial_j: float = 0.001):
        self.gain = number("gain", gain, positive=True)
        if self.gain > 1:
            raise ValueError("gain must not exceed one")
        self.value_j = number("initial_j", initial_j, positive=True)

    def update(self, completed_bills_j: list[float]) -> float:
        bills = [number("completed bill", x) for x in completed_bills_j]
        positive = [x for x in bills if x > 0]
        if positive:
            mean = math.fsum(positive) / len(positive)
            self.value_j = (1 - self.gain) * self.value_j + self.gain * mean
        return self.value_j

    def quota(self, *, battery_j: float, capacity_j: float,
              role_gain: float = 1.0, share: float = 2.2) -> float:
        capacity_j = number("capacity_j", capacity_j, positive=True)
        battery_j = number("battery_j", battery_j)
        if battery_j > capacity_j:
            raise ValueError("battery exceeds capacity")
        role_gain = number("role_gain", role_gain, positive=True)
        share = number("share", share, positive=True)
        gain = min(5.0, max(0.1, (0.5 + battery_j / capacity_j) * role_gain))
        return self.value_j * share * gain


@dataclass
class SourceCredit:
    epoch: int
    valid_from: int
    expires_round: int
    quota_j: float
    spent_j: float = 0.0

    def __post_init__(self):
        for name in ("epoch", "valid_from", "expires_round"):
            integer(name, getattr(self, name))
        number("quota_j", self.quota_j)
        number("spent_j", self.spent_j)
        if self.expires_round <= self.valid_from or self.spent_j > self.quota_j:
            raise ValueError("invalid credit window or spending")

    def allows(self, cost_j: float, now: int) -> bool:
        integer("now", now)
        cost_j = number("cost_j", cost_j)
        return self.valid_from <= now < self.expires_round and cost_j <= self.quota_j - self.spent_j

    def consume(self, cost_j: float, now: int) -> bool:
        if not self.allows(cost_j, now):
            return False
        self.spent_j += cost_j
        return True
