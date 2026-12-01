"""Versioned relay promises, idempotent admission and one onward attempt."""

from collections import deque
from dataclasses import dataclass
from math import fsum
from ._validation import identifier, integer, number
from .energy import EnergyLedger, RadioModel


@dataclass(frozen=True)
class RelayGrant:
    grant_id: str
    relay_id: str
    source_id: str
    issued_round: int
    expires_round: int
    amount_j: float


@dataclass(frozen=True)
class PendingPacket:
    source_id: str
    packet_id: str
    accepted_round: int
    forward_j: float
    hold_key: str
    bits: int = 0


class RelayCreditLedger:
    def __init__(self, relay_id: str, energy: EnergyLedger, radio: RadioModel,
                 bs_distance_m: float, batch_header_bits: int = 0,
                 max_seen_history: int = 20000, *, weighted: bool = False):
        self.relay_id = identifier("relay_id", relay_id)
        self.energy = energy
        self.radio = radio
        self.bs_distance_m = number("bs_distance_m", bs_distance_m)
        self.batch_header_bits = integer("batch_header_bits", batch_header_bits)
        self.max_seen_history = max(1, integer("max_seen_history", max_seen_history))
        self._serial = 0
        self._clock = 0
        self._grants: dict[str, RelayGrant] = {}
        self._grant_env_dist: dict[str, float] = {}
        self._pending: dict[tuple[str, str], PendingPacket] = {}
        self._seen: set[tuple[str, str]] = set()
        self._seen_order: deque[tuple[str, str]] = deque()
        self._weighted = weighted
        self._usage_window: dict[str, float] = {}
        self._estimated_usage: dict[str, float] = {}
        self._demand_samples: dict[str, tuple[int, int]] = {}
        self._overflow_hints: dict[str, int] = {}
        self.issued_j: float = 0.0
        self.committed_rx_j: float = 0.0
        self.committed_forward_hold_j: float = 0.0
        self.actual_forward_j: float = 0.0
        self.released_surplus_j: float = 0.0
        self.released_unused_grant_j: float = 0.0

    def weighted_grant_amounts(
        self, roster: list[str], targets: list[str], *, available_budget_j: float,
        unrestricted_budget_j: float, nominal_cost_j: float,
    ) -> dict[str, float]:
        """Close the CH's local admission window and apportion new collateral."""
        if not targets:
            return {}
        estimates = {}
        for member in roster:
            prior = self._estimated_usage.get(member)
            used = self._usage_window.get(member, 0.0)
            estimates[member] = nominal_cost_j if prior is None and not used else (
                0.75 * (nominal_cost_j if prior is None else prior) + 0.25 * used
            )
        self._estimated_usage = estimates
        self._usage_window.clear()

        total = fsum(estimates[member] for member in targets)
        floor = 0.25 * total / len(targets)
        cap = unrestricted_budget_j * min(0.5, 3.0 / len(roster))
        return {
            member: min(cap, available_budget_j * (estimates[member] + floor) / (1.25 * total))
            for member in targets
        }

    def record_demand(self, member: str, sample: tuple[int, int], *, now: int, overflow: bool = False) -> bool:
        stamp, count = sample
        if not (0 <= stamp <= now and 0 <= count <= 32):
            return False
        previous = self._demand_samples.get(member)
        if previous is not None and stamp <= previous[0]:
            return False
        self._demand_samples[member] = sample
        if overflow:
            self._overflow_hints[member] = stamp
        return True

    def has_recent_overflow(self, members: list[str], *, now: int, within: int) -> bool:
        return any(
            now - within < stamp <= now
            for member in members
            if (stamp := self._overflow_hints.get(member)) is not None
        )

    def demand_grant_amounts(
        self, targets: list[str], *, budget_j: float, nominal_cost_j: float,
        now: int, max_age: int,
    ) -> dict[str, float]:
        if not targets:
            return {}
        equal = budget_j / len(targets)
        # The source's existing debit guard requires a positive margin at its boundary.
        floor = min(equal, 2.0 * nominal_cost_j + 2e-12)
        weights = {}
        for member in targets:
            sample = self._demand_samples.get(member)
            estimate = nominal_cost_j * sample[1] if sample and now - sample[0] <= max_age else equal
            weights[member] = max(0.0, estimate - floor)
        total = fsum(weights.values())
        if not total:
            return dict.fromkeys(targets, equal)
        extra = max(0.0, budget_j - floor * len(targets))
        return {member: floor + extra * weight / total for member, weight in weights.items()}

    def _advance(self, now: int):
        integer("now", now)
        if now < self._clock:
            raise ValueError("relay time cannot go backwards")
        self._clock = now

    def issue(self, source_id: str, amount_j: float, *, now: int, expires_round: int,
              envelope_bs_distance_m: float | None = None) -> RelayGrant | None:
        self._advance(now)
        identifier("source_id", source_id)
        number("amount_j", amount_j, positive=True)
        integer("expires_round", expires_round)
        if expires_round <= now:
            raise ValueError("grant must expire after issue time")
        grant_id = f"{self.relay_id}:{self._serial}"
        if not self.energy.hold("grant:" + grant_id, amount_j):
            return None
        self._serial += 1
        grant = RelayGrant(grant_id, self.relay_id, source_id, now, expires_round, amount_j)
        self._grants[grant_id] = grant
        self._grant_env_dist[grant_id] = (
            number("envelope_bs_distance_m", envelope_bs_distance_m)
            if envelope_bs_distance_m is not None
            else self.bs_distance_m
        )
        self.issued_j += amount_j
        return grant

    def remaining(self, grant_id: str) -> float:
        return self.energy.held("grant:" + grant_id)

    def active_held_j(self) -> float:
        """Total unspent collateral currently held across active grants and pending forwards."""
        grant_held = sum(self.energy.held("grant:" + gid) for gid in self._grants)
        pending_held = sum(self.energy.held(p.hold_key) for p in self._pending.values())
        return grant_held + pending_held

    def active_grant_details(self) -> list[tuple[str, int, int, float]]:
        """Return (grant_id, issued_round, expires_round, remaining_j) for all active grants."""
        return [
            (gid, g.issued_round, g.expires_round, self.energy.held("grant:" + gid))
            for gid, g in self._grants.items()
        ]

    def pending_held_j(self) -> float:
        """Total collateral held in admitted but not-yet-settled batch packets."""
        return sum(self.energy.held(p.hold_key) for p in self._pending.values())

    def accept_with_reason(self, grant_id: str, source_id: str, packet_id: str, bits: int, *, now: int) -> tuple[bool, str]:
        self._advance(now)
        identifier("source_id", source_id)
        identifier("packet_id", packet_id)
        if integer("bits", bits) == 0:
            raise ValueError("packet bits must be positive")
        key = (source_id, packet_id)
        if key in self._seen:
            return False, "duplicate"
        grant = self._grants.get(grant_id)
        if grant is None or grant.source_id != source_id:
            return False, "missing_or_revoked"
        if not (grant.issued_round <= now < grant.expires_round):
            return False, "expired"
        rx = self.radio.rx(bits)
        env_dist = self._grant_env_dist.get(grant_id, self.bs_distance_m)
        forward = self.radio.packet_downstream_envelope(bits, env_dist, self.batch_header_bits)
        child = "packet:" + repr(key)
        if not self.energy.commit_from_hold("grant:" + grant_id, child, rx, forward):
            return False, "insufficient_balance"
        self._seen.add(key)
        self._seen_order.append(key)
        if len(self._seen_order) > self.max_seen_history:
            oldest = self._seen_order.popleft()
            self._seen.discard(oldest)
        self._pending[key] = PendingPacket(source_id, packet_id, now, forward, child, bits)
        self.committed_rx_j += rx
        self.committed_forward_hold_j += forward
        if self._weighted:
            self._usage_window[source_id] = self._usage_window.get(source_id, 0.0) + rx + forward
        return True, "ok"

    def accept(self, grant_id: str, source_id: str, packet_id: str, bits: int, *, now: int) -> bool:
        ok, _ = self.accept_with_reason(grant_id, source_id, packet_id, bits, now=now)
        return ok

    def forward(self, source_id: str, packet_id: str, *, now: int, succeeded: bool = True) -> bool:
        self._advance(now)
        if not isinstance(succeeded, bool):
            raise ValueError("succeeded must be bool")
        key = (source_id, packet_id)
        pending = self._pending.get(key)
        if pending is None:
            return False
        # Fresh tasks must leave in the admission round; release an expired task.
        if now > pending.accepted_round:
            self.released_unused_grant_j += self.energy.release(pending.hold_key)
            self._pending.pop(key)
            return False
        if not self.energy.settle(pending.hold_key, pending.forward_j):
            raise AssertionError("onward commitment was lost")
        self.actual_forward_j += pending.forward_j
        self._pending.pop(key)
        return succeeded  # A failed attempt still pays the physical cost.

    def forward_batch(self, *, now: int, succeeded: bool = True,
                      actual_bs_distance_m: float | None = None) -> tuple[list[tuple[str, str]], float, float]:
        """Aggregate all packets admitted in round ``now`` into one batch transmission.

        Settles against the sum of per-packet worst-case holds and returns
        (delivered_keys, actual_downstream_cost_j, released_surplus_j).
        """
        self._advance(now)
        if not isinstance(succeeded, bool):
            raise ValueError("succeeded must be bool")
        active_keys: list[tuple[str, str]] = []
        active_packets: list[PendingPacket] = []
        for key, pending in list(self._pending.items()):
            if now > pending.accepted_round:
                self.released_unused_grant_j += self.energy.release(pending.hold_key)
                self._pending.pop(key)
            elif pending.accepted_round == now:
                active_keys.append(key)
                active_packets.append(pending)
        if not active_packets:
            return [], 0.0, 0.0
        total_bits = sum(p.bits for p in active_packets)
        fwd_dist = (
            number("actual_bs_distance_m", actual_bs_distance_m)
            if actual_bs_distance_m is not None
            else self.bs_distance_m
        )
        actual_j = self.radio.batch_downstream(total_bits, fwd_dist, self.batch_header_bits)
        surplus = self.energy.settle_group([p.hold_key for p in active_packets], actual_j)
        if surplus is None:
            raise AssertionError("batch onward commitment could not be settled")
        self.actual_forward_j += actual_j
        self.released_surplus_j += surplus
        for key in active_keys:
            self._pending.pop(key)
        return (active_keys if succeeded else []), actual_j, surplus

    def release_grant(self, grant_id: str) -> float:
        self._grants.pop(grant_id, None)
        self._grant_env_dist.pop(grant_id, None)
        released = self.energy.release("grant:" + grant_id)
        self.released_unused_grant_j += released
        return released

    def expire(self, now: int) -> None:
        self._advance(now)
        for grant in list(self._grants.values()):
            if now >= grant.expires_round:
                self.released_unused_grant_j += self.energy.release("grant:" + grant.grant_id)
                self._grants.pop(grant.grant_id, None)
                self._grant_env_dist.pop(grant.grant_id, None)
        for key, pending in list(self._pending.items()):
            if now > pending.accepted_round:
                self.released_unused_grant_j += self.energy.release(pending.hold_key)
                self._pending.pop(key)

    def discard_on_power_loss(self) -> None:
        """Release physical holds corresponding to volatile state lost on reboot."""
        for grant in self._grants.values():
            self.energy.release("grant:" + grant.grant_id)
        for packet in self._pending.values():
            self.energy.release(packet.hold_key)
        self._grants.clear()
        self._overflow_hints.clear()
        self._grant_env_dist.clear()
        self._pending.clear()
        self._seen.clear()
        self._seen_order.clear()
        self._usage_window.clear()
        self._estimated_usage.clear()
