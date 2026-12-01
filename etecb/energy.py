"""First-order radio costs and atomic local battery/commitment accounting."""

from dataclasses import dataclass
import math
from ._validation import identifier, integer, number


@dataclass(frozen=True)
class RadioModel:
    electronics_j_per_bit: float = 50e-9
    free_space_j_per_bit_m2: float = 10e-12
    multipath_j_per_bit_m4: float = 1.3e-15
    aggregation_j_per_bit: float = 5e-9
    aggregation_ratio: float = 0.25
    fixed_tx_j_per_bit: float | None = None

    def __post_init__(self):
        for name in ("electronics_j_per_bit", "free_space_j_per_bit_m2",
                     "multipath_j_per_bit_m4"):
            number(name, getattr(self, name), positive=True)
        number("aggregation_j_per_bit", self.aggregation_j_per_bit)
        if self.fixed_tx_j_per_bit is not None:
            number("fixed_tx_j_per_bit", self.fixed_tx_j_per_bit, positive=True)
        if not 0 < number("aggregation_ratio", self.aggregation_ratio) <= 1:
            raise ValueError("aggregation_ratio must be in (0, 1]")

    def tx(self, bits: int, distance_m: float) -> float:
        integer("bits", bits)
        distance_m = number("distance_m", distance_m)
        if bits == 0:
            return 0.0
        if self.fixed_tx_j_per_bit is not None:
            return number("transmit cost", bits * self.fixed_tx_j_per_bit)
        threshold = math.sqrt(self.free_space_j_per_bit_m2 / self.multipath_j_per_bit_m4)
        amplifier = (self.free_space_j_per_bit_m2 * distance_m**2
                     if distance_m < threshold else self.multipath_j_per_bit_m4 * distance_m**4)
        return number("transmit cost", bits * (self.electronics_j_per_bit + amplifier))

    def rx(self, bits: int) -> float:
        return integer("bits", bits) * self.electronics_j_per_bit

    def downstream(self, bits: int, distance_m: float) -> float:
        """Conservative independent-packet envelope, not shared-batch aggregation."""
        integer("bits", bits)
        payload = math.ceil(bits * self.aggregation_ratio)
        return bits * self.aggregation_j_per_bit + self.tx(payload, distance_m)

    def packet_downstream_envelope(self, bits: int, distance_m: float,
                                   batch_header_bits: int = 0) -> float:
        """Per-packet worst-case downstream reserve that upper-bounds batch marginal cost."""
        integer("bits", bits)
        header = integer("batch_header_bits", batch_header_bits)
        if bits == 0:
            return 0.0
        payload = math.ceil(bits * self.aggregation_ratio) + header
        return bits * self.aggregation_j_per_bit + self.tx(payload, distance_m)

    def batch_downstream(self, total_bits: int, distance_m: float,
                         batch_header_bits: int = 0) -> float:
        """Shared-batch aggregation + single compressed frame transmission cost."""
        integer("total_bits", total_bits)
        header = integer("batch_header_bits", batch_header_bits)
        if total_bits == 0:
            return 0.0
        payload = math.ceil(total_bits * self.aggregation_ratio) + header
        return total_bits * self.aggregation_j_per_bit + self.tx(payload, distance_m)


class EnergyLedger:
    """All actual fees are debited once; holds are promises, not expenditure."""

    def __init__(self, capacity_j: float, initial_j: float, reserve_j: float = 0.0):
        self.capacity_j = number("capacity_j", capacity_j, positive=True)
        self._battery = number("initial_j", initial_j)
        self.reserve_j = number("reserve_j", reserve_j)
        if max(self._battery, self.reserve_j) > self.capacity_j:
            raise ValueError("initial energy and reserve must not exceed capacity")
        self._holds: dict[str, float] = {}
        self._spent: dict[str, float] = {}

    @property
    def battery_j(self) -> float:
        return self._battery

    @property
    def held_j(self) -> float:
        return math.fsum(self._holds.values())

    @property
    def available_j(self) -> float:
        return max(0.0, self._battery - self.reserve_j - self.held_j)

    @property
    def spent_j(self) -> float:
        return math.fsum(self._spent.values())

    @property
    def expenditure(self) -> dict[str, float]:
        return dict(self._spent)

    def held(self, key: str) -> float:
        return self._holds.get(key, 0.0)

    def can_pay(self, cost_j: float) -> bool:
        return number("cost_j", cost_j) <= self.available_j

    def harvest(self, amount_j: float) -> float:
        accepted = min(number("amount_j", amount_j), self.capacity_j - self._battery)
        self._battery += accepted
        return accepted

    def pay(self, **fees: float) -> bool:
        """Validate and pay a whole transaction, or leave every component unchanged."""
        clean = {identifier("category", k): number(k, v) for k, v in fees.items()}
        total = math.fsum(clean.values())
        if not self.can_pay(total):
            return False
        self._battery -= total
        for category, value in clean.items():
            self._spent[category] = self._spent.get(category, 0.0) + value
        return True

    def hold(self, key: str, amount_j: float) -> bool:
        identifier("key", key)
        amount_j = number("amount_j", amount_j)
        if key in self._holds:
            raise ValueError("hold key already exists")
        if not self.can_pay(amount_j):
            return False
        self._holds[key] = amount_j
        return True

    def pay_background(self, demand_j: float, target_reserve_j: float) -> float:
        """Spend the background escrow first, then replenish it from free energy."""
        demand_j = number("demand_j", demand_j)
        target_reserve_j = number("target_reserve_j", target_reserve_j)
        key = "background_reserve"
        self.release(key)
        paid_j = min(demand_j, self.available_j)
        self.pay(background=paid_j)
        hold_j = min(target_reserve_j, self.available_j)
        if hold_j:
            self.hold(key, hold_j)
        return paid_j

    def release(self, key: str) -> float:
        return self._holds.pop(key, 0.0)

    def commit_from_hold(self, parent: str, child: str, receive_j: float, forward_j: float) -> bool:
        """Consume an issued allowance, debit RX, and preserve the onward promise."""
        identifier("child", child)
        receive_j = number("receive_j", receive_j)
        forward_j = number("forward_j", forward_j)
        if child == parent or child in self._holds:
            raise ValueError("child hold must be unique")
        needed = receive_j + forward_j
        if parent not in self._holds or needed > self._holds[parent]:
            return False
        self._holds[parent] -= needed
        self._holds[child] = forward_j
        self._battery -= receive_j
        self._spent["data_rx"] = self._spent.get("data_rx", 0.0) + receive_j
        return True

    def settle(self, key: str, actual_j: float, category: str = "data_forward") -> bool:
        actual_j = number("actual_j", actual_j)
        identifier("category", category)
        if key not in self._holds or actual_j > self._holds[key]:
            return False
        self._holds.pop(key)
        self._battery -= actual_j
        self._spent[category] = self._spent.get(category, 0.0) + actual_j
        return True

    def settle_group(self, keys: list[str] | tuple[str, ...], actual_j: float,
                     category: str = "data_forward") -> float | None:
        """Settle a batch of packet holds against one shared actual expenditure.

        Returns the released surplus energy (>= 0) on success, or None if invalid.
        """
        actual_j = number("actual_j", actual_j)
        identifier("category", category)
        unique_keys = list(dict.fromkeys(keys))
        if len(unique_keys) != len(keys) or not unique_keys:
            return None
        if any(k not in self._holds for k in unique_keys):
            return None
        total_hold = math.fsum(self._holds[k] for k in unique_keys)
        if actual_j > total_hold + 1e-15:
            return None
        remaining_holds = self.held_j - total_hold
        if actual_j > max(0.0, self._battery - self.reserve_j - remaining_holds) + 1e-15:
            return None
        for k in unique_keys:
            self._holds.pop(k)
        self._battery -= actual_j
        self._spent[category] = self._spent.get(category, 0.0) + actual_j
        return max(0.0, total_hold - actual_j)

    def check_invariant(self) -> None:
        if not (0 <= self._battery <= self.capacity_j):
            raise AssertionError("battery outside physical limits")
        if self.held_j > max(0.0, self._battery - self.reserve_j) + 1e-12:
            raise AssertionError("forwarding commitments exceed usable battery")
