"""Score-error proxy trigger; this does not compute exact value of information."""

from dataclasses import dataclass
from ._validation import integer, number


@dataclass(frozen=True)
class TriggerDecision:
    send: bool
    reason: str
    loss_proxy: float
    communication_cost: float
    channel: str = "standalone"


@dataclass(frozen=True)
class EventTrigger:
    max_silence_rounds: int = 5
    energy_weight_per_j: float = 1000.0
    margin: float = 0.01

    def __post_init__(self):
        if integer("max_silence_rounds", self.max_silence_rounds) == 0:
            raise ValueError("max_silence_rounds must be positive")
        number("energy_weight_per_j", self.energy_weight_per_j, positive=True)
        number("margin", self.margin)

    def decide(self, *, now: int, last_confirmed_generation: int | None,
               score_error_proxy: float, report_cost_j: float,
               critical: bool = False,
               piggyback_cost_j: float | None = None) -> TriggerDecision:
        integer("now", now)
        loss = 2 * number("score_error_proxy", score_error_proxy)
        cost = self.energy_weight_per_j * number("report_cost_j", report_cost_j)
        pb_cost = (
            self.energy_weight_per_j * number("piggyback_cost_j", piggyback_cost_j)
            if piggyback_cost_j is not None else None
        )
        if last_confirmed_generation is not None:
            integer("last_confirmed_generation", last_confirmed_generation)
            if last_confirmed_generation > now:
                raise ValueError("confirmed report cannot come from the future")
        if not isinstance(critical, bool):
            raise ValueError("critical must be bool")
        if critical:
            reason = "critical"
        elif last_confirmed_generation is None:
            reason = "bootstrap"
        elif now - last_confirmed_generation >= self.max_silence_rounds:
            reason = "timeout"
        elif pb_cost is not None and loss > pb_cost + 0.25 * self.margin:
            return TriggerDecision(True, "piggyback_error", loss, pb_cost, channel="piggyback")
        elif loss > cost + self.margin:
            reason = "score_error"
        else:
            reason = "hold"
        if reason != "hold" and pb_cost is not None and pb_cost < cost:
            return TriggerDecision(True, reason, loss, pb_cost, channel="piggyback")
        return TriggerDecision(reason != "hold", reason, loss, cost, channel="standalone")


def compute_score_error_proxy(
    *,
    battery_j: float,
    cached_battery_j: float,
    cumulative_bill_j: float,
    cached_bill_j: float,
    scarcity_gain_per_j2: float,
    typical_tx_cost_j: float,
    bill_sensitivity_per_j: float = 0.05,
    bill_reference_j: float = 0.01,
    is_cluster_head: bool = False,
    cluster_size: int = 1,
) -> float:
    """Goal-oriented score-error proxy tying battery/bill staleness to decision impact."""
    battery_err = abs(number("battery_j", battery_j) - number("cached_battery_j", cached_battery_j))
    bill_err = abs(number("cumulative_bill_j", cumulative_bill_j) - number("cached_bill_j", cached_bill_j))
    gain = number("scarcity_gain_per_j2", scarcity_gain_per_j2)
    tx_cost = number("typical_tx_cost_j", typical_tx_cost_j)
    bill_sens = number("bill_sensitivity_per_j", bill_sensitivity_per_j)
    bill_ref = number("bill_reference_j", bill_reference_j, positive=True)
    role_scale = max(1.0, float(cluster_size) * 0.5) if is_cluster_head else 1.0
    return role_scale * (gain * battery_err * tx_cost + bill_sens * (bill_err / bill_ref))
