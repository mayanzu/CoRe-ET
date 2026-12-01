"""Local route ranking consumes local state plus a delivered relay offer only,
while slow coordination consumes only arrived reports in RemoteStateCache."""

from dataclasses import dataclass, replace
import math
from ._validation import integer, number
from .credit import BillReference, SourceCredit
from .energy import EnergyLedger, RadioModel
from .messaging import RemoteStateCache
from .relay import RelayGrant


@dataclass(frozen=True)
class RelayOffer:
    grant: RelayGrant
    received_round: int
    remaining_j: float
    source_distance_m: float
    bs_distance_m: float
    energy_price: float = 1.0
    expected_batch_size: float = 1.0

    def __post_init__(self):
        integer("received_round", self.received_round)
        if self.received_round < self.grant.issued_round:
            raise ValueError("offer cannot arrive before it is issued")
        for key in ("remaining_j", "source_distance_m", "bs_distance_m", "energy_price"):
            number(key, getattr(self, key))
        number("expected_batch_size", self.expected_batch_size, positive=True)
        if self.remaining_j > self.grant.amount_j + 1e-15:
            raise ValueError("offer exceeds issued allowance")

    def with_consumed(self, spent_relay_j: float) -> "RelayOffer":
        spent_relay_j = number("spent_relay_j", spent_relay_j)
        return replace(self, remaining_j=max(0.0, self.remaining_j - spent_relay_j))


@dataclass(frozen=True)
class RouteDecision:
    action: str
    score: float
    source_tx_j: float = 0.0
    relay_j: float = 0.0
    ack_rx_j: float = 0.0
    worst_relay_hold_j: float = 0.0
    relay_requested: bool = False


def lyapunov_energy_price(battery_j: float, capacity_j: float, *,
                          base_price: float = 1.0, scarcity_gain: float = 2.0,
                          target_ratio: float = 0.75) -> float:
    """Dimensionless Lyapunov scarcity multiplier w_i(t) = base + gain * [theta - B_i]^+ / B_max."""
    b = number("battery_j", battery_j)
    cap = number("capacity_j", capacity_j, positive=True)
    base = number("base_price", base_price, positive=True)
    gain = number("scarcity_gain", scarcity_gain)
    theta = number("target_ratio", target_ratio) * cap
    deficit_ratio = max(0.0, theta - b) / cap
    return base + gain * deficit_ratio


class LocalRouter:
    """Lyapunov drift-plus-penalty local route selector over feasible delivered offers."""

    def __init__(self, radio: RadioModel, energy_scale_j: float = 0.001,
                 batch_header_bits: int = 0):
        self.radio = radio
        self.energy_scale_j = number("energy_scale_j", energy_scale_j, positive=True)
        self.batch_header_bits = integer("batch_header_bits", batch_header_bits)

    def choose(self, *, source_id: str, bits: int, now: int, energy: EnergyLedger,
               credit: SourceCredit, service_weight: float, bs_distance_m: float,
               source_price: float = 1.0, ack_bits: int = 32,
               offer: RelayOffer | None = None,
               allow_drop_when_feasible: bool = True,
               bs_reliability: float = 1.0,
               relay_reliability: float = 1.0,
               uplink_grace_rounds: int = 0,
               clock_error_margin_rounds: float = 0.0,
               observe_relay_demand: bool = False) -> RouteDecision:
        integer("now", now)
        integer("uplink_grace_rounds", uplink_grace_rounds)
        number("clock_error_margin_rounds", clock_error_margin_rounds)
        if integer("bits", bits) == 0:
            raise ValueError("bits must be positive")
        service_weight = number("service_weight", service_weight)
        source_price = number("source_price", source_price)
        bs_rel = min(1.0, max(0.0, number("bs_reliability", bs_reliability)))
        rel_rel = min(1.0, max(0.0, number("relay_reliability", relay_reliability)))
        ack = self.radio.rx(ack_bits)
        options = [RouteDecision("DROP", 0.0)]

        def candidate(action, tx, rel=1.0, relay_score_cost=0.0, relay_price=0.0, worst_relay=0.0):
            if energy.can_pay(tx + ack) and credit.allows(tx, now):
                score = (
                    service_weight * rel
                    - (source_price * (tx + ack) + relay_price * relay_score_cost) / self.energy_scale_j
                )
                return RouteDecision(action, score, tx, relay_score_cost, ack, worst_relay)
            return None

        direct = candidate("TX-BS", self.radio.tx(bits, bs_distance_m), rel=bs_rel)
        if direct is not None:
            options.append(direct)
        relay_requested = False
        tx_cutoff = (offer.grant.expires_round - uplink_grace_rounds - clock_error_margin_rounds
                     if offer is not None else -1)
        if (offer and offer.grant.source_id == source_id
                and offer.received_round <= now < tx_cutoff):
            worst_relay = (
                self.radio.rx(bits)
                + self.radio.packet_downstream_envelope(bits, offer.bs_distance_m, self.batch_header_bits)
            )
            granted = worst_relay <= offer.remaining_j - 1e-12
            if granted or observe_relay_demand:
                amortized_header = self.batch_header_bits / max(1.0, offer.expected_batch_size)
                expected_payload = bits * self.radio.aggregation_ratio + amortized_header
                expected_relay = (
                    self.radio.rx(bits)
                    + bits * self.radio.aggregation_j_per_bit
                    + self.radio.tx(max(1, math.ceil(expected_payload)), offer.bs_distance_m)
                )
                relay = candidate("TX-CH", self.radio.tx(bits, offer.source_distance_m),
                                  rel=rel_rel, relay_score_cost=expected_relay,
                                  relay_price=offer.energy_price, worst_relay=worst_relay)
                if relay is not None:
                    comparison = options if allow_drop_when_feasible or direct is None else options[1:]
                    relay_requested = observe_relay_demand and (
                        (not allow_drop_when_feasible and direct is None)
                        or relay.score > max(item.score for item in comparison)
                    )
                    if granted:
                        options.append(relay)
        feasible = options if allow_drop_when_feasible or len(options) == 1 else options[1:]
        choice = max(feasible, key=lambda item: item.score)
        return replace(choice, relay_requested=True) if relay_requested else choice


def should_switch_topology(current_cost: float, candidate_cost: float,
                           switching_cost: float, margin: float = 0.0) -> bool:
    current_cost = number("current_cost", current_cost)
    candidate_cost = number("candidate_cost", candidate_cost)
    switching_cost = number("switching_cost", switching_cost)
    return current_cost - candidate_cost > switching_cost + number("margin", margin)


class SlowCoordinator:
    """BS-side slow-layer coordinator consuming ONLY RemoteStateCache."""

    def __init__(
        self,
        *,
        num_clusters: int,
        radio: RadioModel,
        avg_payload_bits: int = 350,
        batch_header_bits: int = 64,
        horizon_rounds: int = 50,
        max_harvest_j: float = 0.001,
        max_consumption_j: float = 0.01,
        ch_role_gain: float = 2.4,
        switch_margin_j: float = 0.002,
    ):
        self.num_clusters = max(1, integer("num_clusters", num_clusters))
        self.radio = radio
        self.avg_payload_bits = integer("avg_payload_bits", avg_payload_bits)
        self.batch_header_bits = integer("batch_header_bits", batch_header_bits)
        self.horizon_rounds = max(1, integer("horizon_rounds", horizon_rounds))
        self.max_harvest_j = number("max_harvest_j", max_harvest_j)
        self.max_consumption_j = number("max_consumption_j", max_consumption_j)
        self.ch_role_gain = number("ch_role_gain", ch_role_gain, positive=True)
        self.switch_margin_j = number("switch_margin_j", switch_margin_j)
        self._last_settled_bill: dict[str, float] = {}
        self.current_heads: list[str] = []
        self.current_assignment: dict[str, str] = {}

    def _cached_battery_bounds(self, cache: RemoteStateCache, node_id: str,
                               now: int, default_cap: float) -> tuple[float, float]:
        cached = cache.get(node_id, now)
        if cached is None:
            return 0.0, default_cap
        return cached.battery_interval(
            now, max_harvest_j=self.max_harvest_j, max_consumption_j=self.max_consumption_j
        )

    def _precompute_eval_tables(
        self,
        pool: list[str],
        active_ids: list[str],
        positions: dict[str, tuple[float, float]],
        bs_pos: tuple[float, float],
        cache: RemoteStateCache,
        now: int,
        capacities: dict[str, float],
    ) -> dict[str, object]:
        rx_pkt = self.radio.rx(self.avg_payload_bits)
        agg_bits = math.ceil(self.avg_payload_bits * self.radio.aggregation_ratio)
        agg_j = self.avg_payload_bits * self.radio.aggregation_j_per_bit
        b_lo_map: dict[str, float] = {}
        w_src_map: dict[str, float] = {}
        direct_cost_map: dict[str, float] = {}
        for nid in active_ids:
            b_lo_map[nid], _ = self._cached_battery_bounds(cache, nid, now, capacities[nid])
            w_src_map[nid] = 1.0 + 2.0 * max(0.0, 1.0 - b_lo_map[nid] / capacities[nid])
            d_bs = math.hypot(positions[nid][0] - bs_pos[0], positions[nid][1] - bs_pos[1])
            direct_cost_map[nid] = w_src_map[nid] * self.radio.tx(self.avg_payload_bits, d_bs)
        head_static: dict[str, tuple[float, float, float]] = {}
        via_cost_table: dict[str, dict[str, float]] = {}
        for hid in pool:
            hx, hy = positions[hid]
            d_hbs = math.hypot(hx - bs_pos[0], hy - bs_pos[1])
            b_lo = b_lo_map[hid]
            health_penalty = 1.0 + 2.0 * max(0.0, 1.0 - b_lo / capacities[hid])
            amortized_dn = agg_j + self.radio.tx(agg_bits, d_hbs)
            relay_term = health_penalty * (rx_pkt + amortized_dn)
            batch_hdr_tx = self.radio.tx(self.batch_header_bits, d_hbs)
            low_bat_pen = 5.0 if b_lo < 0.1 * capacities[hid] else 0.0
            head_static[hid] = (batch_hdr_tx, low_bat_pen, self.radio.tx(self.avg_payload_bits, d_hbs))
            per_node: dict[str, float] = {}
            for nid in active_ids:
                if nid == hid:
                    continue
                nx, ny = positions[nid]
                d_ch = math.hypot(nx - hx, ny - hy)
                per_node[nid] = w_src_map[nid] * self.radio.tx(self.avg_payload_bits, d_ch) + relay_term
            via_cost_table[hid] = per_node
        return {
            "direct": direct_cost_map,
            "head_static": head_static,
            "via": via_cost_table,
        }

    def _evaluate_topology_cost(
        self,
        heads: list[str],
        active_ids: list[str],
        positions: dict[str, tuple[float, float]],
        bs_pos: tuple[float, float],
        cache: RemoteStateCache,
        now: int,
        capacities: dict[str, float],
        tables: dict[str, object] | None = None,
    ) -> tuple[float, dict[str, str]]:
        if not heads:
            return float("inf"), {}
        if tables is None:
            tables = self._precompute_eval_tables(
                heads, active_ids, positions, bs_pos, cache, now, capacities
            )
        direct_cost_map: dict[str, float] = tables["direct"]  # type: ignore[assignment]
        head_static: dict[str, tuple[float, float, float]] = tables["head_static"]  # type: ignore[assignment]
        via_table: dict[str, dict[str, float]] = tables["via"]  # type: ignore[assignment]

        assignment: dict[str, str] = {}
        total_cost = 0.0
        cluster_counts: dict[str, int] = {h: 0 for h in heads}
        head_set = set(heads)
        for nid in active_ids:
            direct_cost = direct_cost_map[nid]
            if nid in head_set:
                assignment[nid] = nid
                total_cost += direct_cost
                continue
            best_h = None
            best_relay_cost = direct_cost
            for hid in heads:
                via_ch_cost = via_table[hid][nid]
                if via_ch_cost < best_relay_cost:
                    best_relay_cost = via_ch_cost
                    best_h = hid
            if best_h is not None:
                assignment[nid] = best_h
                cluster_counts[best_h] += 1
                total_cost += best_relay_cost
            else:
                assignment[nid] = nid
                total_cost += direct_cost
        for hid, cnt in cluster_counts.items():
            if cnt > 0:
                batch_hdr_tx, low_bat_pen, d_h_direct = head_static[hid]
                total_cost += batch_hdr_tx
                if low_bat_pen > 0.0:
                    total_cost += low_bat_pen * d_h_direct
        return total_cost * self.horizon_rounds, assignment

    def coordinate_topology(
        self,
        *,
        active_ids: list[str],
        positions: dict[str, tuple[float, float]],
        bs_pos: tuple[float, float],
        cache: RemoteStateCache,
        now: int,
        capacities: dict[str, float],
        topology_msg_bits: int = 64,
        use_hysteresis: bool = True,
    ) -> tuple[list[str], dict[str, str], bool]:
        """Select CHs using ONLY cached remote state and switch only if net-beneficial."""
        if not active_ids:
            self.current_heads = []
            self.current_assignment = {}
            return [], {}, False
        target_k = min(self.num_clusters, len(active_ids))
        # Candidate pool: rank by conservative cached battery + central proximity to peers.
        scored: list[tuple[float, str]] = []
        for nid in active_ids:
            b_lo, _ = self._cached_battery_bounds(cache, nid, now, capacities[nid])
            d_bs = math.hypot(positions[nid][0] - bs_pos[0], positions[nid][1] - bs_pos[1])
            scored.append((b_lo / capacities[nid] - 0.05 * (d_bs / 200.0), nid))
        scored.sort(reverse=True)
        pool = [nid for _, nid in scored[: min(len(scored), max(target_k * 6, 24))]]
        valid_cur = [h for h in self.current_heads if h in active_ids]
        pre_heads = list(dict.fromkeys(pool + valid_cur))
        tables = self._precompute_eval_tables(
            pre_heads, active_ids, positions, bs_pos, cache, now, capacities
        )

        # Greedy k-medoid selection over candidate pool.
        chosen: list[str] = []
        for _ in range(target_k):
            best_cand = None
            best_val = float("inf")
            for cand in pool:
                if cand in chosen:
                    continue
                val, _ = self._evaluate_topology_cost(
                    chosen + [cand], active_ids, positions, bs_pos, cache, now, capacities, tables
                )
                if val < best_val:
                    best_val = val
                    best_cand = cand
            if best_cand is None:
                break
            chosen.append(best_cand)

        cand_cost, cand_assign = self._evaluate_topology_cost(
            chosen, active_ids, positions, bs_pos, cache, now, capacities, tables
        )
        switch_rx_cost = sum(self.radio.rx(topology_msg_bits) for _ in active_ids)
        if not self.current_heads or not use_hysteresis:
            switched = (chosen != self.current_heads)
            self.current_heads = chosen
            self.current_assignment = cand_assign
            return list(chosen), dict(cand_assign), switched

        if not valid_cur:
            self.current_heads = chosen
            self.current_assignment = cand_assign
            return list(chosen), dict(cand_assign), True

        cur_cost, cur_assign = self._evaluate_topology_cost(
            valid_cur, active_ids, positions, bs_pos, cache, now, capacities, tables
        )
        if should_switch_topology(cur_cost, cand_cost, switch_rx_cost, self.switch_margin_j):
            self.current_heads = chosen
            self.current_assignment = cand_assign
            return list(chosen), dict(cand_assign), True
        self.current_assignment = cur_assign
        return list(valid_cur), dict(cur_assign), False

    def settle_bills_and_quotas(
        self,
        *,
        active_ids: list[str],
        cache: RemoteStateCache,
        now: int,
        epoch: int,
        expires_round: int,
        bill_ref: BillReference,
        capacities: dict[str, float],
        share: float = 2.5,
    ) -> dict[str, SourceCredit]:
        """Asynchronous differential bill settlement using ONLY arrived cumulative counters."""
        deltas: list[float] = []
        for nid in active_ids:
            cached = cache.get(nid, now)
            if cached is None:
                continue
            cum = cached.report.cumulative_bill_j
            prev = self._last_settled_bill.get(nid, 0.0)
            if cum > prev:
                deltas.append(cum - prev)
                self._last_settled_bill[nid] = cum
        if deltas:
            bill_ref.update(deltas)
        quotas: dict[str, SourceCredit] = {}
        head_set = set(self.current_heads)
        for nid in active_ids:
            cached = cache.get(nid, now)
            if cached is not None:
                b_est, _ = self._cached_battery_bounds(cache, nid, now, capacities[nid])
            else:
                b_est = 0.5 * capacities[nid]
            role_gain = self.ch_role_gain if nid in head_set else 1.0
            q_val = bill_ref.quota(
                battery_j=min(b_est, capacities[nid]),
                capacity_j=capacities[nid],
                role_gain=role_gain,
                share=share,
            )
            quotas[nid] = SourceCredit(
                epoch=epoch,
                valid_from=now,
                expires_round=expires_round,
                quota_j=max(q_val, 1e-4),
            )
        return quotas
