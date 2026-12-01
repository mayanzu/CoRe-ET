"""Information-isolated multi-node RoundRunner and trace builders for CoRe-ET."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import struct
import time
from typing import Any, Callable

from .channel import ChannelModel
from .controller import (
    LocalRouter,
    RelayOffer,
    SlowCoordinator,
    lyapunov_energy_price,
)
from .credit import BillReference, ServiceDebt, SourceCredit
from .energy import EnergyLedger, RadioModel
from .messaging import RemoteStateCache, StateReport
from .relay import RelayCreditLedger, RelayGrant
from .trigger import EventTrigger, compute_score_error_proxy


@dataclass
class NetworkScenario:
    name: str
    num_nodes: int = 80
    field_size_m: float = 100.0
    bs_position: tuple[float, float] = (50.0, 150.0)
    capacity_j: float = 2.0
    initial_j: float = 0.36
    reserve_j: float = 0.005
    total_rounds: int = 500
    arrival_rate: float = 1.5
    data_size_range: tuple[int, int] = (200, 500)
    base_energy_per_round: float = 0.00009
    background_reserve_slots: int = 0
    background_priority: bool = False
    harvest_base_per_round: float = 0.00008
    harvest_scale_factor: float = 5e-8
    target_completion: float = 0.92
    permanent_death: bool = False
    death_threshold_j: float = 1e-6
    channel: ChannelModel = field(default_factory=lambda: ChannelModel(mode="ideal"))
    harvest_source: str = "synthetic"
    nsrdb_ghi: list[float] | None = None
    nsrdb_start_idx: int = 0
    regime_shift_round: int | None = None
    regime_harvest_scale: float = 1.0
    regime_arrival_mult: float = 1.0
    regime_reshuffle: bool = False
    cpu_per_decision_j: float = 0.0  # sensitivity parameter; 0 when uncalibrated
    async_queue_mode: bool = False
    max_queue_size: int = 16
    async_ack_delay_rounds: int = 1
    async_max_tx_per_round: int = 2
    async_uplink_delay_rounds: int = 0
    mobile_sink_speed_m_per_round: float = 0.0
    mobile_sink_orbit_radius_m: float = 0.0
    location_beacon_period: int = 0  # Zero replays the preconfigured patrol.
    hotspot_fraction: float = 0.0
    hotspot_multiplier: float = 3.0
    hotspot_mode: str = "farthest"  # "farthest" or "relay_corridor"
    corridor_ch_harvest_boost: float = 1.0
    hotspot_harvest_boost: float = 1.0
    cold_start: tuple[int, int] | None = None  # (source index, restart round)

    def __post_init__(self) -> None:
        if self.cold_start is not None:
            node, restart_round = self.cold_start
            if not (0 <= node < self.num_nodes and 0 <= restart_round < self.total_rounds):
                raise ValueError("cold-start node and round must fall inside the scenario")


def bs_position_at(scenario: NetworkScenario, t: int) -> tuple[float, float]:
    """Deterministic continuous mobile-sink patrol trajectory (static when speed == 0)."""
    if scenario.mobile_sink_speed_m_per_round <= 0.0:
        return scenario.bs_position
    cx = 0.5 * scenario.field_size_m
    cy = 0.5 * scenario.field_size_m
    radius = (
        scenario.mobile_sink_orbit_radius_m
        if scenario.mobile_sink_orbit_radius_m > 0.0
        else 0.60 * scenario.field_size_m
    )
    omega = scenario.mobile_sink_speed_m_per_round / max(1.0, radius)
    theta = 0.5 * math.pi + omega * t
    return (cx + radius * math.cos(theta), cy + radius * math.sin(theta))


def _perturbed_sink_path(scenario: NetworkScenario, seed: int) -> list[tuple[float, float]]:
    """Generate the physical trajectory, private to the sink and channel model."""
    rng = random.Random(84000 + seed)
    size = scenario.field_size_m
    if size <= 0 or size > 655.35 or not 0 < scenario.mobile_sink_speed_m_per_round <= 655.35:
        raise ValueError("location fields require positive field and speed within 655.35 m and m/round")
    x, y = (min(size, max(0.0, value)) for value in scenario.bs_position)
    path = [(x, y)]
    for t in range(1, scenario.total_rounds):
        if t % 20 == 1:
            speed = rng.uniform(0.5, 1.0) * scenario.mobile_sink_speed_m_per_round
            heading = rng.uniform(0.0, 2.0 * math.pi)
            dx, dy = speed * math.cos(heading), speed * math.sin(heading)
        x, y = x + dx, y + dy
        if not 0.0 <= x <= size:
            x = size - abs(x % (2 * size) - size)
            dx = -dx
        if not 0.0 <= y <= size:
            y = size - abs(y % (2 * size) - size)
            dy = -dy
        path.append((x, y))
    return path


@dataclass
class ProtocolConfig:
    report_bits: int = 128
    piggyback_bits: int = 48
    ack_bits: int = 32
    beacon_header_bits: int = 64
    grant_entry_bits: int = 32
    topology_bits: int = 64
    batch_header_bits: int = 64
    max_silence_rounds: int = 20
    energy_weight_per_j: float = 1000.0
    trigger_margin: float = 0.015
    energy_scale_j: float = 0.001
    scarcity_gain: float = 3.0
    target_battery_ratio: float = 0.70
    bill_sensitivity_per_j: float = 0.02
    slow_period: int = 50
    grant_ttl: int = 16
    adaptive_mobile_ttl: bool = True
    mobile_env_cap_m: float = 32.0
    mobile_ttl_min: int = 8
    beacon_battery_trigger_ratio: float = 0.08
    min_beacon_gap: int = 4
    min_switch_interval: int = 15
    grant_deplete_ratio: float = 0.15
    grant_alloc_fraction: float = 0.75
    weighted_relay_grants: bool = False
    demand_aware_grants: bool = False
    demand_feedback_bits: int = 48
    confirm_demand_samples: bool = False
    demand_live_piggyback: bool = False
    demand_overflow_hint: bool = False
    disable_slow_quotas: bool = False
    fragmented_topology: bool = False
    own_reserve_fraction: float = 0.15
    switch_margin_j: float = 0.002
    reference_gain: float = 0.3
    credit_share: float = 3.0
    ch_role_gain: float = 2.4
    debt_decay: float = 0.008
    max_service_debt: float | None = 10.0
    num_clusters: int | None = None
    demand_short_grant_ttl: int | None = None
    demand_ttl_hysteresis: bool = False
    relay_cost_aware_ttl: bool = False
    selective_grant_refresh: bool = False
    topology_entry_bits: int = 16
    quota_entry_bits: int = 16
    epoch_sync_ext_bits: int = 24
    alert_retry_cooldown: int = 4
    bs_dead_timeout: int = 40
    pb_ack_fail_limit: int = 2
    pb_fallback_cooldown: int = 8
    survival_battery_ratio: float = 0.15
    survival_quota_j: float = 0.015
    exp_backoff_base: int = 4
    exp_backoff_cap: int = 32
    healthy_backoff_ratio: float = 0.22
    healthy_fallback_backoff_cap: int = 4

    def __post_init__(self) -> None:
        short_ttl = self.demand_short_grant_ttl
        if short_ttl is not None and (
            type(short_ttl) is not int or not 0 < short_ttl < self.grant_ttl
            or not (self.demand_aware_grants and self.demand_overflow_hint)
        ):
            raise ValueError("A shorter demand TTL requires demand-aware grants and overflow hints")
        if self.demand_ttl_hysteresis and short_ttl is None:
            raise ValueError("Demand TTL hysteresis requires a shorter grant TTL")
        if self.relay_cost_aware_ttl and (short_ttl is None or self.demand_ttl_hysteresis):
            raise ValueError("Route-cost-based TTL selection requires a short TTL and its own startup rule")


def core_et_default_config() -> ProtocolConfig:
    """Return the TMC-manuscript default CoRe-ET protocol configuration."""
    return ProtocolConfig(
        demand_aware_grants=True,
        disable_slow_quotas=True,
        demand_feedback_bits=16,
        confirm_demand_samples=True,
        bill_sensitivity_per_j=0.0,
        fragmented_topology=True,
        demand_live_piggyback=True,
        demand_overflow_hint=True,
    )


@dataclass
class ExogenousTraces:
    positions: list[tuple[float, float]]
    harvests: list[list[float]]  # [node][round]
    tasks_per_round: list[list[tuple[int, int, int]]]  # [round] -> [(src, bits, tid)]
    spatial_factors: list[float]


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    l_exp = math.exp(-lam)
    k = 0
    p = 1.0
    while p > l_exp:
        k += 1
        p *= rng.random()
    return k - 1


def generate_exogenous_traces(scenario: NetworkScenario, seed: int) -> ExogenousTraces:
    """Create reproducible topology, harvest, and task streams shared across all methods."""
    topo_rng = random.Random(2000 + seed)
    positions = [
        (topo_rng.uniform(0.0, scenario.field_size_m), topo_rng.uniform(0.0, scenario.field_size_m))
        for _ in range(scenario.num_nodes)
    ]

    solar_rng = random.Random(1000 + seed)
    spatial_rng = random.Random(51000 + seed)
    spatial_factors = [spatial_rng.uniform(0.45, 0.95) for _ in range(scenario.num_nodes)]

    rounds_per_day = 1440
    sunrise = 360
    sunset = 1080
    panel_area = 0.01
    efficiency = 0.20
    seconds_per_round = 60.0

    base_trace: list[float] = []
    if scenario.harvest_source == "nsrdb":
        if not scenario.nsrdb_ghi:
            raise ValueError("nsrdb_ghi must be provided when harvest_source='nsrdb'")
        ghi_len = len(scenario.nsrdb_ghi)
        for t in range(scenario.total_rounds):
            ghi = scenario.nsrdb_ghi[(scenario.nsrdb_start_idx + t) % ghi_len]
            energy = ghi * panel_area * efficiency * seconds_per_round * scenario.harvest_scale_factor
            base_trace.append(max(0.0, energy))
    else:
        for t in range(scenario.total_rounds):
            tod = t % rounds_per_day
            if sunrise <= tod < sunset:
                prog = (tod - sunrise) / (sunset - sunrise)
                base_irr = 800.0 * math.sin(prog * math.pi)
                weather = min(1.5, max(0.3, solar_rng.gauss(1.0, 0.25)))
                irr = base_irr * weather
            else:
                irr = 0.0
            e = irr * panel_area * efficiency * seconds_per_round * scenario.harvest_scale_factor
            base_trace.append(max(0.0, e))

    harvests: list[list[float]] = []
    for i in range(scenario.num_nodes):
        row = [base_trace[t] * spatial_factors[i] for t in range(scenario.total_rounds)]
        harvests.append(row)

    if scenario.regime_shift_round is not None:
        r_shift = scenario.regime_shift_round
        if scenario.regime_harvest_scale != 1.0:
            for i in range(scenario.num_nodes):
                for t in range(r_shift, scenario.total_rounds):
                    harvests[i][t] *= scenario.regime_harvest_scale
        if scenario.regime_reshuffle:
            perm = list(range(scenario.num_nodes))
            random.Random(70000 + seed).shuffle(perm)
            shifted = [list(harvests[perm[i]][r_shift:]) for i in range(scenario.num_nodes)]
            for i in range(scenario.num_nodes):
                harvests[i][r_shift:] = shifted[i]

    task_rng = random.Random(101000 + seed)
    tasks_per_round: list[list[tuple[int, int, int]]] = []
    tid = 0
    b_min, b_max = scenario.data_size_range
    rate = scenario.arrival_rate
    farthest = sorted(range(scenario.num_nodes), key=lambda i: -math.dist(positions[i], scenario.bs_position))
    if scenario.hotspot_mode == "relay_corridor":
        far_pool = farthest[:int(0.70 * scenario.num_nodes)]
        near_pool = farthest[int(0.70 * scenario.num_nodes):]
        far_by_x = sorted(far_pool, key=lambda idx: (int(positions[idx][0] // 25), positions[idx][1]))
        n_hot = max(1, round(scenario.hotspot_fraction * scenario.num_nodes))
        stride = max(2, len(far_by_x) // n_hot)
        hotspots = set(far_by_x[::stride])
        if scenario.corridor_ch_harvest_boost != 1.0:
            for idx in near_pool:
                harvests[idx] = [h * scenario.corridor_ch_harvest_boost for h in harvests[idx]]
        if scenario.hotspot_harvest_boost != 1.0:
            for idx in hotspots:
                harvests[idx] = [h * scenario.hotspot_harvest_boost for h in harvests[idx]]
    else:
        hotspots = set(farthest[:round(scenario.hotspot_fraction * scenario.num_nodes)])
    for t in range(scenario.total_rounds):
        if scenario.regime_shift_round is not None and t == scenario.regime_shift_round:
            rate = scenario.arrival_rate * scenario.regime_arrival_mult
        r_tasks: list[tuple[int, int, int]] = []
        for i in range(scenario.num_nodes):
            k = _poisson(task_rng, rate * scenario.hotspot_multiplier if i in hotspots else rate)
            for _ in range(k):
                bits = task_rng.randint(b_min, b_max)
                r_tasks.append((i, bits, tid))
                tid += 1
        tasks_per_round.append(r_tasks)

    return ExogenousTraces(positions, harvests, tasks_per_round, spatial_factors)


def _node_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


VALID_METHODS = ("CoRe-ET", "CoRe-ET-Uniform", "CoRe-ET-SharedPool")


def run_protocol_episode(
    method: str,
    scenario: NetworkScenario,
    traces: ExogenousTraces,
    proto: ProtocolConfig | None = None,
    *,
    seed: int = 0,
    radio: RadioModel | None = None,
    round_observer: Callable[[dict[str, Any]], None] | None = None,
    theorem3_audit_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one CoRe-ET protocol or minimal grant-allocation control on shared exogenous traces."""
    reported_method = method
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {VALID_METHODS}")
    if method == "CoRe-ET-Uniform":
        method = "CoRe-ET"

    cfg = proto or ProtocolConfig()
    weighted_grants = reported_method != "CoRe-ET-Uniform" and cfg.weighted_relay_grants
    sample_demand = cfg.demand_aware_grants and reported_method not in (
        "CoRe-ET-Uniform",
        "CoRe-ET-SharedPool",
    )
    demand_short_ttl = cfg.demand_short_grant_ttl if reported_method == "CoRe-ET" else None
    demand_bits = cfg.demand_feedback_bits
    outstanding_demand: dict[str, tuple[int, int]] = {}
    demand_samples_sent = 0
    demand_requests: dict[str, int] = {}
    previous_demand: dict[str, tuple[int, int]] = {}
    live_demand_reported: dict[str, int] = {}
    demand_hint_armed_grant: dict[str, str] = {}
    pending_demand_hints: list[tuple[int, str, str, str]] = []
    demand_hints_sent = 0
    demand_samples_received = 0
    rm = radio or RadioModel()
    n = scenario.num_nodes
    t_start = time.perf_counter()
    rng = random.Random(900000 + seed)

    node_ids = [f"n{i}" for i in range(n)]
    positions = {node_ids[i]: traces.positions[i] for i in range(n)}
    capacities = {nid: scenario.capacity_j for nid in node_ids}
    bs_dists = {nid: _node_distance(positions[nid], scenario.bs_position) for nid in node_ids}

    location_path = _perturbed_sink_path(scenario, seed) if scenario.location_beacon_period else None
    location_sample: dict[str, tuple[int, float, float]] = {}
    location_frames_received = 0
    field = scenario.field_size_m
    field_distance_bound = {
        nid: math.hypot(max(x, field - x), max(y, field - y)) for nid, (x, y) in positions.items()
    }

    reserve = 0.0 if scenario.permanent_death else scenario.reserve_j
    ledgers = {nid: EnergyLedger(scenario.capacity_j, scenario.initial_j, reserve) for nid in node_ids}
    background_requested_j = 0.0
    background_escrow_j = scenario.background_reserve_slots * scenario.base_energy_per_round
    debt_decay = cfg.debt_decay
    max_debt = cfg.max_service_debt
    debts = {
        nid: ServiceDebt(scenario.target_completion, initial=1.0, decay=debt_decay, max_debt=max_debt)
        for nid in node_ids
    }
    alive_perm = {nid: True for nid in node_ids}
    fnd_round = scenario.total_rounds

    # Strictly isolated remote state at BS (never reads physical ledgers).
    cache = RemoteStateCache()
    bill_ref = BillReference(gain=cfg.reference_gain, initial_j=0.002)
    n_clusters = cfg.num_clusters if cfg.num_clusters is not None else max(3, n // 20)
    avg_bits = sum(scenario.data_size_range) // 2
    mean_bs_d = sum(bs_dists.values()) / max(1, len(bs_dists))
    est_cluster_load = (n / max(1, n_clusters)) * max(0.5, scenario.arrival_rate)
    est_ch_draw = min(
        0.012,
        max(
            0.0005,
            est_cluster_load
            * (rm.rx(avg_bits) + rm.tx(max(1, math.ceil(avg_bits * rm.aggregation_ratio)), mean_bs_d))
            + scenario.base_energy_per_round,
        ),
    )
    peak_nsrdb = max(scenario.nsrdb_ghi) if scenario.nsrdb_ghi else 1000.0
    est_max_harvest = max(
        1e-6,
        (peak_nsrdb if scenario.harvest_source == "nsrdb" else 1200.0)
        * 0.01 * 0.20 * 60.0 * scenario.harvest_scale_factor * 1.1,
    )
    slow = SlowCoordinator(
        num_clusters=n_clusters,
        radio=rm,
        avg_payload_bits=avg_bits,
        batch_header_bits=cfg.batch_header_bits,
        horizon_rounds=cfg.slow_period,
        max_harvest_j=est_max_harvest,
        max_consumption_j=est_ch_draw,
        ch_role_gain=cfg.ch_role_gain,
        switch_margin_j=cfg.switch_margin_j,
    )

    trigger = EventTrigger(
        max_silence_rounds=cfg.max_silence_rounds,
        energy_weight_per_j=cfg.energy_weight_per_j,
        margin=cfg.trigger_margin,
    )
    v_scale = cfg.energy_scale_j
    router = LocalRouter(rm, energy_scale_j=v_scale, batch_header_bits=cfg.batch_header_bits)

    # Local source-side tracking of confirmed reports, causal epoch view & delivered offers.
    last_confirmed_report: dict[str, StateReport | None] = {nid: None for nid in node_ids}
    report_seq: dict[str, int] = {nid: 0 for nid in node_ids}
    bs_epoch = -1
    bs_heads: list[str] = []
    bs_assignment: dict[str, str] = {}
    bs_source_credits: dict[str, SourceCredit] = {
        nid: SourceCredit(0, 0, cfg.slow_period, quota_j=0.05) for nid in node_ids
    }
    source_credits: dict[str, SourceCredit] = {
        nid: SourceCredit(0, 0, 1, quota_j=0.0) for nid in node_ids
    }
    node_known_epoch: dict[str, int] = {nid: -1 for nid in node_ids}
    node_known_head: dict[str, str | None] = {nid: None for nid in node_ids}
    node_known_ch_role: dict[str, bool] = {nid: False for nid in node_ids}
    node_known_cluster_size: dict[str, int] = {nid: 1 for nid in node_ids}
    node_known_bill_ref: dict[str, float] = {nid: bill_ref.value_j for nid in node_ids}
    ch_known_members: dict[str, list[str]] = {nid: [] for nid in node_ids}
    ch_causal_snapshot: dict[str, tuple[int, dict[str, SourceCredit], float]] = {}
    bs_synced_bill_ref: float = bill_ref.value_j
    bs_last_seen_round: dict[str, int] = {nid: 0 for nid in node_ids}
    bs_believed_alive: dict[str, bool] = {nid: True for nid in node_ids}
    quota_sync_cooldown_until: dict[str, int] = {nid: 0 for nid in node_ids}
    active_offers: dict[str, RelayOffer | None] = {nid: None for nid in node_ids}
    relay_ledgers: dict[str, RelayCreditLedger] = {}
    retired_relay_ledgers: list[RelayCreditLedger] = []
    latest_grants: dict[str, dict[str, RelayGrant]] = {}
    ch_shared_pool_grant: dict[str, RelayGrant] = {}
    last_beacon_battery: dict[str, float] = {}
    last_beacon_round: dict[str, int] = {}
    ch_adv_expiry: dict[str, dict[str, int]] = {}
    grant_probe_until: dict[str, int] = {}
    last_crit_checked_gen: dict[str, int] = {}
    last_topo_switch_round: int = 0
    last_failover_eval_round: int = 0
    ch_warn_active: dict[str, bool] = {nid: False for nid in node_ids}
    ch_warn_acked: dict[str, bool] = {nid: False for nid in node_ids}
    ch_emerg_active: dict[str, bool] = {nid: False for nid in node_ids}
    ch_emerg_acked: dict[str, bool] = {nid: False for nid in node_ids}
    ch_warn_cooldown_until: dict[str, int] = {nid: 0 for nid in node_ids}
    ch_emerg_cooldown_until: dict[str, int] = {nid: 0 for nid in node_ids}

    is_shared_pool = method == "CoRe-ET-SharedPool"
    use_credit_quotas = not cfg.disable_slow_quotas

    pb_unacked_streak: dict[str, int] = {nid: 0 for nid in node_ids}
    pb_fallback_until: dict[str, int] = {nid: 0 for nid in node_ids}
    standalone_fail_streak: dict[str, int] = {nid: 0 for nid in node_ids}
    standalone_backoff_until: dict[str, int] = {nid: 0 for nid in node_ids}
    quota_sync_fail_streak: dict[str, int] = {nid: 0 for nid in node_ids}
    pb_adaptive_fallbacks = 0
    local_pending_pb_timers: dict[str, list[tuple[int, int]]] = {nid: [] for nid in node_ids}
    uplink_grace = max(0, int(scenario.async_uplink_delay_rounds))

    def _confirm_report(nid: str, rep: StateReport) -> None:
        prev = last_confirmed_report[nid]
        if prev is None or rep.sequence > prev.sequence:
            last_confirmed_report[nid] = rep
            pb_unacked_streak[nid] = 0
            pb_fallback_until[nid] = 0
            standalone_fail_streak[nid] = 0
            standalone_backoff_until[nid] = 0
            if local_pending_pb_timers[nid]:
                local_pending_pb_timers[nid] = [
                    (dl_t, seq_p) for dl_t, seq_p in local_pending_pb_timers[nid]
                    if seq_p > rep.sequence
                ]

    async_queues: dict[str, list[tuple[int, int, int]]] = {nid: [] for nid in node_ids}
    pending_e2e_acks: list[tuple[int, str, int, StateReport | None, int]] = []
    pending_ch_uplinks: list[tuple[int, str, str, int, int, str, bool, StateReport | None, int, float, tuple[int, int] | None]] = []

    def _receive_demand(hid: str, source: str, sample: tuple[int, int] | None, now: int) -> None:
        nonlocal demand_samples_received
        if sample is not None and (demand_bits == 0 or ledgers[hid].pay(telemetry_rx=rm.rx(demand_bits))):
            if now - sample[0] <= 2 * cfg.grant_ttl + 2 and relay_ledgers[hid].record_demand(source, sample, now=now):
                demand_samples_received += 1

    source_drop_queue = 0
    queue_len_sum = 0
    unconstrained_credit = SourceCredit(0, 0, scenario.total_rounds + 1, quota_j=1e9)
    if not use_credit_quotas:
        source_credits = {nid: unconstrained_credit for nid in node_ids}
        bs_source_credits = {nid: unconstrained_credit for nid in node_ids}

    # Metrics.
    total_tasks = 0
    delivered_tasks = 0
    acked_tasks = 0
    per_source_offered = {nid: 0 for nid in node_ids}
    per_source_delivered = {nid: 0 for nid in node_ids}
    post_admission_refusals = 0
    pre_admission_ch_rejections = 0
    post_admission_batch_refusals = 0
    wasted_uplink_ch_j = 0.0
    grant_mismatch_drops = 0
    in_flight_expired_drops = 0
    source_drop_dead = 0
    source_drop_score = 0
    source_drop_credit = 0
    source_drop_battery = 0
    link_loss_uplink = 0
    link_loss_downlink = 0
    control_messages = 0
    control_bytes = 0
    piggyback_reports = 0
    standalone_reports = 0
    beacons_sent = 0
    topology_switches = 0
    state_err_sum = 0.0
    state_age_sum = 0.0
    state_samples = 0
    interval_checks = 0
    interval_violations = 0
    interval_width_sum = 0.0
    score_proxy_sum = 0.0
    score_err_true_sum = 0.0
    score_err_source_sum = 0.0
    score_err_local_route_sum = 0.0
    score_route_gap_sum = 0.0
    score_proxy_dominates_cnt = 0
    score_proxy_joint_dom_cnt = 0
    score_audit_samples = 0
    ch_feasible_samples = 0
    ch_bs_score_margin_sum = 0.0
    ch_bs_margin_samples = 0
    min_ch_bs_score_margin = float("inf")
    route_rank_flips = 0
    route_choice_flips = 0
    route_flip_energy_penalty_j = 0.0
    admitted_ch_packets = 0
    rej_pool_insufficient = 0
    rej_grant_missing_or_revoked = 0
    rej_grant_expired = 0
    rej_duplicate = 0
    tx_ch_attempts = 0
    tx_bs_attempts = 0
    source_drop_no_grant = 0
    last_score_proxy: dict[str, float] = {nid: 0.0 for nid in node_ids}
    held_energy_sum = 0.0
    alert_warn_triggers = 0
    alert_emerg_triggers = 0
    alert_emerg_failover_triggers = 0
    trig_cause_bootstrap = 0
    trig_cause_score_error = 0
    trig_cause_timeout = 0
    trig_cause_critical = 0
    trig_cause_ack_escalation = 0
    trig_cause_quota_sync = 0
    trig_suppressed_backoff = 0
    trig_suppressed_survival = 0
    background_energy = 0.0
    cpu_energy = 0.0
    total_harvested = 0.0
    pre_switch_tasks = 0
    pre_switch_deliv = 0
    post_switch_tasks = 0
    post_switch_deliv = 0

    last_topology_entries: dict[str, tuple[str | None, SourceCredit | None]] = {}
    received_table_epoch = dict.fromkeys(node_ids, -1)
    boot_relay_holdoff: dict[str, int] = {}
    boot_pending_acks: dict[str, dict[int, int]] = {}
    boot_relay_drops = 0
    boot_relay_released_j = 0.0
    topology_fragments_received = 0
    topology_frames_paid = 0
    topology_max_msdu = 0

    def _ack_from_current_session(nid: str, tid: int) -> bool:
        current = nid not in boot_pending_acks or boot_pending_acks[nid].pop(tid, None) is not None
        outstanding = outstanding_demand.get(nid)
        if current and outstanding is not None and outstanding[0] == tid:
            outstanding_demand.pop(nid)
            previous_demand.pop(nid, None)
        return current

    def _local_price(nid: str) -> float:
        return lyapunov_energy_price(
            ledgers[nid].battery_j,
            ledgers[nid].capacity_j,
            base_price=1.0,
            scarcity_gain=cfg.scarcity_gain,
            target_ratio=cfg.target_battery_ratio,
        )

    def _local_bs_distance(nid: str, now: int, ttl: int = 0) -> float:
        if location_path is None:
            return bs_dists[nid] + max(0.0, scenario.mobile_sink_speed_m_per_round) * ttl
        if nid not in location_sample:
            return field_distance_bound[nid]
        sample_round, distance, speed = location_sample[nid]
        return min(field_distance_bound[nid], distance + math.sqrt(2) * 0.005 + speed * (now - sample_round + ttl))

    def _apply_node_epoch_sync(nid: str, *, clear_stale_offer: bool = True,
                               include_cluster_snapshot: bool = False) -> None:
        old_h = node_known_head.get(nid)
        new_h = bs_assignment.get(nid)
        node_known_epoch[nid] = bs_epoch
        if include_cluster_snapshot or nid not in bs_heads:
            received_table_epoch[nid] = bs_epoch
        node_known_head[nid] = new_h
        node_known_ch_role[nid] = (nid in bs_heads)
        node_known_bill_ref[nid] = bs_synced_bill_ref
        if nid in bs_source_credits:
            source_credits[nid] = bs_source_credits[nid]
            standalone_fail_streak[nid] = 0
            standalone_backoff_until[nid] = 0
            quota_sync_fail_streak[nid] = 0
        if include_cluster_snapshot:
            if nid in bs_heads:
                own_members = [m for m, h in bs_assignment.items() if h == nid]
                node_known_cluster_size[nid] = max(1, len(own_members))
                ch_known_members[nid] = list(own_members)
                ch_causal_snapshot[nid] = (
                    bs_epoch,
                    {
                        m: bs_source_credits[m]
                        for m in own_members
                        if m in bs_source_credits
                    },
                    bs_synced_bill_ref,
                )
            else:
                node_known_cluster_size[nid] = 1
                ch_known_members[nid] = []
                ch_causal_snapshot.pop(nid, None)
        elif nid not in bs_heads:
            node_known_cluster_size[nid] = 1
            ch_known_members[nid] = []
            ch_causal_snapshot.pop(nid, None)
        if clear_stale_offer and old_h != new_h:
            active_offers[nid] = None

    def _deliver_bs_epoch_update(bs_target_ids: list[str], t: int, *, topo_switched: bool) -> None:
        nonlocal bs_epoch, bs_synced_bill_ref, control_messages, control_bytes
        nonlocal topology_fragments_received, topology_frames_paid, topology_max_msdu
        bs_epoch += 1
        bs_synced_bill_ref = bill_ref.value_j
        if cfg.fragmented_topology:
            entries = {node: (bs_assignment.get(node), bs_source_credits.get(node))
                       for node in node_ids}
            full = not last_topology_entries or bs_epoch % 4 == 0
            changed = sum(full or entry != last_topology_entries.get(node)
                          for node, entry in entries.items())
            last_topology_entries.update(entries)
            # Eight bytes of epoch/fragment metadata and two bytes per encoded entry.
            # Charge the 17-byte PHY/MAC overhead on every attempted reception.
            fragment_sizes = [17 + 8 + 2 * min(54, changed - start)
                              for start in range(0, max(1, changed), 54)]
            topology_max_msdu = max(topology_max_msdu, max(fragment_sizes) - 17)
            bcast_missed_ch: set[str] = set(bs_heads)
            for nid in bs_target_ids:
                if not alive_perm.get(nid, False):
                    continue
                decoded_all = True
                for fragment, frame_bytes in enumerate(fragment_sizes):
                    if not ledgers[nid].pay(topology_rx=rm.rx(8 * frame_bytes)):
                        decoded_all = False
                        continue
                    control_messages += 1
                    control_bytes += frame_bytes
                    topology_frames_paid += 1
                    if not scenario.channel.transmit_succeeds(
                        rng, bs_dists[nid], contenders=1, is_control=True,
                        sample_key=(seed, t, f"BS->{nid}", "topo_fragment", f"ep{bs_epoch}:{nid}", fragment),
                    ):
                        decoded_all = False
                    else:
                        topology_fragments_received += 1
                if decoded_all and (full or received_table_epoch[nid] == bs_epoch - 1):
                    received_table_epoch[nid] = bs_epoch
                    _apply_node_epoch_sync(nid, clear_stale_offer=True, include_cluster_snapshot=True)
                    bcast_missed_ch.discard(nid)
            # MTU-bounded confirmation retry carrying each missed CH's cluster roster slice.
            for hid in bs_heads:
                if hid in bcast_missed_ch and bs_believed_alive.get(hid, True):
                    own_members = [m for m, h in bs_assignment.items() if h == hid]
                    retry_sizes = [17 + 8 + 2 * min(54, len(own_members) - start)
                                   for start in range(0, max(1, len(own_members)), 54)]
                    topology_max_msdu = max(topology_max_msdu, max(retry_sizes) - 17)
                    if not alive_perm.get(hid, False):
                        continue
                    retry_ok = True
                    for fragment, frame_bytes in enumerate(retry_sizes):
                        if not ledgers[hid].pay(topology_rx=rm.rx(8 * frame_bytes)):
                            retry_ok = False
                            continue
                        control_messages += 1
                        control_bytes += frame_bytes
                        topology_frames_paid += 1
                        if not scenario.channel.transmit_succeeds(
                            rng, bs_dists[hid], contenders=1, is_control=True,
                            sample_key=(seed, t, f"BS->{hid}", "topo_retry", f"ep{bs_epoch}:{hid}", fragment),
                        ):
                            retry_ok = False
                        else:
                            topology_fragments_received += 1
                    if retry_ok:
                        _apply_node_epoch_sync(
                            hid, clear_stale_offer=topo_switched, include_cluster_snapshot=True
                        )
            return
        entry_bits = cfg.topology_entry_bits if topo_switched else cfg.quota_entry_bits
        msg_bits = cfg.topology_bits + entry_bits * max(1, len(bs_target_ids))
        rx_cost = rm.rx(msg_bits)
        bcast_missed_ch = set(bs_heads)
        for nid in bs_target_ids:
            if not alive_perm.get(nid, False):
                continue
            if ledgers[nid].pay(topology_rx=rx_cost):
                control_messages += 1
                control_bytes += msg_bits // 8
                if scenario.channel.transmit_succeeds(
                    rng, bs_dists[nid], contenders=1, is_control=True,
                    sample_key=(seed, t, f"BS->{nid}", "topo_bcast", f"ep{bs_epoch}:{nid}", 0),
                ):
                    _apply_node_epoch_sync(
                        nid, clear_stale_offer=topo_switched, include_cluster_snapshot=True
                    )
                    bcast_missed_ch.discard(nid)
        for hid in bs_heads:
            if hid in bcast_missed_ch and bs_believed_alive.get(hid, True):
                own_members = [m for m, h in bs_assignment.items() if h == hid]
                retry_bits = cfg.topology_bits + cfg.quota_entry_bits * max(1, len(own_members))
                retry_cost = rm.rx(retry_bits)
                if alive_perm.get(hid, False) and ledgers[hid].pay(topology_rx=retry_cost):
                    control_messages += 1
                    control_bytes += retry_bits // 8
                    if scenario.channel.transmit_succeeds(
                        rng, bs_dists[hid], contenders=1, is_control=True,
                        sample_key=(seed, t, f"BS->{hid}", "topo_retry", f"ep{bs_epoch}:{hid}", 0),
                    ):
                        _apply_node_epoch_sync(
                            hid, clear_stale_offer=topo_switched, include_cluster_snapshot=True
                        )

    def _send_standalone_report(nid: str, t: int) -> bool:
        nonlocal control_messages, control_bytes, standalone_reports
        seq = report_seq[nid]
        sender_known_epoch = node_known_epoch[nid]
        tx_cost = rm.tx(cfg.report_bits, bs_dists[nid])
        if location_path is not None and not ledgers[nid].can_pay(rm.tx(cfg.report_bits, _local_bs_distance(nid, t))):
            return False
        if not ledgers[nid].pay(telemetry_tx=tx_cost):
            return False
        control_messages += 1
        control_bytes += cfg.report_bits // 8
        standalone_reports += 1
        if not scenario.channel.transmit_succeeds(
            rng, bs_dists[nid], is_control=True,
            sample_key=(seed, t, f"{nid}->BS", "report_ul", f"{nid}:{seq}", 0),
        ):
            report_seq[nid] += 1
            return False
        rep = StateReport(
            nid, seq, t, ledgers[nid].battery_j, ledgers[nid].capacity_j,
            ledgers[nid].spent_j, known_epoch=sender_known_epoch,
        )
        cache.receive(rep, arrived_round=t)
        bs_last_seen_round[nid] = t
        bs_believed_alive[nid] = True
        report_seq[nid] += 1
        # BS evaluates whether sender's reported epoch lags bs_epoch.
        needs_sync = bs_epoch >= 0 and (sender_known_epoch < bs_epoch)
        is_bs_ch_sync = needs_sync and (nid in bs_heads)
        if is_bs_ch_sync:
            own_members = [m for m, h in bs_assignment.items() if h == nid]
            ack_bits_total = cfg.ack_bits + cfg.topology_bits + cfg.quota_entry_bits * max(1, len(own_members))
        else:
            ack_bits_total = cfg.ack_bits + (cfg.epoch_sync_ext_bits if needs_sync else 0)
        ack_cost = rm.rx(ack_bits_total)
        # Report ACK from BS -> node (plus piggybacked epoch sync if lagging).
        if scenario.channel.transmit_succeeds(
            rng, bs_dists[nid], is_control=True,
            sample_key=(seed, t, f"BS->{nid}", "report_ack", f"{nid}:{seq}", 0),
        ):
            if ledgers[nid].pay(report_ack_rx=ack_cost):
                control_messages += 1
                control_bytes += ack_bits_total // 8
                _confirm_report(nid, rep)
                if rep.battery_j < 0.12 * capacities[nid]:
                    ch_emerg_acked[nid] = True
                    ch_warn_acked[nid] = True
                elif rep.battery_j < 0.18 * capacities[nid]:
                    ch_warn_acked[nid] = True
                ch_warn_cooldown_until[nid] = t
                ch_emerg_cooldown_until[nid] = t
                if needs_sync:
                    _apply_node_epoch_sync(
                        nid, clear_stale_offer=True, include_cluster_snapshot=is_bs_ch_sync
                    )
        return True

    def _issue_cluster_beacon(hid: str, members: list[str], t: int, *,
                              force_reset: bool = False,
                              refresh_price_on_drift: bool = False) -> None:
        nonlocal control_messages, control_bytes, beacons_sent
        if not alive_perm.get(hid, True):
            return
        if t < boot_relay_holdoff.get(hid, -1) or (hid in boot_relay_holdoff and node_known_epoch[hid] < 0):
            return
        if not node_known_ch_role.get(hid, False):
            return
        if hid not in relay_ledgers:
            relay_ledgers[hid] = RelayCreditLedger(
                hid, ledgers[hid], rm, bs_dists[hid], batch_header_bits=cfg.batch_header_bits,
                weighted=weighted_grants and not is_shared_pool,
            )
            if demand_short_ttl is not None and cfg.demand_ttl_hysteresis:
                grant_probe_until[hid] = t + cfg.grant_ttl
        r_ledger = relay_ledgers[hid]
        # CH acts strictly on its received member roster (never reads environment alive_perm[m]).
        other_members = [m for m in members if m != hid]
        if not other_members:
            return
        ch_latest = latest_grants.setdefault(hid, {})
        target_members: list[str] = []
        for m in other_members:
            if force_reset or refresh_price_on_drift:
                target_members.append(m)
            elif is_shared_pool:
                g_pool_chk = ch_shared_pool_grant.get(hid)
                if (
                    g_pool_chk is None
                    or t >= g_pool_chk.expires_round
                    or g_pool_chk.grant_id not in r_ledger._grants
                    or r_ledger.remaining(g_pool_chk.grant_id) <= cfg.grant_deplete_ratio * g_pool_chk.amount_j
                ):
                    target_members.append(m)
            else:
                g_old = ch_latest.get(m)
                if (
                    g_old is None
                    or t >= g_old.expires_round
                    or g_old.grant_id not in r_ledger._grants
                    or r_ledger.remaining(g_old.grant_id) <= cfg.grant_deplete_ratio * g_old.amount_j
                ):
                    target_members.append(m)
        if (
            cfg.selective_grant_refresh and reported_method == "CoRe-ET"
            and refresh_price_on_drift and not force_reset and not is_shared_pool
        ):
            healthy = {}
            for mid in target_members:
                grant = ch_latest.get(mid)
                if grant is not None and t < grant.expires_round:
                    remaining = r_ledger.remaining(grant.grant_id)
                    if remaining > cfg.grant_deplete_ratio * grant.amount_j:
                        healthy[mid] = (grant, remaining)
            if len(healthy) < len(target_members):
                # A debit on this grant proves that the member received it.
                # Keep price-only beacons and the recovery path for unused offers.
                confirmed = {mid for mid, (grant, remaining) in healthy.items()
                             if grant.amount_j - remaining > 1e-12}
                target_members = [mid for mid in target_members if mid not in confirmed]
        if not target_members:
            last_beacon_battery[hid] = ledgers[hid].battery_j
            last_beacon_round[hid] = t
            return

        ch_snap = ch_causal_snapshot.get(hid)
        has_epoch_sync = (ch_snap is not None) and (ch_snap[0] == node_known_epoch.get(hid, -1))
        sync_entry_bits = cfg.quota_entry_bits if has_epoch_sync else 0
        max_d = max(_node_distance(positions[hid], positions[m]) for m in target_members)
        beacon_bits = cfg.beacon_header_bits + len(target_members) * (cfg.grant_entry_bits + sync_entry_bits)
        tx_cost = rm.tx(beacon_bits, max_d)
        if not ledgers[hid].pay(grant_tx=tx_cost):
            return
        control_messages += 1
        control_bytes += beacon_bits // 8
        beacons_sent += 1

        reserve_floor = ledgers[hid].reserve_j
        usable_total = max(0.0, ledgers[hid].battery_j - reserve_floor)
        fair_share = (usable_total * cfg.grant_alloc_fraction) / len(other_members)
        ch_price = _local_price(hid)
        ttl = cfg.grant_ttl
        if cfg.adaptive_mobile_ttl and scenario.mobile_sink_speed_m_per_round > 0:
            ttl = max(
                cfg.mobile_ttl_min,
                min(cfg.grant_ttl, int(cfg.mobile_env_cap_m // scenario.mobile_sink_speed_m_per_round)),
            )
        hint_window = (3 if cfg.demand_ttl_hysteresis else 1) * cfg.grant_ttl
        pressure_members = other_members
        relay_dependent_roster = False
        if demand_short_ttl is not None and cfg.relay_cost_aware_ttl and scenario.mobile_sink_speed_m_per_round == 0:
            downlink_hold = rm.rx(avg_bits) + rm.packet_downstream_envelope(
                avg_bits, bs_dists[hid], cfg.batch_header_bits,
            )
            pressure_members = [
                mid for mid in other_members
                if rm.tx(avg_bits, bs_dists[mid]) >= 2 * (
                    rm.tx(avg_bits, _node_distance(positions[mid], positions[hid])) + downlink_hold
                )
            ]
            relay_dependent_roster = (
                4 * len(pressure_members) >= len(other_members)
                and fair_share <= demand_short_ttl * downlink_hold
            )
        if demand_short_ttl is not None and (
            t < grant_probe_until.get(hid, -1)
            or relay_dependent_roster
            or r_ledger.has_recent_overflow(pressure_members, now=t, within=hint_window)
        ):
            short_ttl = max(demand_short_ttl, uplink_grace + 1)
            if cfg.adaptive_mobile_ttl and scenario.mobile_sink_speed_m_per_round > 0:
                short_ttl = max(short_ttl, cfg.mobile_ttl_min)
            ttl = min(ttl, short_ttl)
        # Worst-case TTL mobility margin for mobile sink: guarantees zero post-admission refusal.
        r_ledger.bs_distance_m = bs_dists[hid]
        env_bs_dist = _local_bs_distance(hid, t, ttl)
        est_batch = max(1.0, len(other_members) * scenario.arrival_rate * 0.7)

        need_issue: list[str] = []
        reusable: dict[str, tuple[RelayGrant, float]] = {}
        shared_pool_grant_cur: RelayGrant | None = None
        shared_pool_rem_cur: float = 0.0
        if is_shared_pool:
            g_pool_old = ch_shared_pool_grant.get(hid)
            if (
                not force_reset
                and g_pool_old is not None
                and t < g_pool_old.expires_round
                and g_pool_old.grant_id in r_ledger._grants
                and r_ledger.remaining(g_pool_old.grant_id) > cfg.grant_deplete_ratio * g_pool_old.amount_j
            ):
                shared_pool_grant_cur = g_pool_old
                shared_pool_rem_cur = r_ledger.remaining(g_pool_old.grant_id)
            else:
                avail_pool = max(0.0, ledgers[hid].available_j * cfg.grant_alloc_fraction)
                pool_amount = min(usable_total * cfg.grant_alloc_fraction, avail_pool)
                if pool_amount > 1e-7:
                    shared_pool_grant_cur = r_ledger.issue(
                        hid, pool_amount, now=t, expires_round=t + ttl,
                        envelope_bs_distance_m=env_bs_dist,
                    )
                    if shared_pool_grant_cur is not None:
                        ch_shared_pool_grant[hid] = shared_pool_grant_cur
                        shared_pool_rem_cur = shared_pool_grant_cur.amount_j
        else:
            for mid in target_members:
                g_old = ch_latest.get(mid)
                if (
                    not force_reset
                    and g_old is not None
                    and t < g_old.expires_round
                    and g_old.grant_id in r_ledger._grants
                    and r_ledger.remaining(g_old.grant_id) > cfg.grant_deplete_ratio * g_old.amount_j
                ):
                    reusable[mid] = (g_old, r_ledger.remaining(g_old.grant_id))
                else:
                    need_issue.append(mid)

        avail_budget = max(0.0, ledgers[hid].available_j * cfg.grant_alloc_fraction)
        per_member = min(fair_share, avail_budget / len(need_issue)) if need_issue else 0.0
        weighted_amounts = {}
        if sample_demand and not is_shared_pool:
            nominal = rm.rx(avg_bits) + rm.packet_downstream_envelope(avg_bits, env_bs_dist, cfg.batch_header_bits)
            common_budget = min(avail_budget, fair_share * len(need_issue))
            weighted_amounts = r_ledger.demand_grant_amounts(
                need_issue, budget_j=common_budget, nominal_cost_j=nominal,
                now=t, max_age=2 * cfg.grant_ttl + 2,
            )
        elif weighted_grants and not is_shared_pool:
            weighted_amounts = r_ledger.weighted_grant_amounts(
                other_members, need_issue, available_budget_j=avail_budget,
                unrestricted_budget_j=usable_total * cfg.grant_alloc_fraction,
                nominal_cost_j=rm.rx(avg_bits) + rm.packet_downstream_envelope(
                    avg_bits, env_bs_dist, cfg.batch_header_bits,
                ),
            )

        adv_map = ch_adv_expiry.setdefault(hid, {})
        for mid in target_members:
            if is_shared_pool:
                if shared_pool_grant_cur is None:
                    continue
                grant = RelayGrant(
                    grant_id=shared_pool_grant_cur.grant_id,
                    relay_id=hid,
                    source_id=mid,
                    issued_round=shared_pool_grant_cur.issued_round,
                    expires_round=shared_pool_grant_cur.expires_round,
                    amount_j=shared_pool_grant_cur.amount_j,
                )
                offer_rem = shared_pool_rem_cur
                ch_latest[mid] = shared_pool_grant_cur
            elif mid in reusable:
                grant, offer_rem = reusable[mid]
            else:
                amount = weighted_amounts.get(mid, per_member)
                if amount <= 1e-7:
                    continue
                grant = r_ledger.issue(
                    mid, amount, now=t, expires_round=t + ttl,
                    envelope_bs_distance_m=env_bs_dist,
                )
                if grant is None:
                    continue
                offer_rem = grant.amount_j
                ch_latest[mid] = grant
            adv_map[mid] = t + ttl
            if not alive_perm.get(mid, False):
                continue
            d_mc = _node_distance(positions[mid], positions[hid])
            rx_cost = rm.rx(beacon_bits)
            if not ledgers[mid].pay(grant_rx=rx_cost):
                continue
            control_messages += 1
            control_bytes += beacon_bits // 8
            if not scenario.channel.transmit_succeeds(
                rng, d_mc, is_control=True,
                sample_key=(seed, t, f"{hid}->{mid}", "beacon", f"{hid}:{t}:{mid}", 0),
            ):
                continue
            if has_epoch_sync and ch_snap is not None:
                snap_ep, snap_credits, snap_bill_ref = ch_snap
                if node_known_epoch.get(mid, -1) < snap_ep:
                    old_h = node_known_head.get(mid)
                    node_known_epoch[mid] = snap_ep
                    if mid != hid:
                        received_table_epoch[mid] = max(received_table_epoch.get(mid, -1), snap_ep)
                    node_known_head[mid] = hid
                    node_known_ch_role[mid] = (mid == hid)
                    node_known_cluster_size[mid] = 1
                    node_known_bill_ref[mid] = snap_bill_ref
                    if mid in snap_credits:
                        source_credits[mid] = snap_credits[mid]
                    if old_h != hid:
                        active_offers[mid] = None
            if node_known_head.get(mid) == hid:
                prev_offer = active_offers[mid]
                if sample_demand and (prev_offer is None or prev_offer.grant.grant_id != grant.grant_id):
                    count = demand_requests.pop(mid, 0)
                    outstanding_demand.pop(mid, None)
                    live_demand_reported.pop(mid, None)
                    if prev_offer is not None and prev_offer.grant.relay_id == hid:
                        previous_demand[mid] = (t, count)
                    else:
                        previous_demand.pop(mid, None)
                safe_rem = (
                    min(offer_rem, prev_offer.remaining_j)
                    if (prev_offer is not None and prev_offer.grant.grant_id == grant.grant_id)
                    else offer_rem
                )
                active_offers[mid] = RelayOffer(
                    grant=grant,
                    received_round=t,
                    remaining_j=safe_rem,
                    source_distance_m=d_mc,
                    bs_distance_m=r_ledger._grant_env_dist.get(grant.grant_id, env_bs_dist),
                    energy_price=ch_price,
                    expected_batch_size=est_batch,
                )
        last_beacon_battery[hid] = ledgers[hid].battery_j
        last_beacon_round[hid] = t

    for t in range(scenario.total_rounds):
        cur_bs_pos = location_path[t] if location_path is not None else bs_position_at(scenario, t)
        if scenario.mobile_sink_speed_m_per_round > 0.0:
            bs_dists = {nid: _node_distance(positions[nid], cur_bs_pos) for nid in node_ids}
        if theorem3_audit_rows is not None:
            t3_start_b = {nid: ledgers[nid].battery_j for nid in node_ids}
            t3_start_z = {nid: debts[nid].value for nid in node_ids}
            t3_start_spent = {nid: ledgers[nid].spent_j for nid in node_ids}
            t3_start_ctrl = {
                nid: sum(
                    ledgers[nid].expenditure.get(k, 0.0)
                    for k in ("telemetry_tx", "telemetry_rx", "report_ack_rx", "grant_tx", "grant_rx", "topology_rx", "location_rx")
                )
                for nid in node_ids
            }
            t3_start_deliv = dict(per_source_delivered)
            t3_harvest_acc: dict[str, float] = {nid: 0.0 for nid in node_ids}
            t3_packet_records: dict[int, dict[str, Any]] = {}

        # 1. Harvest & expire previous grants/pending holds.
        for idx, nid in enumerate(node_ids):
            if alive_perm[nid]:
                h_acc_nid = ledgers[nid].harvest(traces.harvests[idx][t])
                total_harvested += h_acc_nid
                if theorem3_audit_rows is not None:
                    t3_harvest_acc[nid] = h_acc_nid
        for r_ledger in relay_ledgers.values():
            r_ledger.expire(t)

        if scenario.background_priority:
            for nid in node_ids:
                if alive_perm[nid]:
                    background_requested_j += scenario.base_energy_per_round
                    ledgers[nid].pay_background(scenario.base_energy_per_round, background_escrow_j)

        if scenario.cold_start is not None and t == scenario.cold_start[1]:
            nid = node_ids[scenario.cold_start[0]]
            max_ttl = max(cfg.grant_ttl, cfg.slow_period)
            boot_relay_holdoff[nid] = t + math.ceil(max_ttl * (1 + 4 * 40e-6)) + uplink_grace
            boot_pending_acks[nid] = {}
            old_ledger = relay_ledgers.pop(nid, None)
            if old_ledger is not None:
                boot_relay_released_j += old_ledger.active_held_j()
                old_ledger.discard_on_power_loss()
                retired_relay_ledgers.append(old_ledger)
            active_offers[nid] = None
            previous_demand.pop(nid, None)
            outstanding_demand.pop(nid, None)
            demand_requests.pop(nid, None)
            live_demand_reported.pop(nid, None)
            demand_hint_armed_grant.pop(nid, None)
            latest_grants.pop(nid, None)
            ch_shared_pool_grant.pop(nid, None)
            last_beacon_battery.pop(nid, None)
            last_beacon_round.pop(nid, None)
            ch_adv_expiry.pop(nid, None)
            ch_causal_snapshot.pop(nid, None)
            ch_known_members[nid] = []
            node_known_epoch[nid] = -1
            received_table_epoch[nid] = -1
            node_known_head[nid] = None
            node_known_ch_role[nid] = False
            node_known_cluster_size[nid] = 1
            source_credits[nid] = SourceCredit(0, t, t + 1, quota_j=0.0)
            debts[nid] = ServiceDebt(scenario.target_completion, initial=1.0, decay=debt_decay, max_debt=max_debt)
            location_sample.pop(nid, None)
            last_confirmed_report[nid] = None
            local_pending_pb_timers[nid].clear()
            async_queues[nid].clear()

        active_ids = [nid for nid in node_ids if alive_perm[nid]]
        for nid, awaiting in boot_pending_acks.items():
            boot_pending_acks[nid] = {tid: expiry for tid, expiry in awaiting.items() if expiry >= t}
        if location_path is not None and t % scenario.location_beacon_period == 0:
            speed_cm = math.ceil(scenario.mobile_sink_speed_m_per_round * 100)
            loc_msg = struct.pack("<4H", (t // scenario.location_beacon_period) % 65536,
                                  round(cur_bs_pos[0] * 100), round(cur_bs_pos[1] * 100), speed_cm)
            for nid in active_ids:
                if not ledgers[nid].pay(location_rx=rm.rx(8 * len(loc_msg))):
                    continue
                control_messages += 1
                control_bytes += len(loc_msg)
                if scenario.channel.transmit_succeeds(
                    rng, bs_dists[nid], is_control=True,
                    sample_key=(seed, t, f"BS->{nid}", "location", str(t), 0),
                ):
                    _, x_cm, y_cm, vmax_cm = struct.unpack("<4H", loc_msg)
                    distance = _node_distance(positions[nid], (x_cm / 100, y_cm / 100))
                    location_sample[nid] = (t, distance, vmax_cm / 100)
                    location_frames_received += 1

        local_acked_by_node: dict[str, int] = {nid: 0 for nid in node_ids}
        if scenario.async_queue_mode and pending_e2e_acks:
            still_pending: list[tuple[int, str, int, StateReport | None, int]] = []
            for arrive_r, src_id, pkt_tid, pb_rep_p, src_ep_p in pending_e2e_acks:
                if arrive_r > t:
                    still_pending.append((arrive_r, src_id, pkt_tid, pb_rep_p, src_ep_p))
                    continue
                if not alive_perm.get(src_id, False):
                    continue
                needs_sync_p = (bs_epoch >= 0) and (src_ep_p < bs_epoch)
                ack_data_cost_p = rm.rx(cfg.ack_bits)
                ack_sync_cost_p = rm.rx(cfg.epoch_sync_ext_bits) if needs_sync_p else 0.0
                dl_ok_p = scenario.channel.transmit_succeeds(
                    rng, bs_dists[src_id], contenders=1, is_control=True,
                    sample_key=(seed, t, f"BS->{src_id}", "async_e2e_ack", f"p{pkt_tid}", 0),
                )
                if dl_ok_p and ledgers[src_id].pay(delivery_ack_rx=ack_data_cost_p, topology_rx=ack_sync_cost_p):
                    if not _ack_from_current_session(src_id, pkt_tid):
                        continue
                    local_acked_by_node[src_id] += 1
                    acked_tasks += 1
                    if pb_rep_p is not None:
                        _confirm_report(src_id, pb_rep_p)
                    if needs_sync_p:
                        control_messages += 1
                        control_bytes += cfg.epoch_sync_ext_bits // 8
                        _apply_node_epoch_sync(src_id, clear_stale_offer=True)
            pending_e2e_acks = still_pending

        tasks_by_node: dict[str, list[tuple[int, int]]] = {nid: [] for nid in node_ids}
        for src_idx, bits, tid in traces.tasks_per_round[t]:
            nid = node_ids[src_idx]
            total_tasks += 1
            per_source_offered[nid] += 1
            if scenario.regime_shift_round is not None:
                if t < scenario.regime_shift_round:
                    pre_switch_tasks += 1
                else:
                    post_switch_tasks += 1
            if not alive_perm[nid]:
                source_drop_dead += 1
            else:
                tasks_by_node[nid].append((bits, tid))
                if scenario.async_queue_mode:
                    if len(async_queues[nid]) < scenario.max_queue_size:
                        async_queues[nid].append((bits, tid, t))
                    else:
                        source_drop_queue += 1
        if scenario.async_queue_mode:
            queue_len_sum += sum(len(q) for q in async_queues.values()) / max(1, len(node_ids))

        # 2. Slow coordination / initial topology setup.
        need_piggyback: dict[str, bool] = {nid: False for nid in active_ids}
        round_trigger_reasons: dict[str, str] = {}
        round_trigger_channels: dict[str, str] = {}
        round_route_actions: dict[str, list[str]] = {}
        round_start_spent: dict[str, float] = {nid: ledgers[nid].spent_j for nid in node_ids} if round_observer is not None else {}

        if t == 0:
            for nid in active_ids:
                _send_standalone_report(nid, t)
            bs_active_ids = list(node_ids)
            heads, assignment, _ = slow.coordinate_topology(
                active_ids=bs_active_ids, positions=positions, bs_pos=cur_bs_pos,
                cache=cache, now=t, capacities=capacities,
                topology_msg_bits=cfg.topology_bits, use_hysteresis=False,
            )
            bs_heads = list(heads)
            bs_assignment = dict(assignment)
            if not use_credit_quotas:
                bs_source_credits = {nid: unconstrained_credit for nid in bs_active_ids}
            else:
                bs_source_credits = {
                    nid: SourceCredit(0, 0, cfg.slow_period, quota_j=0.05) for nid in bs_active_ids
                }
            _deliver_bs_epoch_update(bs_active_ids, t, topo_switched=True)
            for hid in node_ids:
                if alive_perm.get(hid, False) and node_known_ch_role.get(hid, False):
                    _issue_cluster_beacon(hid, ch_known_members.get(hid, []), t)
        else:
            # Check per-node state reporting before or via piggyback (using strictly local state!).
            for nid in active_ids:
                last_rep = last_confirmed_report[nid]
                last_gen = last_rep.generated_round if last_rep is not None else None
                has_task = len(tasks_by_node[nid]) > 0
                is_ch = node_known_ch_role[nid]
                bat_j = ledgers[nid].battery_j
                cap_j = ledgers[nid].capacity_j
                if not is_ch:
                    ch_warn_active[nid] = False
                    ch_warn_acked[nid] = False
                    ch_emerg_active[nid] = False
                    ch_emerg_acked[nid] = False
                    warn_crit = False
                    emerg_crit = False
                else:
                    if ch_warn_active[nid] and bat_j >= 0.20 * cap_j:
                        ch_warn_active[nid] = False
                        ch_warn_acked[nid] = False
                    if ch_emerg_active[nid] and bat_j >= 0.15 * cap_j:
                        ch_emerg_active[nid] = False
                        ch_emerg_acked[nid] = False
                    emerg_crit = False
                    warn_crit = False
                    if bat_j < 0.12 * cap_j:
                        ch_emerg_active[nid] = True
                        ch_warn_active[nid] = True
                        if not ch_emerg_acked[nid] and t >= ch_emerg_cooldown_until[nid]:
                            emerg_crit = True
                    elif bat_j < 0.18 * cap_j:
                        ch_warn_active[nid] = True
                        if not ch_warn_acked[nid] and t >= ch_warn_cooldown_until[nid]:
                            warn_crit = True

                sent_or_queued = False
                in_survival = (not is_ch) and (bat_j < cfg.survival_battery_ratio * cap_j)
                if in_survival and use_credit_quotas and t >= source_credits[nid].expires_round:
                    source_credits[nid] = SourceCredit(
                        max(0, node_known_epoch[nid]),
                        t,
                        t + cfg.slow_period,
                        quota_j=cfg.survival_quota_j,
                    )
                cached_b = last_rep.battery_j if last_rep is not None else 0.0
                cached_bill = last_rep.cumulative_bill_j if last_rep is not None else 0.0
                c_size = node_known_cluster_size[nid] if is_ch else 1
                typ_tx = rm.tx(avg_bits, _local_bs_distance(nid, t))
                err_proxy = compute_score_error_proxy(
                    battery_j=bat_j,
                    cached_battery_j=cached_b,
                    cumulative_bill_j=ledgers[nid].spent_j,
                    cached_bill_j=cached_bill,
                    scarcity_gain_per_j2=cfg.scarcity_gain / (cfg.energy_scale_j * cap_j),
                    typical_tx_cost_j=typ_tx,
                    bill_sensitivity_per_j=cfg.bill_sensitivity_per_j,
                    bill_reference_j=max(node_known_bill_ref[nid], 0.005),
                    is_cluster_head=is_ch,
                    cluster_size=c_size,
                )
                last_score_proxy[nid] = err_proxy
                crit = emerg_crit or warn_crit
                rep_cost = rm.tx(cfg.report_bits, _local_bs_distance(nid, t)) + rm.rx(cfg.ack_bits)
                quota_expired_local = (
                    use_credit_quotas
                    and (
                        t >= source_credits[nid].expires_round
                        or node_known_head[nid] is None
                        or node_known_epoch[nid] < 0
                    )
                )
                in_pb_fallback = t < pb_fallback_until[nid]
                p_dir = scenario.channel.link_success_prob(_local_bs_distance(nid, t))
                low_dir_link = (
                    (not is_ch)
                    and (not use_credit_quotas)
                    and (last_rep is not None)
                    and (p_dir < 0.5)
                    and (node_known_head[nid] is not None)
                )
                if in_survival or low_dir_link:
                    allow_pb_now = has_task
                else:
                    # Causal backoff: send at most one standalone probe per backoff window on ACK loss;
                    # never queue dead-letter piggyback when local quota has expired.
                    allow_pb_now = (
                        has_task
                        and (not quota_expired_local)
                        and ((not in_pb_fallback) or (t < standalone_backoff_until[nid]))
                    )
                pb_cost = rm.tx(cfg.piggyback_bits, _local_bs_distance(nid, t)) if allow_pb_now else None
                dec = trigger.decide(
                    now=t,
                    last_confirmed_generation=last_gen,
                    score_error_proxy=err_proxy,
                    report_cost_j=rep_cost,
                    critical=crit,
                    piggyback_cost_j=pb_cost,
                )
                round_trigger_reasons[nid] = dec.reason
                round_trigger_channels[nid] = dec.channel if dec.send else "none"
                if dec.send:
                    if crit:
                        if emerg_crit:
                            alert_emerg_triggers += 1
                        else:
                            alert_warn_triggers += 1
                        trig_cause_critical += 1
                        _send_standalone_report(nid, t)
                        if last_confirmed_report[nid] is None or last_confirmed_report[nid].generated_round != t:
                            if emerg_crit:
                                ch_emerg_cooldown_until[nid] = t + cfg.alert_retry_cooldown
                            if warn_crit:
                                ch_warn_cooldown_until[nid] = t + cfg.alert_retry_cooldown
                        sent_or_queued = True
                    elif dec.channel == "piggyback" and allow_pb_now:
                        need_piggyback[nid] = True
                        if dec.reason == "bootstrap":
                            trig_cause_bootstrap += 1
                        elif dec.reason == "timeout":
                            trig_cause_timeout += 1
                        else:
                            trig_cause_score_error += 1
                        sent_or_queued = True
                    else:
                        # Non-critical standalone report: enforce survival gate, link gate, and exponential backoff.
                        survival_suppress = (
                            in_survival
                            and (last_rep is not None)
                            and ((not use_credit_quotas) or (t - last_gen < 2 * cfg.max_silence_rounds))
                        )
                        low_link_suppress = low_dir_link and (t - last_gen < 4 * cfg.max_silence_rounds)
                        if survival_suppress or low_link_suppress:
                            trig_suppressed_survival += 1
                            round_trigger_channels[nid] = "none"
                        elif t < standalone_backoff_until[nid]:
                            trig_suppressed_backoff += 1
                            round_trigger_channels[nid] = "none"
                        else:
                            if in_pb_fallback and has_task and not quota_expired_local:
                                trig_cause_ack_escalation += 1
                            elif dec.reason == "bootstrap":
                                trig_cause_bootstrap += 1
                            elif dec.reason == "timeout":
                                trig_cause_timeout += 1
                            else:
                                trig_cause_score_error += 1
                            _send_standalone_report(nid, t)
                            if (
                                last_confirmed_report[nid] is None
                                or last_confirmed_report[nid].generated_round != t
                            ):
                                standalone_fail_streak[nid] += 1
                                healthy_bat = bat_j >= cfg.healthy_backoff_ratio * cap_j
                                if low_dir_link:
                                    tau_bo = min(64, 8 * (2 ** (standalone_fail_streak[nid] - 1)))
                                elif use_credit_quotas and healthy_bat and in_pb_fallback:
                                    tau_bo = min(
                                        cfg.healthy_fallback_backoff_cap,
                                        2 ** (standalone_fail_streak[nid] - 1),
                                    )
                                else:
                                    tau_bo = min(
                                        cfg.exp_backoff_cap,
                                        cfg.exp_backoff_base * (2 ** (standalone_fail_streak[nid] - 1)),
                                    )
                                standalone_backoff_until[nid] = t + tau_bo
                            sent_or_queued = True

                # Self-healing causal poll driven strictly by locally observable expiry / missing assignment.
                if (
                    not sent_or_queued
                    and use_credit_quotas
                    and (
                        t >= source_credits[nid].expires_round
                        or node_known_head[nid] is None
                        or node_known_epoch[nid] < 0
                    )
                    and t >= quota_sync_cooldown_until[nid]
                ):
                    if in_survival:
                        trig_suppressed_survival += 1
                    else:
                        _send_standalone_report(nid, t)
                        trig_cause_quota_sync += 1
                        sync_cd = 2 if (bat_j >= cfg.healthy_backoff_ratio * cap_j) else cfg.alert_retry_cooldown
                        quota_sync_cooldown_until[nid] = t + sync_cd
                        round_trigger_reasons[nid] = "quota_sync"
                        round_trigger_channels[nid] = "standalone"

            # BS causal liveness view: exclude permanently silent nodes only after bs_dead_timeout.
            if scenario.permanent_death:
                for nid in node_ids:
                    if bs_believed_alive[nid] and (t - bs_last_seen_round[nid] >= cfg.bs_dead_timeout):
                        bs_believed_alive[nid] = False
            bs_active_ids = [nid for nid in node_ids if bs_believed_alive[nid]]

            # Check whether an active CH has an unseen critical low-battery (<12%) report in BS cache.
            ch_critical_reported = False
            if (t - last_topo_switch_round) >= cfg.min_switch_interval and (t - last_failover_eval_round) >= 5:
                for hid in slow.current_heads:
                    rep_h = cache.get(hid, t)
                    if (
                        rep_h is not None
                        and rep_h.report.generated_round > last_crit_checked_gen.get(hid, -1)
                        and rep_h.report.battery_j < 0.12 * capacities[hid]
                    ):
                        last_crit_checked_gen[hid] = rep_h.report.generated_round
                        ch_critical_reported = True
                        alert_emerg_failover_triggers += 1
                        last_failover_eval_round = t
                        break

            # Credit quota settlement runs strictly on slow_period epochs.
            is_slow_epoch = (t % cfg.slow_period == 0)
            if is_slow_epoch and bs_active_ids:
                if use_credit_quotas:
                    bs_source_credits = slow.settle_bills_and_quotas(
                        active_ids=bs_active_ids,
                        cache=cache,
                        now=t,
                        epoch=t // cfg.slow_period,
                        expires_round=t + cfg.slow_period,
                        bill_ref=bill_ref,
                        capacities=capacities,
                        share=cfg.credit_share,
                    )
                else:
                    bs_source_credits = {nid: unconstrained_credit for nid in bs_active_ids}

            # Topology evaluation runs on epoch boundaries, CH absence in BS view, or critical CH alert.
            if bs_active_ids and (
                is_slow_epoch
                or not any(h in bs_active_ids for h in slow.current_heads)
                or ch_critical_reported
            ):
                heads, assignment, switched = slow.coordinate_topology(
                    active_ids=bs_active_ids,
                    positions=positions,
                    bs_pos=cur_bs_pos,
                    cache=cache,
                    now=t,
                    capacities=capacities,
                    topology_msg_bits=cfg.topology_bits,
                    use_hysteresis=True,
                )
                bs_heads = list(heads)
                bs_assignment = dict(assignment)
                if switched:
                    topology_switches += 1
                    last_topo_switch_round = t
                if switched or (is_slow_epoch and use_credit_quotas):
                    _deliver_bs_epoch_update(bs_active_ids, t, topo_switched=switched)
                if switched:
                    for hid in node_ids:
                        if alive_perm.get(hid, False) and node_known_ch_role.get(hid, False):
                            _issue_cluster_beacon(
                                hid, ch_known_members.get(hid, []), t,
                                refresh_price_on_drift=True,
                            )
            else:
                # Intra-epoch event-triggered CH beacon refresh (using CH-known members only).
                for hid in node_ids:
                    if not (alive_perm.get(hid, False) and node_known_ch_role.get(hid, False)):
                        continue
                    members = ch_known_members.get(hid, [])
                    other = [m for m in members if m != hid]
                    if not other:
                        continue
                    if t - last_beacon_round.get(hid, -999) < cfg.min_beacon_gap:
                        continue
                    r_ledger = relay_ledgers.get(hid)
                    ch_latest = latest_grants.get(hid, {})
                    expired_or_missing_cnt = 0
                    depleted_cnt = 0
                    if is_shared_pool:
                        g_p = ch_shared_pool_grant.get(hid)
                        if (
                            g_p is None
                            or t >= g_p.expires_round
                            or r_ledger is None
                            or g_p.grant_id not in r_ledger._grants
                        ):
                            expired_or_missing_cnt = len(other)
                        elif r_ledger.remaining(g_p.grant_id) <= cfg.grant_deplete_ratio * g_p.amount_j:
                            depleted_cnt = len(other)
                    else:
                        for m in other:
                            g = ch_latest.get(m)
                            if (
                                g is None
                                or t >= g.expires_round
                                or r_ledger is None
                                or g.grant_id not in r_ledger._grants
                            ):
                                expired_or_missing_cnt += 1
                            elif r_ledger.remaining(g.grant_id) <= cfg.grant_deplete_ratio * g.amount_j:
                                depleted_cnt += 1
                    need_refresh = (expired_or_missing_cnt + depleted_cnt) >= max(1, len(other) // 4)
                    b_drift = abs(ledgers[hid].battery_j - last_beacon_battery.get(hid, ledgers[hid].battery_j))
                    b_trig = b_drift >= cfg.beacon_battery_trigger_ratio * ledgers[hid].capacity_j
                    if need_refresh or b_trig:
                        _issue_cluster_beacon(
                            hid, members, t,
                            refresh_price_on_drift=b_trig,
                        )

        # 3. Record remote cache audit error, age, and causal interval coverage at round t.
        for nid in active_ids:
            cached = cache.get(nid, t)
            if cached is not None:
                state_err_sum += abs(ledgers[nid].battery_j - cached.report.battery_j)
                state_age_sum += (t - cached.report.generated_round)
                state_samples += 1
                b_lo, b_hi = slow._cached_battery_bounds(cache, nid, t, capacities[nid])
                interval_checks += 1
                interval_width_sum += (b_hi - b_lo)
                true_b = ledgers[nid].battery_j
                if true_b < b_lo - 1e-12 or true_b > b_hi + 1e-12:
                    interval_violations += 1

        # 4. Fast-layer local routing and source -> BS / source -> CH transmissions.
        post_beacon_offer_rem_j: dict[str, float | None] = (
            {
                nid: (active_offers[nid].remaining_j if active_offers[nid] is not None else None)
                for nid in node_ids
            }
            if round_observer is not None
            else {}
        )
        ch_batches: dict[str, list[tuple[str, int, int, bool, StateReport | None, int]]] = {}
        round_ch_sent_events: list[tuple[str, int, str, str]] = []
        round_ch_admitted_events: list[tuple[str, int, str, str]] = []
        direct_contenders = 0
        cluster_contenders: dict[str, int] = {}

        def _record_pb_failure(src_id: str, cur_t: int, *, pb_seq: int | None = None) -> None:
            nonlocal pb_adaptive_fallbacks
            prev_conf = last_confirmed_report[src_id]
            if pb_seq is not None and prev_conf is not None and pb_seq <= prev_conf.sequence:
                return
            pb_unacked_streak[src_id] += 1
            if pb_unacked_streak[src_id] >= cfg.pb_ack_fail_limit:
                if cur_t >= pb_fallback_until[src_id]:
                    pb_adaptive_fallbacks += 1
                pb_fallback_until[src_id] = cur_t + cfg.pb_fallback_cooldown

        for nid in active_ids:
            if scenario.async_queue_mode:
                q_nid = async_queues[nid]
                if not q_nid:
                    continue
                pop_n = min(len(q_nid), max(1, int(scenario.async_max_tx_per_round)))
                node_tasks = [(q_nid[k][0], q_nid[k][1]) for k in range(pop_n)]
                del q_nid[:pop_n]
            else:
                node_tasks = tasks_by_node[nid]
                if not node_tasks:
                    continue
            w_i = _local_price(nid)
            s_weight = debts[nid].value
            active_credit = source_credits[nid] if use_credit_quotas else unconstrained_credit
            cached_n = cache.get(nid, t)
            w_cached_n = (
                lyapunov_energy_price(
                    cached_n.report.battery_j,
                    capacities[nid],
                    base_price=1.0,
                    scarcity_gain=cfg.scarcity_gain,
                    target_ratio=cfg.target_battery_ratio,
                )
                if cached_n is not None else w_i
            )
            for bits, tid in node_tasks:
                if scenario.cpu_per_decision_j > 0 and not ledgers[nid].pay(cpu=scenario.cpu_per_decision_j):
                    source_drop_battery += 1
                    continue
                offer = active_offers[nid]
                if t < boot_relay_holdoff.get(nid, -1):
                    offer = None
                local_bs_distance = _local_bs_distance(nid, t)

                bs_rel = scenario.channel.link_success_prob(local_bs_distance, contenders=1)
                rel_rel = (
                    scenario.channel.link_success_prob(offer.source_distance_m, contenders=1)
                    * scenario.channel.link_success_prob(offer.bs_distance_m, contenders=1)
                    if offer is not None else 1.0
                )

                dec = router.choose(
                    source_id=nid,
                    bits=bits,
                    now=t,
                    energy=ledgers[nid],
                    credit=active_credit,
                    service_weight=s_weight,
                    bs_distance_m=local_bs_distance,
                    source_price=w_i,
                    ack_bits=cfg.ack_bits,
                    offer=offer,
                    bs_reliability=bs_rel,
                    relay_reliability=rel_rel,
                    allow_drop_when_feasible=True,
                    uplink_grace_rounds=uplink_grace,
                    clock_error_margin_rounds=(
                        2 * 40e-6 * (offer.grant.expires_round - offer.grant.issued_round)
                        if offer is not None else 0.0
                    ),
                    observe_relay_demand=sample_demand,
                )
                if dec.relay_requested:
                    demand_requests[nid] = min(32, demand_requests.get(nid, 0) + 1)
                    if (
                        sample_demand
                        and cfg.demand_overflow_hint
                        and dec.action != "TX-CH"
                        and offer is not None
                        and offer.grant.source_id == nid
                        and offer.received_round <= t < (offer.grant.expires_round - uplink_grace)
                        and ledgers[nid].battery_j >= cfg.survival_battery_ratio * capacities[nid]
                        and demand_hint_armed_grant.get(nid) != offer.grant.grant_id
                    ):
                        demand_hint_armed_grant[nid] = offer.grant.grant_id
                        fire_t = min(offer.grant.expires_round - uplink_grace - 1, t + 2)
                        if fire_t >= t:
                            pending_demand_hints.append((fire_t, nid, offer.grant.relay_id, offer.grant.grant_id))
                if round_observer is not None:
                    round_route_actions.setdefault(nid, []).append(dec.action)
                if nid in boot_pending_acks and dec.action != "DROP":
                    boot_pending_acks[nid][tid] = t + uplink_grace + max(1, scenario.async_ack_delay_rounds)

                # Score-error and route-flip audit.
                conf_rep = last_confirmed_report[nid]
                conf_b = conf_rep.battery_j if conf_rep is not None else 0.0
                conf_bill = conf_rep.cumulative_bill_j if conf_rep is not None else 0.0
                is_ch_loc = node_known_ch_role[nid]
                c_size_loc = node_known_cluster_size[nid] if is_ch_loc else 1
                source_proxy_val = compute_score_error_proxy(
                    battery_j=ledgers[nid].battery_j,
                    cached_battery_j=conf_b,
                    cumulative_bill_j=ledgers[nid].spent_j,
                    cached_bill_j=conf_bill,
                    scarcity_gain_per_j2=cfg.scarcity_gain / (cfg.energy_scale_j * capacities[nid]),
                    typical_tx_cost_j=rm.tx(avg_bits, bs_dists[nid]),
                    bill_sensitivity_per_j=cfg.bill_sensitivity_per_j,
                    bill_reference_j=max(node_known_bill_ref[nid], 0.005),
                    is_cluster_head=is_ch_loc,
                    cluster_size=c_size_loc,
                )
                self_sc_err = abs(w_i - w_cached_n) * (rm.tx(bits, bs_dists[nid]) / v_scale)
                ch_term = 0.0
                route_gap = 0.0
                ch_feasible = False
                if (
                    offer is not None
                    and offer.grant.source_id == nid
                    and offer.received_round <= t < (offer.grant.expires_round - uplink_grace)
                    and offer.grant.relay_id in ledgers
                ):
                    e_ch_req_m9 = rm.tx(bits, offer.source_distance_m) + rm.rx(cfg.ack_bits)
                    worst_hold_m9 = rm.rx(bits) + rm.packet_downstream_envelope(
                        bits, offer.bs_distance_m, cfg.batch_header_bits
                    )
                    if (
                        ledgers[nid].can_pay(e_ch_req_m9)
                        and active_credit.allows(rm.tx(bits, offer.source_distance_m), t)
                        and worst_hold_m9 <= offer.remaining_j - 1e-12
                    ):
                        ch_feasible = True
                        ch_feasible_samples += 1
                        w_ch_true = _local_price(offer.grant.relay_id)
                        amort_hdr = cfg.batch_header_bits / max(1.0, offer.expected_batch_size)
                        est_rel_e = (
                            rm.rx(bits)
                            + bits * rm.aggregation_j_per_bit
                            + rm.tx(max(1, math.ceil(bits * rm.aggregation_ratio + amort_hdr)), offer.bs_distance_m)
                        )
                        est_rel_e_true = (
                            rm.rx(bits)
                            + bits * rm.aggregation_j_per_bit
                            + rm.tx(max(1, math.ceil(bits * rm.aggregation_ratio + amort_hdr)), bs_dists[offer.grant.relay_id])
                        )
                        ch_term = abs(w_ch_true * est_rel_e_true - offer.energy_price * est_rel_e) / v_scale
                        ack_m9 = rm.rx(cfg.ack_bits)
                        true_action_scores: dict[str, float] = {"DROP": 0.0}
                        true_action_energy: dict[str, float] = {"DROP": 0.0}
                        tx_bs_m9 = rm.tx(bits, bs_dists[nid])
                        can_bs_m9 = ledgers[nid].can_pay(tx_bs_m9 + ack_m9) and active_credit.allows(tx_bs_m9, t)
                        s_bs_true = -1e9
                        if can_bs_m9:
                            s_bs_true = s_weight * bs_rel - w_i * (tx_bs_m9 + ack_m9) / v_scale
                            true_action_scores["TX-BS"] = s_bs_true
                            true_action_energy["TX-BS"] = tx_bs_m9 + ack_m9
                        tx_ch_m9 = rm.tx(bits, offer.source_distance_m)
                        rel_rel_true = (
                            scenario.channel.link_success_prob(offer.source_distance_m, contenders=1)
                            * scenario.channel.link_success_prob(bs_dists[offer.grant.relay_id], contenders=1)
                        )
                        s_ch_true = (
                            s_weight * rel_rel_true
                            - (w_i * (tx_ch_m9 + ack_m9) + w_ch_true * est_rel_e_true) / v_scale
                        )
                        true_action_scores["TX-CH"] = s_ch_true
                        true_action_energy["TX-CH"] = tx_ch_m9 + ack_m9 + est_rel_e_true
                        best_true_act = max(true_action_scores, key=lambda k: true_action_scores[k])
                        chosen_true = true_action_scores.get(dec.action, 0.0)
                        route_gap = max(0.0, true_action_scores[best_true_act] - chosen_true)
                        if dec.action != best_true_act:
                            route_choice_flips += 1
                            route_flip_energy_penalty_j += abs(
                                true_action_energy.get(dec.action, 0.0) - true_action_energy.get(best_true_act, 0.0)
                            )
                        if can_bs_m9:
                            margin_abs = abs(s_ch_true - s_bs_true)
                            ch_bs_score_margin_sum += margin_abs
                            ch_bs_margin_samples += 1
                            if margin_abs < min_ch_bs_score_margin:
                                min_ch_bs_score_margin = margin_abs
                            s_bs_joint_cached = s_weight * bs_rel - w_cached_n * (tx_bs_m9 + ack_m9) / v_scale
                            s_ch_joint_cached = (
                                s_weight * rel_rel
                                - (w_cached_n * (tx_ch_m9 + ack_m9) + offer.energy_price * est_rel_e) / v_scale
                            )
                            if (s_ch_joint_cached - s_bs_joint_cached) * (s_ch_true - s_bs_true) < -1e-12:
                                route_rank_flips += 1

                score_proxy_sum += source_proxy_val
                score_err_source_sum += self_sc_err
                score_err_local_route_sum += ch_term
                score_route_gap_sum += route_gap
                score_err_true_sum += (self_sc_err + ch_term)
                if source_proxy_val + 1e-12 >= self_sc_err:
                    score_proxy_dominates_cnt += 1
                if source_proxy_val + 1e-12 >= (self_sc_err + ch_term):
                    score_proxy_joint_dom_cnt += 1
                score_audit_samples += 1
                if theorem3_audit_rows is not None:
                    ack_t3 = rm.rx(cfg.ack_bits)
                    tx_bs_t3 = rm.tx(bits, bs_dists[nid])
                    can_bs_t3 = ledgers[nid].can_pay(tx_bs_t3 + ack_t3) and active_credit.allows(tx_bs_t3, t)
                    feasible_t3 = ["DROP"]
                    if can_bs_t3:
                        feasible_t3.append("TX-BS")
                    ch_eval_t3 = None
                    if ch_feasible:
                        feasible_t3.append("TX-CH")
                        ch_eval_t3 = (
                            offer.grant.relay_id,
                            bits,
                            s_weight,
                            w_i,
                            bs_rel,
                            tx_bs_t3,
                            ack_t3,
                            can_bs_t3,
                            rm.tx(bits, offer.source_distance_m),
                            rel_rel,
                            offer.energy_price,
                            offer.expected_batch_size,
                            offer.bs_distance_m,
                            _local_price(offer.grant.relay_id),
                        )
                    t3_packet_records[tid] = {
                        "nid": nid,
                        "action": dec.action,
                        "feasible": feasible_t3,
                        "s_weight": s_weight,
                        "w_i": w_i,
                        "bs_rel": bs_rel,
                        "tx_bs": tx_bs_t3,
                        "ack": ack_t3,
                        "can_bs": can_bs_t3,
                        "ch_eval": ch_eval_t3,
                    }

                if dec.action == "DROP":
                    tx_bs_req = rm.tx(bits, local_bs_distance)
                    e_bs_req = tx_bs_req + rm.rx(cfg.ack_bits)
                    bs_bat_ok = ledgers[nid].can_pay(e_bs_req)
                    ch_bat_ok = False
                    tx_ch_req = float("inf")
                    if offer is not None and t < offer.grant.expires_round:
                        tx_ch_req = rm.tx(bits, offer.source_distance_m)
                        e_ch_req = tx_ch_req + rm.rx(cfg.ack_bits)
                        worst_hold = rm.rx(bits) + rm.packet_downstream_envelope(
                            bits, offer.bs_distance_m, cfg.batch_header_bits
                        )
                        ch_bat_ok = ledgers[nid].can_pay(e_ch_req) and (offer.remaining_j >= worst_hold)
                    if not bs_bat_ok and not ch_bat_ok:
                        source_drop_battery += 1
                        if offer is None or t >= offer.grant.expires_round or offer.remaining_j < (
                            rm.rx(bits) + rm.packet_downstream_envelope(bits, offer.bs_distance_m, cfg.batch_header_bits)
                        ):
                            source_drop_no_grant += 1
                    elif use_credit_quotas and not (
                        (bs_bat_ok and active_credit.allows(tx_bs_req, t))
                        or (ch_bat_ok and active_credit.allows(tx_ch_req, t))
                    ):
                        source_drop_credit += 1
                    else:
                        source_drop_score += 1
                    continue

                if dec.action == "TX-BS":
                    tx_bs_attempts += 1
                    attach_pb = bool(need_piggyback.get(nid, False)) and ledgers[nid].can_pay(
                        rm.tx(bits + cfg.piggyback_bits, local_bs_distance)
                    )
                    extra_bits = cfg.piggyback_bits if attach_pb else 0
                    data_only_cost = rm.tx(bits, bs_dists[nid])
                    tx_cost = rm.tx(bits + extra_bits, bs_dists[nid])
                    pb_tx_cost = max(0.0, tx_cost - data_only_cost)
                    if not ledgers[nid].pay(data_tx=data_only_cost, telemetry_tx=pb_tx_cost):
                        source_drop_battery += 1
                        continue
                    if use_credit_quotas:
                        source_credits[nid].consume(
                            min(tx_cost, max(0.0, source_credits[nid].quota_j - source_credits[nid].spent_j)), t
                        )
                    sender_known_epoch = node_known_epoch[nid]
                    pb_rep: StateReport | None = None
                    if attach_pb:
                        need_piggyback[nid] = False
                        control_messages += 1
                        control_bytes += cfg.piggyback_bits // 8
                        piggyback_reports += 1
                        pb_rep = StateReport(
                            nid, report_seq[nid], t, ledgers[nid].battery_j,
                            ledgers[nid].capacity_j, ledgers[nid].spent_j,
                            known_epoch=sender_known_epoch,
                        )
                        report_seq[nid] += 1
                        pb_deadline_t = t + (max(1, int(scenario.async_ack_delay_rounds)) if scenario.async_queue_mode else 0)
                        local_pending_pb_timers[nid].append((pb_deadline_t, pb_rep.sequence))
                    direct_contenders += 1
                    if scenario.channel.transmit_succeeds(
                        rng, bs_dists[nid], contenders=direct_contenders,
                        sample_key=(seed, t, f"{nid}->BS", "data_bs", f"p{tid}", 0),
                    ):
                        delivered_tasks += 1
                        per_source_delivered[nid] += 1
                        bs_last_seen_round[nid] = t
                        bs_believed_alive[nid] = True
                        if scenario.regime_shift_round is not None:
                            if t < scenario.regime_shift_round:
                                pre_switch_deliv += 1
                            else:
                                post_switch_deliv += 1
                        if pb_rep is not None:
                            cache.receive(pb_rep, arrived_round=t)
                        needs_sync = (bs_epoch >= 0) and (sender_known_epoch < bs_epoch)
                        if scenario.async_queue_mode:
                            ack_delay = max(1, int(scenario.async_ack_delay_rounds))
                            pending_e2e_acks.append((t + ack_delay, nid, tid, pb_rep, sender_known_epoch))
                        else:
                            ack_data_cost = rm.rx(cfg.ack_bits)
                            ack_sync_cost = rm.rx(cfg.epoch_sync_ext_bits) if needs_sync else 0.0
                            dl_ack_ok = scenario.channel.transmit_succeeds(
                                rng, bs_dists[nid], contenders=1, is_control=True,
                                sample_key=(seed, t, f"BS->{nid}", "data_bs_ack", f"p{tid}", 0),
                            )
                            if dl_ack_ok and ledgers[nid].pay(delivery_ack_rx=ack_data_cost, topology_rx=ack_sync_cost):
                                if not _ack_from_current_session(nid, tid):
                                    continue
                                local_acked_by_node[nid] += 1
                                acked_tasks += 1
                                if pb_rep is not None:
                                    _confirm_report(nid, pb_rep)
                                if needs_sync:
                                    control_messages += 1
                                    control_bytes += cfg.epoch_sync_ext_bits // 8
                                    _apply_node_epoch_sync(nid, clear_stale_offer=True)
                    else:
                        link_loss_uplink += 1
                elif dec.action == "TX-CH" and offer is not None:
                    tx_ch_attempts += 1
                    hid = offer.grant.relay_id
                    d_ch = offer.source_distance_m
                    attach_pb = bool(need_piggyback.get(nid, False)) and ledgers[nid].can_pay(
                        rm.tx(bits + cfg.piggyback_bits, d_ch)
                    )
                    extra_bits = cfg.piggyback_bits if attach_pb else 0
                    demand_sample = previous_demand.get(nid) if sample_demand else None
                    outstanding = outstanding_demand.get(nid)
                    is_live_demand = False
                    if demand_sample is not None and (
                        t - demand_sample[0] > 2 * cfg.grant_ttl + 2
                        or (outstanding is not None and t < outstanding[1])
                        or not ledgers[nid].can_pay(rm.tx(bits + extra_bits + demand_bits, d_ch))
                    ):
                        demand_sample = None
                    cur_req = demand_requests.get(nid, 0)
                    prev_rep = live_demand_reported.get(nid, 0)
                    if (
                        sample_demand
                        and cfg.demand_live_piggyback
                        and demand_sample is None
                        and (outstanding is None or t >= outstanding[1])
                        and cur_req > prev_rep
                        and (
                            prev_rep == 0
                            or cur_req >= 2 * prev_rep
                            or offer.remaining_j <= 2.0 * dec.worst_relay_hold_j
                        )
                        and ledgers[nid].can_pay(rm.tx(bits + extra_bits + demand_bits, d_ch))
                    ):
                        demand_sample = (t, cur_req)
                        is_live_demand = True
                    if demand_sample is not None:
                        extra_bits += demand_bits
                    data_only_cost = rm.tx(bits, d_ch)
                    tx_cost = rm.tx(bits + extra_bits, d_ch)
                    pb_tx_cost = max(0.0, tx_cost - data_only_cost)
                    if not ledgers[nid].pay(data_tx=data_only_cost, telemetry_tx=pb_tx_cost):
                        source_drop_battery += 1
                        continue
                    if demand_sample is not None:
                        control_bytes += demand_bits // 8
                        demand_samples_sent += 1
                        if is_live_demand:
                            live_demand_reported[nid] = demand_sample[1]
                            previous_demand.pop(nid, None)
                        if cfg.confirm_demand_samples:
                            delay = scenario.async_ack_delay_rounds if scenario.async_queue_mode else 0
                            outstanding_demand[nid] = (tid, t + 2 + uplink_grace + delay)
                    if use_credit_quotas:
                        source_credits[nid].consume(
                            min(tx_cost, max(0.0, source_credits[nid].quota_j - source_credits[nid].spent_j)), t
                        )
                    if active_offers[nid] is not None:
                        active_offers[nid] = active_offers[nid].with_consumed(dec.worst_relay_hold_j)
                    sender_known_epoch = node_known_epoch[nid]
                    pb_rep = None
                    if attach_pb:
                        need_piggyback[nid] = False
                        control_messages += 1
                        control_bytes += cfg.piggyback_bits // 8
                        piggyback_reports += 1
                        pb_rep = StateReport(
                            nid, report_seq[nid], t, ledgers[nid].battery_j,
                            ledgers[nid].capacity_j, ledgers[nid].spent_j,
                            known_epoch=sender_known_epoch,
                        )
                        report_seq[nid] += 1
                        pb_deadline_t = (
                            t
                            + (max(1, int(scenario.async_ack_delay_rounds)) if scenario.async_queue_mode else 0)
                            + uplink_grace
                        )
                        local_pending_pb_timers[nid].append((pb_deadline_t, pb_rep.sequence))
                    cluster_contenders[hid] = cluster_contenders.get(hid, 0) + 1
                    if not scenario.channel.transmit_succeeds(
                        rng, d_ch, contenders=cluster_contenders[hid],
                        sample_key=(seed, t, f"{nid}->{hid}", "data_ch", f"p{tid}", 0),
                    ):
                        link_loss_uplink += 1
                        continue

                    if round_observer is not None:
                        round_ch_sent_events.append((nid, tid, hid, offer.grant.grant_id))
                    if scenario.async_uplink_delay_rounds > 0:
                        arrive_ch_t = min(scenario.total_rounds - 1, t + int(scenario.async_uplink_delay_rounds))
                        pending_ch_uplinks.append(
                            (arrive_ch_t, hid, nid, tid, bits, offer.grant.grant_id, attach_pb, pb_rep, sender_known_epoch, tx_cost, demand_sample)
                        )
                        continue

                    if t < boot_relay_holdoff.get(hid, -1):
                        boot_relay_drops += 1
                        continue
                    if attach_pb and pb_rep is not None:
                        if not ledgers[hid].pay(telemetry_rx=rm.rx(cfg.piggyback_bits)):
                            pb_rep = None

                    if is_shared_pool:
                        r_ledger = relay_ledgers.get(hid)
                        ok_sp, rej_reason = (
                            r_ledger.accept_with_reason(offer.grant.grant_id, hid, f"{nid}:p{tid}", bits, now=t)
                            if (alive_perm.get(hid, False) and r_ledger is not None)
                            else (False, "missing_or_revoked")
                        )
                        if not ok_sp:
                            post_admission_refusals += 1
                            pre_admission_ch_rejections += 1
                            wasted_uplink_ch_j += tx_cost
                            if rej_reason == "insufficient_balance":
                                rej_pool_insufficient += 1
                            elif rej_reason == "expired":
                                rej_grant_expired += 1
                            elif rej_reason == "duplicate":
                                rej_duplicate += 1
                            else:
                                rej_grant_missing_or_revoked += 1
                            continue
                    else:
                        r_ledger = relay_ledgers.get(hid)
                        ok_col, rej_reason = (
                            r_ledger.accept_with_reason(offer.grant.grant_id, nid, f"p{tid}", bits, now=t)
                            if (alive_perm.get(hid, False) and r_ledger is not None)
                            else (False, "missing_or_revoked")
                        )
                        if not ok_col:
                            grant_mismatch_drops += 1
                            pre_admission_ch_rejections += 1
                            wasted_uplink_ch_j += tx_cost
                            if rej_reason == "insufficient_balance":
                                rej_pool_insufficient += 1
                            elif rej_reason == "expired":
                                rej_grant_expired += 1
                            elif rej_reason == "duplicate":
                                rej_duplicate += 1
                            else:
                                rej_grant_missing_or_revoked += 1
                            continue

                    admitted_ch_packets += 1
                    _receive_demand(hid, nid, demand_sample, t)
                    if round_observer is not None:
                        round_ch_admitted_events.append((nid, tid, hid, offer.grant.grant_id))
                    ch_batches.setdefault(hid, []).append((nid, tid, bits, attach_pb, pb_rep, sender_known_epoch))

        if pending_demand_hints:
            still_hints: list[tuple[int, str, str, str]] = []
            for fire_t, h_src, h_hid, h_gid in pending_demand_hints:
                if fire_t > t:
                    still_hints.append((fire_t, h_src, h_hid, h_gid))
                    continue
                cur_offer = active_offers.get(h_src)
                if (
                    not alive_perm.get(h_src, False)
                    or not alive_perm.get(h_hid, False)
                    or cur_offer is None
                    or cur_offer.grant.grant_id != h_gid
                    or t >= (cur_offer.grant.expires_round - uplink_grace)
                    or t < boot_relay_holdoff.get(h_hid, -1)
                ):
                    continue
                req_cnt = min(32, demand_requests.get(h_src, 0))
                if req_cnt <= 0:
                    continue
                hint_bits = 320
                if not ledgers[h_src].pay(telemetry_tx=rm.tx(hint_bits, cur_offer.source_distance_m)):
                    continue
                control_messages += 1
                control_bytes += hint_bits // 8
                demand_samples_sent += 1
                demand_hints_sent += 1
                live_demand_reported[h_src] = max(live_demand_reported.get(h_src, 0), req_cnt)
                previous_demand.pop(h_src, None)
                if not scenario.channel.transmit_succeeds(
                    rng, cur_offer.source_distance_m,
                    contenders=cluster_contenders.get(h_hid, 0) + 1,
                    is_control=True,
                    sample_key=(seed, t, f"{h_src}->{h_hid}", "demand_hint", h_gid, 0),
                ):
                    link_loss_uplink += 1
                    continue
                if h_hid in relay_ledgers:
                    if ledgers[h_hid].pay(telemetry_rx=rm.rx(hint_bits)):
                        control_messages += 1
                        control_bytes += hint_bits // 8
                        if relay_ledgers[h_hid].record_demand(
                            h_src, (t, req_cnt), now=t, overflow=demand_short_ttl is not None,
                        ):
                            demand_samples_received += 1
            pending_demand_hints = still_hints

        if pending_ch_uplinks:
            still_in_flight_ch = []
            for item in pending_ch_uplinks:
                arr_t, hid, nid, tid, bits, g_id, attach_pb, pb_rep, sender_known_epoch, tx_cost, demand_sample = item
                if arr_t > t:
                    still_in_flight_ch.append(item)
                    continue
                if t < boot_relay_holdoff.get(hid, -1):
                    boot_relay_drops += 1
                    continue
                if attach_pb and pb_rep is not None:
                    if not ledgers[hid].pay(telemetry_rx=rm.rx(cfg.piggyback_bits)):
                        pb_rep = None
                if is_shared_pool:
                    r_ledger = relay_ledgers.get(hid)
                    ok_sp, rej_reason = (
                        r_ledger.accept_with_reason(g_id, hid, f"{nid}:p{tid}", bits, now=t)
                        if (alive_perm.get(hid, False) and r_ledger is not None)
                        else (False, "missing_or_revoked")
                    )
                    if not ok_sp:
                        post_admission_refusals += 1
                        pre_admission_ch_rejections += 1
                        wasted_uplink_ch_j += tx_cost
                        if rej_reason == "insufficient_balance":
                            rej_pool_insufficient += 1
                        elif rej_reason == "expired":
                            rej_grant_expired += 1
                        elif rej_reason == "duplicate":
                            rej_duplicate += 1
                        else:
                            rej_grant_missing_or_revoked += 1
                        continue
                else:
                    r_ledger = relay_ledgers.get(hid)
                    ok_col, rej_reason = (
                        r_ledger.accept_with_reason(g_id, nid, f"p{tid}", bits, now=t)
                        if (alive_perm.get(hid, False) and r_ledger is not None)
                        else (False, "missing_or_revoked")
                    )
                    if not ok_col:
                        g_obj = r_ledger._grants.get(g_id) if r_ledger is not None else None
                        if g_obj is None or t >= g_obj.expires_round:
                            in_flight_expired_drops += 1
                        else:
                            grant_mismatch_drops += 1
                        pre_admission_ch_rejections += 1
                        wasted_uplink_ch_j += tx_cost
                        if rej_reason == "insufficient_balance":
                            rej_pool_insufficient += 1
                        elif rej_reason == "expired":
                            rej_grant_expired += 1
                        elif rej_reason == "duplicate":
                            rej_duplicate += 1
                        else:
                            rej_grant_missing_or_revoked += 1
                        continue

                admitted_ch_packets += 1
                _receive_demand(hid, nid, demand_sample, t)
                if round_observer is not None:
                    round_ch_admitted_events.append((nid, tid, hid, g_id))
                ch_batches.setdefault(hid, []).append((nid, tid, bits, attach_pb, pb_rep, sender_known_epoch))
            pending_ch_uplinks = still_in_flight_ch

        # 5. CH batch aggregation & downstream forwarding.
        for hid, batch in ch_batches.items():
            if not batch:
                continue
            ch_ok = scenario.channel.transmit_succeeds(
                rng, bs_dists[hid], contenders=len(ch_batches),
                sample_key=(seed, t, f"{hid}->BS", "batch_fwd", f"{hid}:{t}", 0),
            )
            pb_reports = [rep for _, _, _, _, rep, _ in batch if rep is not None]
            extra_pb_tx = rm.tx(len(pb_reports) * cfg.piggyback_bits, bs_dists[hid]) if pb_reports else 0.0
            if extra_pb_tx > 0.0:
                if not ledgers[hid].pay(telemetry_tx=extra_pb_tx):
                    pb_reports = []
            pb_report_ids = {id(rep) for rep in pb_reports}

            batch_delivered = False
            delivered_keys, _, _ = relay_ledgers[hid].forward_batch(
                now=t, succeeded=ch_ok, actual_bs_distance_m=bs_dists[hid]
            )
            if delivered_keys:
                batch_delivered = True
            else:
                link_loss_downlink += len(batch)

            if batch_delivered:
                bs_last_seen_round[hid] = t
                bs_believed_alive[hid] = True
                for src_id, pkt_tid, _, att_pb, rep, src_epoch in batch:
                    delivered_tasks += 1
                    per_source_delivered[src_id] += 1
                    bs_last_seen_round[src_id] = t
                    bs_believed_alive[src_id] = True
                    if scenario.regime_shift_round is not None:
                        if t < scenario.regime_shift_round:
                            pre_switch_deliv += 1
                        else:
                            post_switch_deliv += 1
                    rep_at_bs = rep if (rep is not None and id(rep) in pb_report_ids) else None
                    if rep_at_bs is not None:
                        cache.receive(rep_at_bs, arrived_round=t)
                    needs_sync = (bs_epoch >= 0) and (src_epoch < bs_epoch)
                    if scenario.async_queue_mode:
                        ack_delay = max(1, int(scenario.async_ack_delay_rounds))
                        pending_e2e_acks.append((t + ack_delay, src_id, pkt_tid, rep_at_bs, src_epoch))
                    else:
                        ack_data_cost = rm.rx(cfg.ack_bits)
                        ack_sync_cost = rm.rx(cfg.epoch_sync_ext_bits) if needs_sync else 0.0
                        dl_ack_ok = scenario.channel.transmit_succeeds(
                            rng, bs_dists[src_id], contenders=1, is_control=True,
                            sample_key=(seed, t, f"BS->{src_id}", "data_ch_ack", f"p{pkt_tid}", 0),
                        )
                        if dl_ack_ok and ledgers[src_id].pay(delivery_ack_rx=ack_data_cost, topology_rx=ack_sync_cost):
                            if not _ack_from_current_session(src_id, pkt_tid):
                                continue
                            local_acked_by_node[src_id] += 1
                            acked_tasks += 1
                            if rep_at_bs is not None:
                                _confirm_report(src_id, rep_at_bs)
                            if needs_sync:
                                control_messages += 1
                                control_bytes += cfg.epoch_sync_ext_bits // 8
                                _apply_node_epoch_sync(src_id, clear_stale_offer=True)

        # 5a. Purely local causal piggyback ACK-timeout evaluation.
        for nid in active_ids:
            timers = local_pending_pb_timers[nid]
            if not timers:
                continue
            still_waiting: list[tuple[int, int]] = []
            prev_conf = last_confirmed_report[nid]
            for dl_t, pb_seq in timers:
                if dl_t > t:
                    still_waiting.append((dl_t, pb_seq))
                    continue
                if prev_conf is None or pb_seq > prev_conf.sequence:
                    _record_pb_failure(nid, t, pb_seq=pb_seq)
            local_pending_pb_timers[nid] = still_waiting

        # 5b. Causal virtual service debt updates after genuine end-to-end BS ACKs.
        for nid in active_ids:
            if scenario.async_queue_mode:
                if tasks_by_node[nid] or local_acked_by_node[nid] > 0:
                    debts[nid].update(
                        offered=len(tasks_by_node[nid]),
                        delivered=local_acked_by_node[nid],
                        allow_async=True,
                    )
            elif tasks_by_node[nid]:
                debts[nid].update(offered=len(tasks_by_node[nid]), delivered=local_acked_by_node[nid])

        # 6. Background draw, hold tracking, invariant check, and permanent-death accounting.
        held_energy_sum += sum(rl.active_held_j() for rl in relay_ledgers.values())
        for nid in active_ids:
            ledger = ledgers[nid]
            if not scenario.background_priority:
                avail_bg = max(0.0, ledger.available_j)
                bg_paid = min(avail_bg, scenario.base_energy_per_round)
                if bg_paid > 0.0:
                    ledger.pay(background=bg_paid)
            ledger.check_invariant()
            if scenario.permanent_death and ledger.battery_j <= scenario.death_threshold_j:
                alive_perm[nid] = False
                if fnd_round == scenario.total_rounds:
                    fnd_round = t

        if theorem3_audit_rows is not None:
            batch_k_map = {hid: max(1, len(b)) for hid, b in ch_batches.items()}
            two_delta_v_j = 0.0
            flips_realized_k = 0
            ch_feas_t3 = 0
            pkt_scores_t3: dict[int, dict[str, Any]] = {}
            for p_tid, prec in t3_packet_records.items():
                v_scale_t3 = cfg.energy_scale_j
                scores_true = {"DROP": 0.0}
                if prec["can_bs"]:
                    scores_true["TX-BS"] = prec["s_weight"] * prec["bs_rel"] - prec["w_i"] * (prec["tx_bs"] + prec["ack"]) / v_scale_t3
                if prec["ch_eval"] is not None:
                    ch_feas_t3 += 1
                    hid_t3, bits_t3, sw_t3, wi_t3, _, _, ack_t3, _, tx_ch_t3, rel_loc_t3, offer_pr_t3, exp_b_t3, offer_d_t3, w_ch_t3 = prec["ch_eval"]
                    k_real = batch_k_map.get(hid_t3, 1)
                    amort_loc = cfg.batch_header_bits / max(1.0, exp_b_t3)
                    amort_real = cfg.batch_header_bits / k_real
                    e_rel_loc = (
                        rm.rx(bits_t3)
                        + bits_t3 * rm.aggregation_j_per_bit
                        + rm.tx(max(1, math.ceil(bits_t3 * rm.aggregation_ratio + amort_loc)), offer_d_t3)
                    )
                    e_rel_real = (
                        rm.rx(bits_t3)
                        + bits_t3 * rm.aggregation_j_per_bit
                        + rm.tx(max(1, math.ceil(bits_t3 * rm.aggregation_ratio + amort_real)), bs_dists[hid_t3])
                    )
                    rel_true_t3 = (
                        scenario.channel.link_success_prob(
                            _node_distance(positions[prec["nid"]], positions[hid_t3]), contenders=1
                        )
                        * scenario.channel.link_success_prob(bs_dists[hid_t3], contenders=1)
                    )
                    s_ch_loc = sw_t3 * rel_loc_t3 - (wi_t3 * (tx_ch_t3 + ack_t3) + offer_pr_t3 * e_rel_loc) / v_scale_t3
                    s_ch_true = sw_t3 * rel_true_t3 - (wi_t3 * (tx_ch_t3 + ack_t3) + w_ch_t3 * e_rel_real) / v_scale_t3
                    scores_true["TX-CH"] = s_ch_true
                    delta_p = abs(s_ch_true - s_ch_loc)
                    two_delta_v_j += 2.0 * delta_p * v_scale_t3
                    best_true = max(scores_true, key=lambda k: scores_true[k])
                    if prec["action"] != best_true:
                        flips_realized_k += 1
                pkt_scores_t3[p_tid] = {
                    "action": prec["action"],
                    "feasible": prec["feasible"],
                    "scores_true": scores_true,
                }
            e_out_t3 = {nid: ledgers[nid].spent_j - t3_start_spent[nid] for nid in node_ids}
            e_ctrl_t3 = {
                nid: sum(
                    ledgers[nid].expenditure.get(k, 0.0)
                    for k in ("telemetry_tx", "telemetry_rx", "report_ack_rx", "grant_tx", "grant_rx", "topology_rx", "location_rx")
                ) - t3_start_ctrl[nid]
                for nid in node_ids
            }
            d_bs_t3 = {nid: per_source_delivered[nid] - t3_start_deliv[nid] for nid in node_ids}
            a_t3 = {nid: len(tasks_by_node[nid]) for nid in node_ids}
            theorem3_audit_rows.append({
                "round": t,
                "b": t3_start_b,
                "z": t3_start_z,
                "e_out": e_out_t3,
                "e_ctrl": e_ctrl_t3,
                "h_acc": t3_harvest_acc,
                "d_bs": d_bs_t3,
                "arrivals": a_t3,
                "two_delta_v_j": two_delta_v_j,
                "flips_realized_k": flips_realized_k,
                "ch_feas_samples": ch_feas_t3,
                "pkt_scores": pkt_scores_t3,
            })

        if round_observer is not None:
            round_observer({
                "round": t,
                "bs_epoch": bs_epoch,
                "bs_heads": list(bs_heads),
                "bs_bill_ref": bill_ref.value_j,
                "bs_believed_alive": dict(bs_believed_alive),
                "alive_perm": dict(alive_perm),
                "node_known_epoch": dict(node_known_epoch),
                "node_known_head": dict(node_known_head),
                "node_known_ch_role": dict(node_known_ch_role),
                "node_known_bill_ref": dict(node_known_bill_ref),
                "trigger_reasons": dict(round_trigger_reasons),
                "trigger_channels": dict(round_trigger_channels),
                "route_actions": dict(round_route_actions),
                "round_spent_j": {nid: ledgers[nid].spent_j - round_start_spent[nid] for nid in node_ids},
                "last_confirmed_gen": {
                    nid: (last_confirmed_report[nid].generated_round if last_confirmed_report[nid] is not None else None)
                    for nid in node_ids
                },
                "last_confirmed_seq": {
                    nid: (last_confirmed_report[nid].sequence if last_confirmed_report[nid] is not None else -1)
                    for nid in node_ids
                },
                "report_seq": dict(report_seq),
                "pb_unacked_streak": dict(pb_unacked_streak),
                "pb_fallback_until": dict(pb_fallback_until),
                "active_offer_grant_id": {
                    nid: (active_offers[nid].grant.grant_id if active_offers[nid] is not None else None)
                    for nid in node_ids
                },
                "post_beacon_offer_rem_j": post_beacon_offer_rem_j,
                "active_offer_rem_j": {
                    nid: (active_offers[nid].remaining_j if active_offers[nid] is not None else None)
                    for nid in node_ids
                },
                "cache_gen": {
                    nid: (cache.get(nid, t).report.generated_round if cache.get(nid, t) is not None else None)
                    for nid in node_ids
                },
                "relay_held_j": {hid: rl.active_held_j() for hid, rl in relay_ledgers.items()},
                "relay_grant_details": {hid: rl.active_grant_details() for hid, rl in relay_ledgers.items()},
                "relay_pending_held_j": {hid: rl.pending_held_j() for hid, rl in relay_ledgers.items()},
                "round_ch_sent_events": list(round_ch_sent_events),
                "round_ch_admitted_events": list(round_ch_admitted_events),
                "admitted_ch_packets": admitted_ch_packets,
            })

    elapsed_s = time.perf_counter() - t_start
    total_spent = sum(ledgers[nid].spent_j for nid in node_ids)
    cpu_energy = sum(ledgers[nid].expenditure.get("cpu", 0.0) for nid in node_ids)
    background_energy = sum(ledgers[nid].expenditure.get("background", 0.0) for nid in node_ids)
    data_energy = sum(
        ledgers[nid].expenditure.get("data_tx", 0.0)
        + ledgers[nid].expenditure.get("data_rx", 0.0)
        + ledgers[nid].expenditure.get("data_forward", 0.0)
        + ledgers[nid].expenditure.get("delivery_ack_rx", 0.0)
        for nid in node_ids
    )
    ctrl_energy = sum(
        ledgers[nid].expenditure.get("telemetry_tx", 0.0)
        + ledgers[nid].expenditure.get("telemetry_rx", 0.0)
        + ledgers[nid].expenditure.get("report_ack_rx", 0.0)
        + ledgers[nid].expenditure.get("grant_tx", 0.0)
        + ledgers[nid].expenditure.get("grant_rx", 0.0)
        + ledgers[nid].expenditure.get("topology_rx", 0.0)
        for nid in node_ids
    )
    location_energy = sum(ledgers[nid].expenditure.get("location_rx", 0.0) for nid in node_ids)
    ctrl_energy += location_energy
    if abs((data_energy + ctrl_energy + background_energy + cpu_energy) - total_spent) > 1e-9:
        raise AssertionError(
            f"Energy classification mismatch: data+ctrl+bg+cpu="
            f"{data_energy + ctrl_energy + background_energy + cpu_energy:.12f} vs total={total_spent:.12f}"
        )
    sched_energy = data_energy + ctrl_energy
    source_ratios = [
        per_source_delivered[nid] / per_source_offered[nid]
        for nid in node_ids
        if per_source_offered[nid] > 0
    ]
    min_source_service = min(source_ratios) if source_ratios else 0.0
    violations = [max(0.0, scenario.target_completion - r) for r in source_ratios]
    sum_sq = sum(r * r for r in source_ratios)
    jain = ((sum(source_ratios) ** 2) / (len(source_ratios) * sum_sq)) if (source_ratios and sum_sq > 0) else 0.0
    relay_history = [*relay_ledgers.values(), *retired_relay_ledgers]
    grant_issued_j = sum(rl.issued_j for rl in relay_history)
    grant_utilized_j = sum(rl.committed_rx_j + rl.actual_forward_j for rl in relay_history)
    grant_surplus_released_j = sum(rl.released_surplus_j for rl in relay_history)
    grant_expired_unused_j = sum(rl.released_unused_grant_j for rl in relay_history)
    mean_locked_grant_j = held_energy_sum / max(1, scenario.total_rounds)
    max_debt = max(debts[nid].value for nid in node_ids)
    mean_debt = sum(debts[nid].value for nid in node_ids) / n
    alive_final = sum(1 for nid in node_ids if alive_perm[nid])

    return {
        "method": reported_method,
        **({"background_requested_j": background_requested_j,
            "background_shortfall_j": max(0.0, background_requested_j - background_energy)}
           if scenario.background_priority else {}),
        "location_frames_received": location_frames_received,
        "demand_samples_received": demand_samples_received,
        "demand_samples_sent": demand_samples_sent,
        "demand_hints_sent": demand_hints_sent,
        "demand_feedback_bits": demand_bits if sample_demand else 0,
        "location_energy_j": location_energy,
        "cold_start_relay_drops": boot_relay_drops,
        "cold_start_released_j": boot_relay_released_j,
        "topology_fragments_received": topology_fragments_received,
        "topology_frames_paid": topology_frames_paid,
        "topology_max_msdu": topology_max_msdu,
        "scenario": scenario.name,
        "seed": seed,
        "total_tasks": total_tasks,
        "delivered_tasks": delivered_tasks,
        "acked_tasks": acked_tasks,
        "completion_rate": delivered_tasks / total_tasks if total_tasks else 0.0,
        "min_source_service": min_source_service,
        "mean_service_violation": (sum(violations) / len(violations)) if violations else 0.0,
        "max_service_violation": max(violations) if violations else 0.0,
        "pct_nodes_meeting_target": (sum(1 for r in source_ratios if r >= scenario.target_completion) / len(source_ratios)) if source_ratios else 0.0,
        "service_jain_fairness": jain,
        "total_physical_energy_j": total_spent,
        "scheduled_energy_j": sched_energy,
        "data_energy_j": data_energy,
        "control_energy_j": ctrl_energy,
        "background_energy_j": background_energy,
        "cpu_energy_j": cpu_energy,
        "control_share": ctrl_energy / total_spent if total_spent > 0 else 0.0,
        "control_share_sched": ctrl_energy / sched_energy if sched_energy > 0 else 0.0,
        "energy_per_delivered_j": total_spent / delivered_tasks if delivered_tasks else float("inf"),
        "control_messages": control_messages,
        "control_bytes": control_bytes,
        "standalone_reports": standalone_reports,
        "piggyback_reports": piggyback_reports,
        "beacons_sent": beacons_sent,
        "topology_switches": topology_switches,
        "ch_refusals": post_admission_refusals + grant_mismatch_drops,
        "post_admission_ch_refusals": post_admission_refusals,
        "pre_admission_ch_rejections": pre_admission_ch_rejections,
        "post_admission_batch_refusals": post_admission_batch_refusals,
        "rej_pool_insufficient": rej_pool_insufficient,
        "rej_grant_missing_or_revoked": rej_grant_missing_or_revoked,
        "rej_grant_expired": rej_grant_expired,
        "rej_duplicate": rej_duplicate,
        "wasted_uplink_ch_j": wasted_uplink_ch_j,
        "grant_mismatch_drops": grant_mismatch_drops,
        "in_flight_expired_drops": in_flight_expired_drops,
        "admitted_ch_packets": admitted_ch_packets,
        "tx_ch_attempts": tx_ch_attempts,
        "tx_bs_attempts": tx_bs_attempts,
        "source_drop_dead": source_drop_dead,
        "source_drop_score": source_drop_score,
        "source_drop_credit": source_drop_credit,
        "source_drop_battery": source_drop_battery,
        "source_drop_no_grant": source_drop_no_grant,
        "link_loss_uplink": link_loss_uplink,
        "link_loss_downlink": link_loss_downlink,
        "grant_issued_j": grant_issued_j,
        "grant_utilized_j": grant_utilized_j,
        "grant_surplus_released_j": grant_surplus_released_j,
        "grant_expired_unused_j": grant_expired_unused_j,
        "mean_locked_grant_j": mean_locked_grant_j,
        "grant_utilization_ratio": (grant_utilized_j / grant_issued_j) if grant_issued_j > 0 else float("nan"),
        "interval_checks": interval_checks,
        "interval_violations": interval_violations,
        "interval_coverage_rate": (1.0 - interval_violations / interval_checks) if interval_checks > 0 else float("nan"),
        "mean_interval_width_j": (interval_width_sum / interval_checks) if interval_checks > 0 else float("nan"),
        "mean_score_proxy": (score_proxy_sum / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "mean_score_err_true": (score_err_local_route_sum / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "mean_source_cache_err": (score_err_source_sum / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "mean_local_route_score_err": (score_err_local_route_sum / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "mean_local_route_score_gap": (score_route_gap_sum / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "mean_joint_scarcity_err": (score_err_true_sum / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "proxy_dominates_rate": (score_proxy_dominates_cnt / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "source_proxy_coverage_rate": (score_proxy_dominates_cnt / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "joint_proxy_coverage_rate": (score_proxy_joint_dom_cnt / score_audit_samples) if score_audit_samples > 0 else float("nan"),
        "score_audit_samples": score_audit_samples,
        "ch_feasible_samples": ch_feasible_samples,
        "mean_ch_bs_score_margin": (ch_bs_score_margin_sum / ch_bs_margin_samples) if ch_bs_margin_samples > 0 else float("nan"),
        "min_ch_bs_score_margin": min_ch_bs_score_margin if ch_bs_margin_samples > 0 else float("nan"),
        "route_rank_flips": route_rank_flips,
        "route_choice_flips": route_choice_flips,
        "joint_rank_flip_rate": (route_rank_flips / ch_feasible_samples) if ch_feasible_samples > 0 else 0.0,
        "route_choice_flip_rate": (route_choice_flips / score_audit_samples) if score_audit_samples > 0 else 0.0,
        "route_choice_flip_rate_ch_feasible": (route_choice_flips / ch_feasible_samples) if ch_feasible_samples > 0 else 0.0,
        "route_flip_energy_penalty_j": route_flip_energy_penalty_j,
        "alert_warn_triggers": alert_warn_triggers,
        "alert_emerg_triggers": alert_emerg_triggers,
        "alert_emerg_failover_triggers": alert_emerg_failover_triggers,
        "trig_cause_bootstrap": trig_cause_bootstrap,
        "trig_cause_score_error": trig_cause_score_error,
        "trig_cause_timeout": trig_cause_timeout,
        "trig_cause_critical": trig_cause_critical,
        "trig_cause_ack_escalation": trig_cause_ack_escalation,
        "trig_cause_quota_sync": trig_cause_quota_sync,
        "trig_suppressed_backoff": trig_suppressed_backoff,
        "trig_suppressed_survival": trig_suppressed_survival,
        "mean_state_error_j": state_err_sum / state_samples if state_samples else 0.0,
        "mean_state_age_rounds": state_age_sum / state_samples if state_samples else 0.0,
        "mean_debt": mean_debt,
        "max_debt": max_debt,
        "fnd_round": fnd_round,
        "alive_final": alive_final,
        "runtime_s": elapsed_s,
        "total_harvested_j": total_harvested,
        "harvest_to_consumption_ratio": (total_harvested / total_spent) if total_spent > 0.0 else 0.0,
        "pre_switch_completion": pre_switch_deliv / pre_switch_tasks if pre_switch_tasks else 0.0,
        "post_switch_completion": post_switch_deliv / post_switch_tasks if post_switch_tasks else 0.0,
        "source_drop_queue": source_drop_queue,
        "mean_queue_len": queue_len_sum / max(1, scenario.total_rounds),
        "pb_adaptive_fallbacks": pb_adaptive_fallbacks,
    }
