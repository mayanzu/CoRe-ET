"""CoRe-ET integration, three-domain causal isolation, and TMC mechanism tests."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import unittest

from etecb.channel import ChannelModel, keyed_uniform
from etecb.controller import SlowCoordinator, lyapunov_energy_price
from etecb.credit import BillReference
from etecb.energy import EnergyLedger, RadioModel
from etecb.messaging import RemoteStateCache, StateReport
from etecb.relay import RelayCreditLedger
from etecb.runner import (
    ExogenousTraces,
    NetworkScenario,
    ProtocolConfig,
    core_et_default_config,
    generate_exogenous_traces,
    run_protocol_episode,
)


@dataclass(frozen=True)
class FaultInjectingChannel(ChannelModel):
    """ChannelModel wrapper that deterministically drops specific (round, link, msg_class) events."""

    drop_rules: tuple[tuple[int | None, str | None, str | None], ...] = ()

    def transmit_succeeds(
        self,
        rng,
        distance_m: float,
        *,
        contenders: int = 1,
        is_control: bool = False,
        sample_key: tuple[object, ...] | None = None,
    ) -> bool:
        if sample_key is not None and len(sample_key) >= 4:
            rnd = sample_key[1]
            link = sample_key[2]
            mcls = sample_key[3]
            for r_rule, l_rule, c_rule in self.drop_rules:
                if (
                    (r_rule is None or r_rule == rnd)
                    and (l_rule is None or l_rule == link)
                    and (c_rule is None or c_rule == mcls)
                ):
                    return False
        return super().transmit_succeeds(
            rng,
            distance_m,
            contenders=contenders,
            is_control=is_control,
            sample_key=sample_key,
        )


def _assert_energy_identity(tc: unittest.TestCase, res: dict) -> None:
    tc.assertLessEqual(res["acked_tasks"], res["delivered_tasks"], msg=res["method"])
    energy_sum = (
        res["data_energy_j"]
        + res["control_energy_j"]
        + res["background_energy_j"]
        + res["cpu_energy_j"]
    )
    tc.assertAlmostEqual(energy_sum, res["total_physical_energy_j"], places=12, msg=res["method"])
    if res["total_physical_energy_j"] > 0:
        tc.assertAlmostEqual(
            res["control_share"],
            res["control_energy_j"] / res["total_physical_energy_j"],
            places=12,
        )


def _assert_all_identities(tc: unittest.TestCase, res: dict) -> None:
    accounted = (
        res["delivered_tasks"]
        + res["source_drop_dead"]
        + res["source_drop_score"]
        + res["source_drop_credit"]
        + res["source_drop_battery"]
        + res["link_loss_uplink"]
        + res["link_loss_downlink"]
        + res["post_admission_ch_refusals"]
        + res["grant_mismatch_drops"]
    )
    tc.assertEqual(accounted, res["total_tasks"], msg=res["method"])
    _assert_energy_identity(tc, res)


class CoReETCoreComponentTests(unittest.TestCase):
    def test_batch_aggregation_saves_energy_and_releases_surplus(self):
        radio = RadioModel()
        ledger = EnergyLedger(capacity_j=1.0, initial_j=0.5, reserve_j=0.05)
        relay = RelayCreditLedger("ch0", ledger, radio, bs_distance_m=120.0, batch_header_bits=64)
        g1 = relay.issue("s1", 0.05, now=0, expires_round=5)
        g2 = relay.issue("s2", 0.05, now=0, expires_round=5)
        self.assertIsNotNone(g1)
        self.assertIsNotNone(g2)
        self.assertTrue(relay.accept(g1.grant_id, "s1", "p1", 300, now=0))
        self.assertTrue(relay.accept(g2.grant_id, "s2", "p2", 300, now=0))
        worst_sum = 2 * radio.packet_downstream_envelope(300, 120.0, 64)
        delivered, actual_j, surplus_j = relay.forward_batch(now=0, succeeded=True)
        self.assertEqual(len(delivered), 2)
        self.assertLess(actual_j, worst_sum)
        self.assertGreater(surplus_j, 0.0)
        self.assertAlmostEqual(actual_j + surplus_j, worst_sum, places=12)
        ledger.check_invariant()

    def test_slow_coordinator_uses_only_remote_cache_and_differential_bills(self):
        radio = RadioModel()
        cache = RemoteStateCache()
        cache.receive(StateReport("n0", 0, 0, 0.8, 1.0, 0.01), arrived_round=0)
        cache.receive(StateReport("n1", 0, 0, 0.9, 1.0, 0.02), arrived_round=0)
        slow = SlowCoordinator(num_clusters=1, radio=radio)
        bill_ref = BillReference(gain=0.5, initial_j=0.001)
        caps = {"n0": 1.0, "n1": 1.0}
        heads, _, switched = slow.coordinate_topology(
            active_ids=["n0", "n1"],
            positions={"n0": (10.0, 10.0), "n1": (12.0, 10.0)},
            bs_pos=(50.0, 150.0),
            cache=cache,
            now=0,
            capacities=caps,
        )
        self.assertEqual(len(heads), 1)
        self.assertTrue(switched)
        slow.settle_bills_and_quotas(
            active_ids=["n0", "n1"], cache=cache, now=0, epoch=0,
            expires_round=50, bill_ref=bill_ref, capacities=caps,
        )
        val_after_first = bill_ref.value_j
        slow.settle_bills_and_quotas(
            active_ids=["n0", "n1"], cache=cache, now=1, epoch=1,
            expires_round=51, bill_ref=bill_ref, capacities=caps,
        )
        self.assertAlmostEqual(bill_ref.value_j, val_after_first, places=15)

    def test_lyapunov_price_increases_monotonically_as_battery_drops(self):
        p_high = lyapunov_energy_price(0.9, 1.0)
        p_mid = lyapunov_energy_price(0.5, 1.0)
        p_low = lyapunov_energy_price(0.1, 1.0)
        self.assertLessEqual(p_high, p_mid)
        self.assertLess(p_mid, p_low)

    def test_channel_outage_increases_with_distance_and_contention(self):
        ch = ChannelModel(mode="contention", mac_slots=16)
        p_near = ch.link_success_prob(20.0, contenders=1)
        p_far = ch.link_success_prob(150.0, contenders=1)
        p_busy = ch.link_success_prob(20.0, contenders=8)
        self.assertGreater(p_near, p_far)
        self.assertGreater(p_near, p_busy)


class CoReETCausalIsolationTests(unittest.TestCase):
    def test_1_source_missed_topology_is_invariant_to_bs_role_bill_and_epoch(self):
        """When n0 misses new topology/beacons/ACK sync, BS changes do not alter n0's actions or spend."""
        positions = [
            (50.0, 20.0), (50.0, 25.0), (45.0, 20.0),
            (50.0, 85.0), (48.0, 86.0), (52.0, 86.0),
        ]
        drop_n0_ctrl = tuple(
            (r, link, mcls)
            for r in range(5, 9)
            for link in ("BS->n0", "n3->n0", "n4->n0", "n5->n0", "n1->n0", "n2->n0")
            for mcls in ("topo_bcast", "topo_retry", "beacon", "report_ack", "data_bs_ack", "data_ch_ack")
        )
        h_a = [[0.0002] * 10 for _ in range(6)]
        h_b = [[0.0002] * 10 for _ in range(6)]
        h_b[3] = [0.0002, 0.0002, 0.0002, 0.50, 0.50, 0.50, 0.0002, 0.0002, 0.0002, 0.0002]
        h_b[4] = [0.0002, 0.0002, 0.0002, 0.50, 0.50, 0.50, 0.0002, 0.0002, 0.0002, 0.0002]
        tasks_a = [[(0, 300, t * 10 + 0), (1, 300, t * 10 + 1)] for t in range(10)]
        tasks_b = [
            [(0, 300, t * 10 + 0), (1, 300, t * 10 + 1)]
            + ([(3, 500, t * 10 + 2), (4, 500, t * 10 + 3)] if 2 <= t <= 5 else [])
            for t in range(10)
        ]

        scen = NetworkScenario(
            name="iso_test1",
            num_nodes=6,
            field_size_m=100.0,
            bs_position=(50.0, 150.0),
            capacity_j=1.0,
            initial_j=0.30,
            reserve_j=0.005,
            total_rounds=10,
            arrival_rate=1.0,
            base_energy_per_round=1e-4,
            channel=FaultInjectingChannel(mode="ideal", drop_rules=drop_n0_ctrl),
        )
        proto = ProtocolConfig(
            num_clusters=2,
            slow_period=5,
            grant_ttl=4,
            min_switch_interval=1,
            switch_margin_j=0.0,
            trigger_margin=0.0005,
            max_silence_rounds=2,
        )
        obs_a: list[dict] = []
        obs_b: list[dict] = []
        res_a = run_protocol_episode(
            "CoRe-ET", scen, ExogenousTraces(positions, h_a, tasks_a, [1.0] * 6),
            proto, seed=1, round_observer=obs_a.append,
        )
        res_b = run_protocol_episode(
            "CoRe-ET", scen, ExogenousTraces(positions, h_b, tasks_b, [1.0] * 6),
            proto, seed=1, round_observer=obs_b.append,
        )
        _assert_all_identities(self, res_a)
        _assert_all_identities(self, res_b)

        self.assertNotAlmostEqual(obs_a[5]["bs_bill_ref"], obs_b[5]["bs_bill_ref"], places=9)
        for t in range(5, 9):
            self.assertEqual(obs_a[t]["trigger_reasons"].get("n0"), obs_b[t]["trigger_reasons"].get("n0"), msg=f"t={t}")
            self.assertEqual(obs_a[t]["trigger_channels"].get("n0"), obs_b[t]["trigger_channels"].get("n0"), msg=f"t={t}")
            self.assertEqual(obs_a[t]["route_actions"].get("n0"), obs_b[t]["route_actions"].get("n0"), msg=f"t={t}")
            self.assertAlmostEqual(obs_a[t]["round_spent_j"]["n0"], obs_b[t]["round_spent_j"]["n0"], places=15, msg=f"t={t}")

    def test_2_ack_loss_separates_bs_cache_and_source_confirmation_then_recovers(self):
        """ACK loss at t=2 advances BS cache while source backs off and recovers at t=6."""
        positions = [(50.0, 40.0), (52.0, 40.0), (48.0, 40.0)]
        ch = FaultInjectingChannel(mode="ideal", drop_rules=((2, "BS->n0", "report_ack"),))
        scen = NetworkScenario(
            name="iso_test2",
            num_nodes=3,
            field_size_m=100.0,
            bs_position=(50.0, 150.0),
            capacity_j=1.0,
            initial_j=0.50,
            total_rounds=8,
            arrival_rate=0.0,
            base_energy_per_round=1e-4,
            channel=ch,
        )
        proto = ProtocolConfig(num_clusters=1, slow_period=10, max_silence_rounds=2, trigger_margin=10.0)
        traces = ExogenousTraces(positions, [[0.0] * 8 for _ in range(3)], [[] for _ in range(8)], [1.0] * 3)
        obs: list[dict] = []
        res = run_protocol_episode("CoRe-ET", scen, traces, proto, seed=2, round_observer=obs.append)
        _assert_all_identities(self, res)
        self.assertEqual(obs[2]["cache_gen"]["n0"], 2)
        self.assertEqual(obs[2]["last_confirmed_gen"]["n0"], 0)
        self.assertEqual(obs[6]["cache_gen"]["n0"], 6)
        self.assertEqual(obs[6]["last_confirmed_gen"]["n0"], 6)

    def test_3_invisible_ch_death_stops_service_immediately_while_bs_waits_for_timeout(self):
        """CH silent death keeps BS decisions identical until bs_dead_timeout elapses."""
        positions = [(50.0, 80.0), (50.0, 20.0), (52.0, 20.0), (48.0, 20.0)]
        tasks = [[(1, 300, t * 2), (2, 300, t * 2 + 1)] for t in range(20)]
        h_common = [[0.0 if i == 0 else 0.05 for _ in range(20)] for i in range(4)]
        h_alive_n0 = [[0.0002 if i == 0 else 0.05 for _ in range(20)] for i in range(4)]
        drop_n0_ul = tuple((r, "n0->BS", "report_ul") for r in range(3, 20))
        proto = ProtocolConfig(
            num_clusters=1,
            slow_period=6,
            grant_ttl=3,
            bs_dead_timeout=12,
            max_silence_rounds=3,
            min_switch_interval=1,
            grant_alloc_fraction=0.05,
        )
        scen = NetworkScenario(
            name="iso_test3",
            num_nodes=4,
            field_size_m=100.0,
            bs_position=(50.0, 150.0),
            capacity_j=1.0,
            initial_j=0.0012,
            reserve_j=0.0,
            total_rounds=20,
            arrival_rate=1.0,
            base_energy_per_round=0.00025,
            permanent_death=True,
            death_threshold_j=1e-6,
            channel=FaultInjectingChannel(mode="ideal", drop_rules=drop_n0_ul),
        )
        obs_dead: list[dict] = []
        obs_alive: list[dict] = []
        res_dead = run_protocol_episode(
            "CoRe-ET", scen, ExogenousTraces(positions, h_common, tasks, [1.0] * 4),
            proto, seed=3, round_observer=obs_dead.append,
        )
        res_alive = run_protocol_episode(
            "CoRe-ET", scen, ExogenousTraces(positions, h_alive_n0, tasks, [1.0] * 4),
            proto, seed=3, round_observer=obs_alive.append,
        )
        _assert_all_identities(self, res_dead)
        _assert_all_identities(self, res_alive)
        death_rounds = [o["round"] for o in obs_dead if not o["alive_perm"]["n0"]]
        self.assertTrue(len(death_rounds) > 0)
        t_d = death_rounds[0]
        self.assertTrue(obs_alive[t_d]["alive_perm"]["n0"])
        for t in range(t_d, 12):
            self.assertEqual(obs_dead[t]["bs_heads"], obs_alive[t]["bs_heads"], msg=f"t={t}")
            self.assertEqual(obs_dead[t]["bs_epoch"], obs_alive[t]["bs_epoch"], msg=f"t={t}")
        self.assertFalse(obs_dead[-1]["bs_believed_alive"]["n0"])
        self.assertNotIn("n0", obs_dead[-1]["bs_heads"])

    def test_4_epoch_handover_honors_unexpired_inflight_grants_and_settles_once(self):
        """Mid-epoch CH handover still honors unexpired in-flight grants until TTL expiry."""
        positions = [(50.0, 80.0), (50.0, 20.0), (52.0, 85.0), (48.0, 85.0)]
        drop_rules = tuple(
            [(r, link, mcls) for r in range(5, 10) for link in ("BS->n1", "n2->n1", "n3->n1", "n0->n1")
             for mcls in ("topo_bcast", "beacon", "report_ack", "data_bs_ack", "data_ch_ack")]
            + [(7, "n1->n0", "data_ch")]
        )
        h = [[0.03] * 12 for _ in range(4)]
        h[0] = [0.0] * 12
        tasks = [[(1, 300, t)] for t in range(12)]
        scen = NetworkScenario(
            name="iso_test4",
            num_nodes=4,
            field_size_m=100.0,
            bs_position=(50.0, 150.0),
            capacity_j=1.0,
            initial_j=0.145,
            reserve_j=0.005,
            total_rounds=12,
            arrival_rate=1.0,
            base_energy_per_round=0.008,
            channel=FaultInjectingChannel(mode="ideal", drop_rules=drop_rules),
        )
        proto = ProtocolConfig(
            num_clusters=1,
            slow_period=15,
            grant_ttl=10,
            min_switch_interval=5,
            switch_margin_j=0.0,
            grant_alloc_fraction=0.05,
        )
        obs: list[dict] = []
        res = run_protocol_episode(
            "CoRe-ET", scen, ExogenousTraces(positions, h, tasks, [1.0] * 4),
            proto, seed=4, round_observer=obs.append,
        )
        _assert_all_identities(self, res)
        self.assertEqual(res["post_admission_ch_refusals"], 0)
        self.assertEqual(res["grant_mismatch_drops"], 0)
        self.assertEqual(obs[0]["bs_heads"], ["n0"])
        self.assertNotEqual(obs[5]["bs_heads"], ["n0"])
        self.assertEqual(obs[6]["route_actions"].get("n1"), ["TX-CH"])
        self.assertGreater(obs[6]["admitted_ch_packets"], obs[5]["admitted_ch_packets"])
        self.assertEqual(obs[7]["admitted_ch_packets"], obs[6]["admitted_ch_packets"])
        self.assertAlmostEqual(obs[10]["relay_held_j"].get("n0", 0.0), 0.0, places=12)

    def test_5_channel_keyed_sampling_invariant_to_extra_control_message(self):
        ch = ChannelModel(mode="fading")
        rng_a = random.Random(42)
        rng_b = random.Random(42)
        k_data = (7, 12, "n0->BS", "data_bs", "p99", 0)
        k_ctrl = (7, 12, "n1->BS", "report_ul", "n1:5", 0)
        u_a = keyed_uniform(k_data)
        _ = ch.transmit_succeeds(rng_b, 95.0, is_control=True, sample_key=k_ctrl)
        u_b = keyed_uniform(k_data)
        self.assertEqual(u_a, u_b)
        self.assertEqual(
            ch.transmit_succeeds(rng_a, 95.0, sample_key=k_data),
            ch.transmit_succeeds(rng_b, 95.0, sample_key=k_data),
        )

    def test_6_theorem3a_battery_saturation_counterexample(self):
        ledger = EnergyLedger(capacity_j=1.0, initial_j=1.0, reserve_j=0.0)
        h_acc = ledger.harvest(0.4)
        self.assertAlmostEqual(h_acc, 0.0, places=15)
        self.assertTrue(ledger.pay(data_tx=0.4))
        self.assertAlmostEqual(ledger.battery_j, 0.6, places=15)
        theta, b_max = 0.70, 1.0
        for b0, h, eo in [(1.0, 0.4, 0.4), (0.5, 0.3, 0.2), (0.65, 0.2, 0.1), (0.2, 0.0, 0.1)]:
            led = EnergyLedger(capacity_j=b_max, initial_j=b0, reserve_j=0.0)
            ha = led.harvest(h)
            led.pay(data_tx=eo)
            b1 = led.battery_j
            y0 = max(0.0, theta * b_max - b0)
            y1 = max(0.0, theta * b_max - b1)
            lhs = 0.5 * (y1 * y1 - y0 * y0)
            rhs = y0 * (eo - ha) + 0.5 * ((eo - ha) ** 2)
            self.assertLessEqual(lhs, rhs + 1e-15)


class CoReETMechanismTests(unittest.TestCase):
    def test_relay_hotspot_demand_feedback_vs_uniform_and_shared_pool(self):
        sc = NetworkScenario(
            name="test_relay_hotspot_unit",
            num_nodes=40,
            field_size_m=100.0,
            bs_position=(50.0, 200.0),
            capacity_j=0.08,
            initial_j=0.03,
            total_rounds=80,
            arrival_rate=0.25,
            hotspot_fraction=0.20,
            hotspot_multiplier=8.0,
            hotspot_mode="relay_corridor",
            corridor_ch_harvest_boost=2.2,
            hotspot_harvest_boost=1.5,
            channel=ChannelModel(mode="fading"),
        )
        traces = generate_exogenous_traces(sc, seed=7)
        proto = core_et_default_config()
        res_core = run_protocol_episode("CoRe-ET", sc, traces, proto, seed=7)
        res_unif = run_protocol_episode("CoRe-ET-Uniform", sc, traces, proto, seed=7)
        res_pool = run_protocol_episode("CoRe-ET-SharedPool", sc, traces, proto, seed=7)

        _assert_energy_identity(self, res_core)
        _assert_all_identities(self, res_unif)
        _assert_all_identities(self, res_pool)

        self.assertEqual(res_core["ch_refusals"], 0)
        self.assertEqual(res_unif["ch_refusals"], 0)
        self.assertGreater(res_core["demand_samples_sent"], 0)
        self.assertGreater(res_core["demand_samples_received"], 0)
        self.assertGreater(res_core["min_source_service"], res_unif["min_source_service"])
        self.assertEqual(res_unif["demand_samples_sent"], 0)
        self.assertEqual(res_unif["demand_hints_sent"], 0)

    def test_mobile_sink_and_delayed_ack_safety(self):
        proto = core_et_default_config()
        mob = NetworkScenario(
            name="test_mobile_sink",
            num_nodes=30,
            field_size_m=150.0,
            bs_position=(75.0, 150.0),
            capacity_j=0.18,
            initial_j=0.06,
            total_rounds=60,
            arrival_rate=0.8,
            mobile_sink_speed_m_per_round=3.0,
            location_beacon_period=10,
            channel=ChannelModel(mode="fading"),
        )
        res_mob = run_protocol_episode("CoRe-ET", mob, generate_exogenous_traces(mob, seed=3), proto, seed=3)
        _assert_energy_identity(self, res_mob)
        self.assertEqual(res_mob["ch_refusals"], 0)
        self.assertGreater(res_mob["location_frames_received"], 0)

        delayed = NetworkScenario(
            name="test_delayed_ack",
            num_nodes=30,
            field_size_m=100.0,
            bs_position=(50.0, 150.0),
            capacity_j=0.5,
            initial_j=0.10,
            total_rounds=60,
            arrival_rate=1.2,
            async_queue_mode=True,
            async_ack_delay_rounds=2,
            channel=ChannelModel(mode="fading"),
        )
        res_del = run_protocol_episode("CoRe-ET", delayed, generate_exogenous_traces(delayed, seed=5), proto, seed=5)
        _assert_energy_identity(self, res_del)
        self.assertEqual(res_del["ch_refusals"], 0)
        self.assertGreater(res_del["acked_tasks"], 0)


if __name__ == "__main__":
    unittest.main()
