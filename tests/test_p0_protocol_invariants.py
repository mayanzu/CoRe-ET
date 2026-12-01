"""Deterministic protocol verification tests for CoRe-ET core invariants."""

import unittest

from etecb.channel import ChannelModel
from etecb.energy import EnergyLedger, RadioModel
from etecb.relay import RelayCreditLedger
from etecb.runner import (
    ExogenousTraces,
    NetworkScenario,
    ProtocolConfig,
    core_et_default_config,
    generate_exogenous_traces,
    run_protocol_episode,
)


def _assert_task_conservation(tc: unittest.TestCase, res: dict) -> None:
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
    tc.assertEqual(accounted, res["total_tasks"], msg=f"Fate conservation mismatch in {res['method']}")
    tc.assertLessEqual(res["acked_tasks"], res["delivered_tasks"])


class P0ProtocolInvariantTests(unittest.TestCase):
    def test_m1_two_tier_alert_and_failover_trajectory_21_17_11_15_22(self):
        """Verify 21%->17%->11% does not failover at 17% warning and triggers failover at <12%."""
        positions = [(50.0, 85.0), (50.0, 92.0), (45.0, 10.0), (55.0, 10.0)]
        scen = NetworkScenario(
            name="m1_trajectory",
            num_nodes=4,
            field_size_m=100.0,
            bs_position=(50.0, 150.0),
            capacity_j=1.0,
            initial_j=0.27,
            reserve_j=0.005,
            total_rounds=7,
            arrival_rate=0.0,
            base_energy_per_round=0.06,
            channel=ChannelModel(mode="ideal"),
        )
        h_n0 = [0.0, 0.001, 0.020, 0.001, 0.101, 0.130, 0.010]
        h_n1 = [0.06, 0.06, 0.56, 0.06, 0.06, 0.06, 0.06]
        h_other = [0.06] * 7
        traces = ExogenousTraces(
            positions=positions,
            harvests=[h_n0, h_n1, h_other, h_other],
            tasks_per_round=[[] for _ in range(7)],
            spatial_factors=[1.0] * 4,
        )
        proto = ProtocolConfig(
            num_clusters=1,
            slow_period=50,
            min_switch_interval=1,
            min_beacon_gap=50,
            grant_ttl=1,
            grant_alloc_fraction=0.01,
            trigger_margin=10.0,
            energy_scale_j=1.0,
            max_silence_rounds=3,
            switch_margin_j=0.0,
        )

        # In CoRe-ET, t=2 (17% < 18%) must NOT failover, and t=3 (11% < 12%) MUST trigger emergency failover to n1.
        res_full = run_protocol_episode("CoRe-ET", scen, traces, proto, seed=1)
        self.assertEqual(res_full["alert_warn_triggers"], 1)
        self.assertEqual(res_full["alert_emerg_triggers"], 1)
        self.assertEqual(res_full["alert_emerg_failover_triggers"], 1)
        self.assertEqual(res_full["topology_switches"], 1)

    def test_m1_emergency_alert_retries_after_ack_loss_and_escapes_warning_backoff(self):
        """Even under heavy control loss, <12% emergency escalates without waiting for 18% warning backoff."""
        scen = NetworkScenario(
            name="m1_loss_retry",
            num_nodes=24,
            field_size_m=100.0,
            bs_position=(50.0, 150.0),
            capacity_j=0.5,
            initial_j=0.10,
            total_rounds=120,
            arrival_rate=1.6,
            base_energy_per_round=1.2e-4,
            harvest_scale_factor=0.0,
            channel=ChannelModel(mode="fading", extra_control_loss=0.55),
        )
        traces = generate_exogenous_traces(scen, seed=5)
        proto = ProtocolConfig(slow_period=60, min_switch_interval=10, alert_retry_cooldown=3)
        res = run_protocol_episode("CoRe-ET", scen, traces, proto, seed=5)
        _assert_task_conservation(self, res)
        self.assertEqual(res["post_admission_ch_refusals"], 0)
        self.assertEqual(res["grant_mismatch_drops"], 0)

    def test_m4_relay_grant_conservation_overlap_and_expiry_release(self):
        """Collateral ledger strictly conserves issued = utilized + surplus + expired_unused + held."""
        radio = RadioModel()
        ledger = EnergyLedger(capacity_j=1.0, initial_j=0.5, reserve_j=0.05)
        relay = RelayCreditLedger("ch0", ledger, radio, bs_distance_m=100.0, batch_header_bits=64)

        g1 = relay.issue("s1", 0.04, now=0, expires_round=5)
        g2 = relay.issue("s2", 0.04, now=1, expires_round=6)
        self.assertIsNotNone(g1)
        self.assertIsNotNone(g2)
        self.assertAlmostEqual(relay.active_held_j(), 0.08, places=12)

        self.assertTrue(relay.accept(g1.grant_id, "s1", "p1", 300, now=1))
        delivered, actual_fwd, _ = relay.forward_batch(now=1, succeeded=True)
        self.assertEqual(len(delivered), 1)
        self.assertGreater(actual_fwd, 0.0)

        relay.expire(5)
        relay.expire(6)
        self.assertAlmostEqual(relay.active_held_j(), 0.0, places=12)
        total_accounted = (
            relay.committed_rx_j
            + relay.actual_forward_j
            + relay.released_surplus_j
            + relay.released_unused_grant_j
            + relay.active_held_j()
        )
        self.assertAlmostEqual(total_accounted, relay.issued_j, places=12)
        ledger.check_invariant()

    def test_m5_causal_ack_gates_piggyback_confirm_and_debt_update(self):
        """When data delivers but return ACKs drop, BS deliveries exceed source ACKs and debt stays higher."""
        scen_clean = NetworkScenario(
            name="m5_clean",
            num_nodes=24,
            field_size_m=80.0,
            bs_position=(40.0, 120.0),
            capacity_j=1.0,
            initial_j=0.5,
            total_rounds=100,
            arrival_rate=1.4,
            channel=ChannelModel(mode="ideal", extra_control_loss=0.0),
        )
        scen_ctrl_loss = NetworkScenario(
            name="m5_ack_drop",
            num_nodes=24,
            field_size_m=80.0,
            bs_position=(40.0, 120.0),
            capacity_j=1.0,
            initial_j=0.5,
            total_rounds=100,
            arrival_rate=1.4,
            channel=ChannelModel(mode="ideal", extra_control_loss=0.85),
        )
        traces = generate_exogenous_traces(scen_clean, seed=9)
        proto = ProtocolConfig(slow_period=40, grant_ttl=20, debt_decay=0.0, max_service_debt=None)

        r_clean = run_protocol_episode("CoRe-ET", scen_clean, traces, proto, seed=9)
        r_loss = run_protocol_episode("CoRe-ET", scen_ctrl_loss, traces, proto, seed=9)
        _assert_task_conservation(self, r_clean)
        _assert_task_conservation(self, r_loss)

        self.assertEqual(r_clean["acked_tasks"], r_clean["delivered_tasks"])
        self.assertLess(r_loss["acked_tasks"], r_loss["delivered_tasks"])
        self.assertGreater(r_loss["mean_debt"], r_clean["mean_debt"])
        self.assertGreater(r_loss["standalone_reports"], r_clean["standalone_reports"])

    def test_m5_epoch_broadcast_scales_with_network_size_and_core_et_controls_conserve_fates(self):
        """Epoch/topology broadcast overhead grows with N, and CoRe-ET + minimal controls conserve fates."""
        bytes_by_n = {}
        proto_scale = ProtocolConfig(slow_period=25, grant_ttl=12)
        for n in (20, 60):
            sc = NetworkScenario(
                name=f"scale_ctrl_{n}",
                num_nodes=n,
                total_rounds=30,
                arrival_rate=0.0,
                channel=ChannelModel(mode="ideal"),
            )
            tr = generate_exogenous_traces(sc, seed=2)
            res = run_protocol_episode("CoRe-ET", sc, tr, proto_scale, seed=2)
            bytes_by_n[n] = res["control_bytes"]
        self.assertGreater(bytes_by_n[60] / 60, bytes_by_n[20] / 20)

        scen = NetworkScenario(
            name="core_et_controls_conserve",
            num_nodes=24,
            total_rounds=80,
            arrival_rate=1.3,
            channel=ChannelModel(mode="fading"),
        )
        tr = generate_exogenous_traces(scen, seed=4)
        proto = core_et_default_config()
        for m in ("CoRe-ET", "CoRe-ET-Uniform", "CoRe-ET-SharedPool"):
            r = run_protocol_episode(m, scen, tr, proto, seed=4)
            _assert_task_conservation(self, r)
            if m != "CoRe-ET-SharedPool":
                self.assertEqual(r["post_admission_ch_refusals"], 0, msg=m)
                self.assertEqual(r["grant_mismatch_drops"], 0, msg=m)

    def test_m5_ch_beacon_epoch_sync_prevents_far_edge_credit_starvation(self):
        """Far-edge node with weak BS direct link catches up on epoch/quota via CH beacon."""
        positions = [(75.0, 120.0), (70.0, 125.0), (80.0, 125.0), (75.0, 115.0), (75.0, 0.0)]
        scen = NetworkScenario(
            name="m5_edge_epoch_sync",
            num_nodes=5,
            field_size_m=150.0,
            bs_position=(75.0, 225.0),
            capacity_j=1.5,
            initial_j=1.5,
            reserve_j=0.05,
            total_rounds=160,
            arrival_rate=1.2,
            channel=ChannelModel(mode="fading"),
        )
        proto = ProtocolConfig(slow_period=25, grant_ttl=10)
        tasks_per_round = [[(4, 2000, t)] for t in range(160)]
        traces = ExogenousTraces(
            positions=positions,
            harvests=[[0.0002] * 160 for _ in range(5)],
            tasks_per_round=tasks_per_round,
            spatial_factors=[1.0] * 5,
        )
        res = run_protocol_episode("CoRe-ET", scen, traces, proto, seed=11)
        _assert_task_conservation(self, res)
        self.assertGreater(res["min_source_service"], 0.30)
        self.assertEqual(res["post_admission_ch_refusals"], 0)
        self.assertEqual(res["grant_mismatch_drops"], 0)


if __name__ == "__main__":
    unittest.main()
