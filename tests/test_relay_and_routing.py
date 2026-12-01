import unittest
from dataclasses import replace
from etecb.controller import LocalRouter, RelayOffer, should_switch_topology
from etecb.credit import SourceCredit
from etecb.energy import EnergyLedger, RadioModel
from etecb.relay import RelayCreditLedger
from etecb.runner import NetworkScenario, ProtocolConfig, generate_exogenous_traces, run_protocol_episode


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.energy = EnergyLedger(0.05, 0.02, 0.002)
        self.radio = RadioModel()
        self.relay = RelayCreditLedger("ch", self.energy, self.radio, 90)
        self.grant = self.relay.issue("a", 0.004, now=0, expires_round=2)

    def test_different_sources_cannot_overcommit_one_battery(self):
        self.assertIsNone(self.relay.issue("b", 0.015, now=0, expires_round=2))
        self.assertIsNotNone(self.relay.issue("b", 0.003, now=0, expires_round=2))
        self.energy.check_invariant()

    def test_wrong_owner_and_exact_expiry_are_rejected(self):
        self.assertFalse(self.relay.accept(self.grant.grant_id, "b", "p", 300, now=0))
        self.assertFalse(self.relay.accept(self.grant.grant_id, "a", "p", 300, now=2))
        self.assertEqual(self.energy.spent_j, 0)

    def test_duplicate_packet_is_not_received_or_forwarded_twice(self):
        self.assertTrue(self.relay.accept(self.grant.grant_id, "a", "p", 300, now=0))
        rx_spent = self.energy.spent_j
        self.assertFalse(self.relay.accept(self.grant.grant_id, "a", "p", 300, now=0))
        self.assertEqual(self.energy.spent_j, rx_spent)
        self.assertTrue(self.relay.forward("a", "p", now=0))
        final = self.energy.spent_j
        self.assertFalse(self.relay.forward("a", "p", now=0))
        self.assertEqual(self.energy.spent_j, final)
        self.assertFalse(self.relay.accept(self.grant.grant_id, "a", "p", 300, now=0))
        self.energy.check_invariant()

    def test_failed_onward_attempt_still_pays(self):
        self.relay.accept(self.grant.grant_id, "a", "p", 300, now=0)
        expected = self.radio.rx(300) + self.radio.downstream(300, 90)
        self.assertFalse(self.relay.forward("a", "p", now=0, succeeded=False))
        self.assertAlmostEqual(self.energy.spent_j, expected)
        self.relay.expire(2)
        self.assertAlmostEqual(self.energy.held_j, 0)

    def test_expired_fresh_task_releases_hold_without_free_success(self):
        self.relay.accept(self.grant.grant_id, "a", "p", 300, now=0)
        self.assertFalse(self.relay.forward("a", "p", now=1))
        self.assertAlmostEqual(self.energy.spent_j, self.radio.rx(300))
        self.relay.expire(2)
        self.assertEqual(self.energy.held_j, 0)

    def test_existing_commitment_protects_forwarding_from_own_spend(self):
        self.relay.accept(self.grant.grant_id, "a", "p", 300, now=0)
        self.assertFalse(self.energy.pay(own_tx=0.017))
        self.assertTrue(self.relay.forward("a", "p", now=0))

    def test_weighted_grants_use_fresh_admissions_with_a_cap(self):
        ledger = RelayCreditLedger("ch2", self.energy, self.radio, 90, weighted=True)
        members = ["a", "b", "c"]
        nominal = self.radio.rx(300) + self.radio.packet_downstream_envelope(300, 90)

        def allocate():
            return ledger.weighted_grant_amounts(
                members, members, available_budget_j=0.009, unrestricted_budget_j=0.009,
                nominal_cost_j=nominal,
            )

        initial = allocate()
        self.assertEqual(initial["a"], initial["b"])
        grant = ledger.issue("a", 0.004, now=0, expires_round=2)
        for packet in ("p1", "p2", "p3"):
            self.assertTrue(ledger.accept(grant.grant_id, "a", packet, 300, now=0))
        self.assertFalse(ledger.accept(grant.grant_id, "a", "p3", 300, now=0))
        updated = allocate()
        self.assertGreater(updated["a"], updated["b"])
        self.assertEqual(updated["b"], updated["c"])
        self.assertLessEqual(updated["a"], 0.0045)
        self.assertLessEqual(sum(updated.values()), 0.009 + 1e-15)
        ledger.discard_on_power_loss()
        self.assertAlmostEqual(self.energy.held_j, self.grant.amount_j)
        self.energy.check_invariant()


    def test_demand_reallocation_respects_floor_budget_and_sample_age(self):
        self.assertTrue(self.relay.record_demand("a", (2, 8), now=3))
        self.assertTrue(self.relay.record_demand("b", (2, 2), now=3))
        self.assertFalse(self.relay.record_demand("a", (1, 0), now=3))
        self.assertFalse(self.relay.record_demand("a", (4, 8), now=3))
        members = ["a", "b", "c"]
        amounts = self.relay.demand_grant_amounts(members, budget_j=0.009,
                                                  nominal_cost_j=0.001, now=4, max_age=5)
        self.assertGreater(amounts["a"], amounts["c"])
        self.assertGreaterEqual(amounts["b"], 0.002)
        self.assertAlmostEqual(sum(amounts.values()), 0.009)
        self.assertAlmostEqual(self.relay.remaining(self.grant.grant_id), self.grant.amount_j)
        expired = self.relay.demand_grant_amounts(members, budget_j=0.009,
                                                  nominal_cost_j=0.001, now=8, max_age=5)
        self.assertEqual(len(set(expired.values())), 1)

    def test_overflow_hint_is_consumed_only_inside_its_window(self):
        self.assertFalse(self.relay.has_recent_overflow(["a"], now=3, within=5))
        self.assertTrue(self.relay.record_demand("a", (2, 8), now=3, overflow=True))
        self.assertTrue(self.relay.has_recent_overflow(["a"], now=5, within=4))
        self.assertFalse(self.relay.has_recent_overflow(["a"], now=8, within=4))
        self.assertFalse(self.relay.has_recent_overflow(["b"], now=5, within=4))


class ProtocolConfigTests(unittest.TestCase):
    def test_short_demand_ttl_requires_overflow_hints(self):
        with self.assertRaises(ValueError):
            ProtocolConfig(demand_short_grant_ttl=8)
        with self.assertRaises(ValueError):
            ProtocolConfig(demand_aware_grants=True, demand_short_grant_ttl=8)
        accepted = ProtocolConfig(
            demand_aware_grants=True,
            demand_overflow_hint=True,
            demand_short_grant_ttl=8,
            demand_ttl_hysteresis=True,
            selective_grant_refresh=True,
        )
        self.assertEqual(accepted.demand_short_grant_ttl, 8)

    def test_route_cost_ttl_requires_its_own_startup_rule(self):
        with self.assertRaises(ValueError):
            ProtocolConfig(
                demand_aware_grants=True,
                demand_overflow_hint=True,
                demand_short_grant_ttl=8,
                relay_cost_aware_ttl=True,
                demand_ttl_hysteresis=True,
            )
        accepted = ProtocolConfig(
            demand_aware_grants=True,
            demand_overflow_hint=True,
            demand_short_grant_ttl=8,
            relay_cost_aware_ttl=True,
        )
        self.assertTrue(accepted.relay_cost_aware_ttl)

class RelayRestartTests(unittest.TestCase):
    def test_restart_with_collateral_and_inflight_acks(self):
        scenario = NetworkScenario("restart", num_nodes=20, total_rounds=60, initial_j=0.65,
                                   async_queue_mode=True, async_uplink_delay_rounds=1)
        traces = generate_exogenous_traces(scenario, seed=102)
        reboot = replace(scenario, cold_start=(17, 4))
        result = run_protocol_episode("CoRe-ET", reboot, traces,
                                      ProtocolConfig(fragmented_topology=True, weighted_relay_grants=True), seed=102)
        self.assertGreater(result["cold_start_released_j"], 0)
        self.assertGreater(result["cold_start_relay_drops"], 0)
        self.assertEqual(result["grant_mismatch_drops"], 0)
        self.assertEqual(result["post_admission_batch_refusals"], 0)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.radio = RadioModel()
        self.source = EnergyLedger(0.05, 0.02, 0.002)
        self.credit = SourceCredit(0, 0, 5, 0.004)
        self.router = LocalRouter(self.radio)
        self.common = dict(source_id="a", bits=300, energy=self.source,
                           credit=self.credit, service_weight=1, bs_distance_m=150)
        relay = RelayCreditLedger("ch", EnergyLedger(0.05, 0.02), self.radio, 90)
        grant = relay.issue("a", 0.003, now=0, expires_round=2)
        self.offer = RelayOffer(grant, 1, grant.amount_j, 20, 90)

    def test_unreceived_or_expired_offer_cannot_influence_route(self):
        self.assertEqual(self.router.choose(now=0, offer=self.offer, **self.common).action, "TX-BS")
        self.assertEqual(self.router.choose(now=1, offer=self.offer, **self.common).action, "TX-CH")
        self.assertEqual(self.router.choose(now=2, offer=self.offer, **self.common).action, "TX-BS")

    def test_quota_blocked_relay_demand_is_observed_without_authorizing_it(self):
        depleted = replace(self.offer, remaining_j=0.0)
        result = self.router.choose(now=1, offer=depleted, observe_relay_demand=True, **self.common)
        self.assertTrue(result.relay_requested)
        self.assertEqual(result.action, "TX-BS")
        expired = self.router.choose(now=2, offer=depleted, observe_relay_demand=True, **self.common)
        self.assertFalse(expired.relay_requested)

    def test_depleted_source_credit_forces_drop_despite_available_battery(self):
        self.credit.consume(self.credit.quota_j, 0)
        self.assertEqual(self.router.choose(now=1, offer=self.offer, **self.common).action, "DROP")

    def test_ack_cost_is_included_in_affordability(self):
        tx = self.radio.tx(300, 150)
        self.common["energy"] = EnergyLedger(1, tx + 1e-8)
        self.assertEqual(self.router.choose(now=0, **self.common).action, "DROP")

    def test_topology_update_requires_net_benefit(self):
        self.assertFalse(should_switch_topology(0.006, 0.005, 0.002))
        self.assertTrue(should_switch_topology(0.006, 0.002, 0.002))


if __name__ == "__main__":
    unittest.main()
