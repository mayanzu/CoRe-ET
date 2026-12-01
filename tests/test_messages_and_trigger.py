import unittest
from etecb.messaging import RemoteStateCache, StateReport
from etecb.trigger import EventTrigger


def report(sequence=0, generated=0, bill=0.01, battery=0.5):
    return StateReport("source", sequence, generated, battery, 1.0, bill)


class CacheTests(unittest.TestCase):
    def test_no_remote_state_exists_until_a_message_arrives(self):
        cache = RemoteStateCache()
        message = report()
        self.assertIsNone(cache.get("source", 1))
        self.assertTrue(cache.receive(message, 2))
        self.assertEqual(cache.get("source", 2).report, message)

    def test_future_and_backwards_delivery_are_rejected(self):
        cache = RemoteStateCache()
        with self.assertRaises(ValueError):
            cache.receive(report(generated=3), 2)
        cache.receive(report(), 2)
        with self.assertRaises(ValueError):
            cache.get("source", 1)

    def test_duplicate_does_not_refresh_arrival_or_counter(self):
        cache = RemoteStateCache()
        cache.receive(report(), 1)
        self.assertFalse(cache.receive(report(bill=0.8), 3))
        state = cache.get("source", 3)
        self.assertEqual(state.received_round, 1)
        self.assertEqual(state.report.cumulative_bill_j, 0.01)

    def test_new_counter_cannot_regress(self):
        cache = RemoteStateCache()
        cache.receive(report(), 0)
        with self.assertRaises(ValueError):
            cache.receive(report(sequence=1, generated=1, bill=0.001), 1)
        self.assertEqual(cache.get("source", 1).report.sequence, 0)

    def test_interval_includes_partial_round_and_generation_delay(self):
        cache = RemoteStateCache()
        cache.receive(report(generated=0), 2)
        state = cache.get("source", 2)
        lo, hi = state.battery_interval(2, max_harvest_j=0.1, max_consumption_j=0.05)
        self.assertAlmostEqual(lo, 0.35)
        self.assertAlmostEqual(hi, 0.8)
        with self.assertRaises(ValueError):
            state.battery_interval(1, max_harvest_j=0, max_consumption_j=0)


class TriggerTests(unittest.TestCase):
    def test_report_cost_can_suppress_an_error_trigger(self):
        trigger = EventTrigger(5, 1000, 0.01)
        common = dict(now=1, last_confirmed_generation=0, score_error_proxy=0.1)
        self.assertEqual(trigger.decide(**common, report_cost_j=0.00001).reason, "score_error")
        self.assertFalse(trigger.decide(**common, report_cost_j=0.001).send)

    def test_bootstrap_timeout_and_critical_conditions(self):
        trigger = EventTrigger(5)
        common = dict(score_error_proxy=0, report_cost_j=1)
        self.assertEqual(trigger.decide(now=0, last_confirmed_generation=None, **common).reason, "bootstrap")
        self.assertEqual(trigger.decide(now=5, last_confirmed_generation=0, **common).reason, "timeout")
        self.assertEqual(trigger.decide(now=1, last_confirmed_generation=0, critical=True, **common).reason, "critical")

    def test_future_confirmation_and_nan_error_are_rejected(self):
        trigger = EventTrigger()
        with self.assertRaises(ValueError):
            trigger.decide(now=1, last_confirmed_generation=2, score_error_proxy=0, report_cost_j=0)
        with self.assertRaises(ValueError):
            trigger.decide(now=1, last_confirmed_generation=0, score_error_proxy=float("nan"), report_cost_j=0)


if __name__ == "__main__":
    unittest.main()
