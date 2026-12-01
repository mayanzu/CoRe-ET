import math
import random
import unittest
from etecb.credit import BillReference, ServiceDebt, SourceCredit
from etecb.energy import EnergyLedger, RadioModel


class EnergyTests(unittest.TestCase):
    def test_unaffordable_multicomponent_payment_is_atomic(self):
        ledger = EnergyLedger(1, 0.5, 0.1)
        self.assertFalse(ledger.pay(tx=0.3, ack=0.2))
        self.assertEqual(ledger.battery_j, 0.5)
        self.assertEqual(ledger.expenditure, {})

    def test_held_energy_cannot_be_spent_as_own_traffic(self):
        ledger = EnergyLedger(1, 0.8, 0.1)
        self.assertTrue(ledger.hold("relay", 0.5))
        self.assertFalse(ledger.pay(own_tx=0.3))
        self.assertTrue(ledger.settle("relay", 0.4))
        self.assertAlmostEqual(ledger.battery_j, 0.4)
        self.assertAlmostEqual(ledger.held_j, 0)
        self.assertFalse(ledger.settle("relay", 0.4))

    def test_split_promise_does_not_double_count_receive_cost(self):
        ledger = EnergyLedger(1, 0.9, 0.1)
        ledger.hold("grant", 0.6)
        self.assertTrue(ledger.commit_from_hold("grant", "packet", 0.1, 0.2))
        self.assertAlmostEqual(ledger.battery_j, 0.8)
        self.assertAlmostEqual(ledger.held_j, 0.5)
        self.assertAlmostEqual(ledger.spent_j, 0.1)
        self.assertTrue(ledger.settle("packet", 0.15))
        self.assertAlmostEqual(ledger.spent_j, 0.25)
        ledger.check_invariant()

    def test_random_legal_operations_preserve_energy_conservation(self):
        rng = random.Random(19)
        ledger = EnergyLedger(1, 0.5, 0.05)
        accepted_harvest = 0.0
        for step in range(250):
            accepted_harvest += ledger.harvest(rng.random() * 0.025)
            ledger.pay(background=rng.random() * 0.01)
            key = str(step)
            if ledger.hold(key, rng.random() * 0.03):
                if step % 2:
                    ledger.settle(key, ledger.held(key) * 0.75)
                else:
                    ledger.release(key)
            ledger.check_invariant()
        self.assertAlmostEqual(ledger.battery_j + ledger.spent_j, 0.5 + accepted_harvest)

    def test_nan_negative_and_bool_are_rejected(self):
        ledger = EnergyLedger(1, 0.5)
        for value in (float("nan"), float("inf"), -0.1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ledger.pay(tx=value)

    def test_radio_model_is_continuous_at_pathloss_threshold(self):
        radio = RadioModel()
        d0 = math.sqrt(radio.free_space_j_per_bit_m2 / radio.multipath_j_per_bit_m4)
        self.assertAlmostEqual(radio.tx(300, d0 - 1e-7), radio.tx(300, d0 + 1e-7), places=11)
        self.assertEqual(radio.downstream(0, 10), 0)

    def test_fixed_tx_model_ignores_distance_and_rejects_zero(self):
        radio = RadioModel(fixed_tx_j_per_bit=1e-6)
        self.assertEqual(radio.tx(300, 10), radio.tx(300, 1000))
        self.assertAlmostEqual(radio.tx(300, 10), 300e-6)
        with self.assertRaises(ValueError):
            RadioModel(fixed_tx_j_per_bit=0.0)

    def test_background_payment_rebuilds_escrow_without_leaking_held_energy(self):
        ledger = EnergyLedger(1, 0.5, 0.1)
        paid = ledger.pay_background(0.1, 0.2)
        self.assertAlmostEqual(paid, 0.1)
        self.assertAlmostEqual(ledger.battery_j, 0.4)
        self.assertAlmostEqual(ledger.held_j, 0.2)
        self.assertAlmostEqual(ledger.expenditure["background"], 0.1)
        paid_again = ledger.pay_background(0.1, 0.2)
        self.assertAlmostEqual(paid_again, 0.1)
        self.assertAlmostEqual(ledger.held_j, 0.2)
        ledger.check_invariant()


class CreditTests(unittest.TestCase):
    def test_credit_expiry_is_half_open_and_failure_does_not_consume(self):
        credit = SourceCredit(1, 2, 5, 0.1)
        self.assertFalse(credit.consume(0.01, 1))
        self.assertTrue(credit.consume(0.04, 2))
        self.assertFalse(credit.consume(0.07, 4))
        self.assertFalse(credit.consume(0.01, 5))
        self.assertAlmostEqual(credit.spent_j, 0.04)

    def test_debt_implies_finite_window_service_inequality(self):
        debt = ServiceDebt(0.8, 2.0)
        for offered, delivered in ((2, 1), (3, 0), (1, 1), (4, 4)):
            debt.update(offered, delivered)
        self.assertGreaterEqual(debt.delivered + 1e-12,
                                0.8 * debt.offered - debt.value + 2.0)
        with self.assertRaises(ValueError):
            debt.update(1, 2)

    def test_bill_reference_preserves_scale_and_skips_idle_nodes(self):
        reference = BillReference(0.5, 0.002)
        self.assertAlmostEqual(reference.update([0, 0.004]), 0.003)
        self.assertAlmostEqual(reference.update([0, 0]), 0.003)
        self.assertGreater(reference.quota(battery_j=0.5, capacity_j=1), 0)

    def test_leaky_bounded_debt_stays_bounded_under_overload(self):
        debt = ServiceDebt(0.95, initial=1.0, decay=0.05, max_debt=10.0)
        for _ in range(100):
            debt.update(offered=4, delivered=0)
        self.assertLessEqual(debt.value, 10.0)
        self.assertGreater(debt.value, 9.0)
        prev = debt.value
        debt.update(offered=0, delivered=0)
        self.assertAlmostEqual(debt.value, 0.95 * prev)


if __name__ == "__main__":
    unittest.main()
