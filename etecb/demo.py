"""Run a deterministic, explicitly synthetic one-packet mechanism illustration."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tomllib
from .controller import LocalRouter, RelayOffer, should_switch_topology
from .credit import BillReference, ServiceDebt, SourceCredit
from .energy import EnergyLedger, RadioModel
from .messaging import RemoteStateCache, StateReport
from .relay import RelayCreditLedger
from .trigger import EventTrigger


def run_demo(config: dict) -> dict:
    radio = RadioModel(**config["radio"])
    e, c, r, q = (config[x] for x in ("energy", "control", "routing", "credit"))
    source = EnergyLedger(e["capacity_j"], e["source_initial_j"], e["reserve_j"])
    relay_energy = EnergyLedger(e["capacity_j"], e["relay_initial_j"], e["reserve_j"])
    cache = RemoteStateCache()
    trigger = EventTrigger(c["max_silence_rounds"], c["energy_weight_per_j"], c["margin"])
    report_cost = radio.tx(c["report_bits"], r["source_bs_distance_m"])
    report_ack = radio.rx(c["ack_bits"])
    bootstrap = trigger.decide(now=0, last_confirmed_generation=None,
                               score_error_proxy=0, report_cost_j=report_cost + report_ack)
    if not source.pay(telemetry_tx=report_cost):
        raise ValueError("demo source cannot afford the status report")
    # The snapshot is generated AFTER the uplink debit, BEFORE the ACK debit.
    report = StateReport("source-0", 0, 0, source.battery_j, source.capacity_j, source.spent_j)
    cache.receive(report, arrived_round=0)  # explicit ideal successful delivery
    if not source.pay(report_ack_rx=report_ack):
        raise ValueError("demo source cannot afford the report ACK")

    # Grant transmission is an actual, explicitly paid control transaction.
    grant_tx = radio.tx(c["grant_bits"], r["source_ch_distance_m"])
    grant_rx = radio.rx(c["grant_bits"])
    if not relay_energy.pay(grant_tx=grant_tx) or not source.pay(grant_rx=grant_rx):
        raise ValueError("demo cannot afford the delivered relay grant")
    relay = RelayCreditLedger("ch-0", relay_energy, radio, r["ch_bs_distance_m"])
    grant = relay.issue("source-0", q["relay_grant_j"], now=0, expires_round=q["expires_round"])
    if grant is None:
        raise ValueError("demo relay cannot collateralize its grant")
    offer = RelayOffer(grant, 0, grant.amount_j, r["source_ch_distance_m"], r["ch_bs_distance_m"])
    credit = SourceCredit(0, 0, q["expires_round"], q["source_quota_j"])
    debt = ServiceDebt(r["target_completion"], r["initial_service_debt"])
    router = LocalRouter(radio, r["energy_scale_j"])
    choice = router.choose(source_id="source-0", bits=r["payload_bits"], now=0,
                           energy=source, credit=credit, service_weight=debt.value,
                           bs_distance_m=r["source_bs_distance_m"], ack_bits=c["ack_bits"], offer=offer)
    delivered = False
    if choice.action != "DROP":
        # A source transmission pays even if a stale offer is rejected later.
        if not source.pay(data_tx=choice.source_tx_j) or not credit.consume(choice.source_tx_j, 0):
            raise AssertionError("selected source action was not affordable")
        if choice.action == "TX-CH":
            accepted = relay.accept(grant.grant_id, "source-0", "packet-0", r["payload_bits"], now=0)
            delivered = accepted and relay.forward("source-0", "packet-0", now=0)
        else:
            delivered = True
        if delivered and not source.pay(delivery_ack_rx=choice.ack_rx_j):
            raise AssertionError("selected action lost its ACK headroom")
    debt.update(offered=1, delivered=int(delivered))
    cached = cache.get("source-0", now=1)
    # Pure local battery change proxy, not exact VoI or a global error certificate.
    error_proxy = abs(source.battery_j - cached.report.battery_j) * c["score_sensitivity_per_j"]
    next_trigger = trigger.decide(now=1, last_confirmed_generation=0,
                                  score_error_proxy=error_proxy, report_cost_j=report_cost + report_ack)
    # This next decision is NOT transmitted; the remote cache remains unchanged.
    reference = BillReference(q["reference_gain"], q["initial_reference_j"])
    # First report has a known zero baseline counter; use only received evidence.
    # Full asynchronous cycle settlement and relay reports are not integrated yet.
    reference.update([cached.report.cumulative_bill_j])
    source.check_invariant()
    relay_energy.check_invariant()
    return {
        "mode": "synthetic mechanism demo; not network performance results",
        "baseline_integrated": False,
        "bootstrap_trigger": asdict(bootstrap),
        "route": asdict(choice),
        "delivered_under_ideal_demo_link": delivered,
        "service_debt": debt.value,
        "next_trigger_not_transmitted": asdict(next_trigger),
        "remote_report_sequence_still": cached.report.sequence,
        "remote_bill_counter_j": cached.report.cumulative_bill_j,
        "source_actual_bill_j": source.spent_j,
        "source_costs_j": source.expenditure,
        "relay_costs_j": relay_energy.expenditure,
        "relay_outstanding_hold_j": relay_energy.held_j,
        "bill_reference_j": reference.value_j,
        "topology_switch_example": should_switch_topology(0.006, 0.005, 0.002),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/demo.toml")
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    print(json.dumps(run_demo(config), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
