"""Standalone synthetic episode runner for CoRe-ET (pure Python stdlib)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etecb.channel import ChannelModel
from etecb.runner import (
    NetworkScenario,
    VALID_METHODS,
    core_et_default_config,
    generate_exogenous_traces,
    run_protocol_episode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=VALID_METHODS,
        default="CoRe-ET",
        help="CoRe-ET protocol or minimal grant-allocation control (default: CoRe-ET)",
    )
    parser.add_argument(
        "--scenario",
        choices=("scarcity", "relay_hotspot", "mobile_sink"),
        default="scarcity",
        help="Evaluation scenario preset (default: scarcity)",
    )
    parser.add_argument("--nodes", type=int, default=80, help="Number of sensor nodes")
    parser.add_argument("--rounds", type=int, default=240, help="Simulation rounds")
    parser.add_argument("--seed", type=int, default=1, help="Deterministic random seed")
    parser.add_argument(
        "--arrival-rate",
        type=float,
        default=None,
        help="Override expected tasks arriving per round",
    )
    parser.add_argument("--channel", choices=("fading", "ideal"), default="fading", help="Wireless link model")
    parser.add_argument("--ack-delay", type=int, default=0, help="Asynchronous delayed-ACK rounds (>0 enables queue mode)")
    parser.add_argument(
        "--bg-reserve-slots",
        type=int,
        default=None,
        help="Protected background reserve horizon in slots (default: 16 for relay_hotspot, 0 otherwise; >0 enables background priority)",
    )
    parser.add_argument("--output", type=Path, default=None, help="New directory outside the package to write run.json")
    return parser.parse_args()


def _build_scenario(args: argparse.Namespace) -> NetworkScenario:
    ch = ChannelModel(mode=args.channel)
    async_mode = args.ack_delay > 0
    ack_delay = max(1, args.ack_delay) if async_mode else 1
    if args.scenario == "relay_hotspot":
        bg_slots = 16 if args.bg_reserve_slots is None else args.bg_reserve_slots
        return NetworkScenario(
            name=f"core_et_relay_hotspot_{args.channel}_{args.nodes}n_{args.rounds}r",
            num_nodes=args.nodes,
            field_size_m=100.0,
            bs_position=(50.0, 215.0),
            capacity_j=0.065,
            initial_j=0.024,
            total_rounds=args.rounds,
            arrival_rate=0.22 if args.arrival_rate is None else args.arrival_rate,
            base_energy_per_round=5e-5,
            harvest_scale_factor=1.7e-2,
            background_reserve_slots=bg_slots,
            background_priority=bg_slots > 0,
            target_completion=0.95,
            hotspot_fraction=0.15,
            hotspot_multiplier=11.0,
            hotspot_mode="relay_corridor",
            corridor_ch_harvest_boost=2.5,
            hotspot_harvest_boost=1.6,
            async_queue_mode=async_mode,
            async_ack_delay_rounds=ack_delay,
            channel=ch,
        )
    bg_slots = 0 if args.bg_reserve_slots is None else args.bg_reserve_slots
    if args.scenario == "mobile_sink":
        return NetworkScenario(
            name=f"core_et_mobile_sink_{args.channel}_{args.nodes}n_{args.rounds}r",
            num_nodes=args.nodes,
            field_size_m=150.0,
            bs_position=(75.0, 150.0),
            capacity_j=0.18,
            initial_j=0.06,
            total_rounds=args.rounds,
            arrival_rate=0.8 if args.arrival_rate is None else args.arrival_rate,
            background_reserve_slots=bg_slots,
            background_priority=bg_slots > 0,
            target_completion=0.92,
            mobile_sink_speed_m_per_round=3.0,
            location_beacon_period=10,
            async_queue_mode=async_mode,
            async_ack_delay_rounds=ack_delay,
            channel=ch,
        )
    return NetworkScenario(
        name=f"core_et_{args.channel}_{args.nodes}n_{args.rounds}r",
        num_nodes=args.nodes,
        field_size_m=100.0,
        bs_position=(50.0, 150.0),
        capacity_j=0.5,
        initial_j=0.10,
        total_rounds=args.rounds,
        arrival_rate=1.8 if args.arrival_rate is None else args.arrival_rate,
        base_energy_per_round=7e-5,
        background_reserve_slots=bg_slots,
        background_priority=bg_slots > 0,
        harvest_scale_factor=3.0e-8,
        target_completion=0.95,
        permanent_death=False,
        async_queue_mode=async_mode,
        async_ack_delay_rounds=ack_delay,
        channel=ch,
    )


def main() -> None:
    args = parse_args()
    scenario = _build_scenario(args)
    proto = core_et_default_config()
    traces = generate_exogenous_traces(scenario, seed=args.seed)
    t0 = time.perf_counter()
    metrics = run_protocol_episode(args.method, scenario, traces, proto, seed=args.seed)
    elapsed_s = time.perf_counter() - t0

    payload = {
        "implementation": "CoRe-ET",
        "config": {
            "method": args.method,
            "scenario": args.scenario,
            "nodes": args.nodes,
            "rounds": args.rounds,
            "seed": args.seed,
            "arrival_rate": scenario.arrival_rate,
            "channel": args.channel,
            "ack_delay": args.ack_delay,
            "bg_reserve_slots": scenario.background_reserve_slots,
            "protocol": asdict(proto),
        },
        "runtime_s": round(elapsed_s, 4),
        "metrics": metrics,
    }

    if args.output is not None:
        out_dir = args.output.resolve()
        if ROOT in out_dir.parents or out_dir == ROOT:
            raise SystemExit("Output directory must be outside the CoRe-ET package directory.")
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SystemExit(f"Output directory already exists and is non-empty: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "run.json"
        out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(out_file)
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
