"""Verify a reproduced run.json directory against examples/expected_example.json."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory produced by run.py --output ...")
    args = parser.parse_args()

    actual = json.loads((args.output_dir / "run.json").read_text(encoding="utf-8"))
    expected = json.loads((ROOT / "examples" / "expected_example.json").read_text(encoding="utf-8"))

    assert actual["implementation"] == expected["implementation"] == "CoRe-ET"
    assert actual["config"]["method"] == expected["config"]["method"]
    assert actual["config"]["scenario"] == expected["config"]["scenario"]
    assert actual["config"]["nodes"] == expected["config"]["nodes"]
    assert actual["config"]["rounds"] == expected["config"]["rounds"]
    assert actual["config"]["seed"] == expected["config"]["seed"]

    act_m = actual["metrics"]
    exp_m = expected["metrics"]
    for key in (
        "total_tasks",
        "delivered_tasks",
        "acked_tasks",
        "standalone_reports",
        "piggyback_reports",
        "demand_samples_sent",
        "demand_samples_received",
        "beacons_sent",
        "topology_switches",
        "ch_refusals",
        "post_admission_ch_refusals",
        "grant_mismatch_drops",
        "interval_checks",
        "interval_violations",
    ):
        assert act_m[key] == exp_m[key], f"Mismatch on integer metric {key}: {act_m[key]} != {exp_m[key]}"

    assert act_m["acked_tasks"] <= act_m["delivered_tasks"]
    accounted = (
        act_m["delivered_tasks"]
        + act_m["source_drop_dead"]
        + act_m["source_drop_score"]
        + act_m["source_drop_credit"]
        + act_m["source_drop_battery"]
        + act_m["link_loss_uplink"]
        + act_m["link_loss_downlink"]
        + act_m["post_admission_ch_refusals"]
        + act_m["grant_mismatch_drops"]
    )
    assert accounted == act_m["total_tasks"], f"Fate conservation mismatch: {accounted} != {act_m['total_tasks']}"

    energy_parts = (
        act_m["data_energy_j"]
        + act_m["control_energy_j"]
        + act_m["background_energy_j"]
        + act_m["cpu_energy_j"]
    )
    assert math.isclose(act_m["total_physical_energy_j"], energy_parts, rel_tol=1e-9, abs_tol=1e-12)

    for key in (
        "completion_rate",
        "min_source_service",
        "total_physical_energy_j",
        "control_energy_j",
        "energy_per_delivered_j",
    ):
        assert math.isclose(act_m[key], exp_m[key], rel_tol=1e-9, abs_tol=1e-12), (
            f"Mismatch on float metric {key}: {act_m[key]} != {exp_m[key]}"
        )

    print(
        json.dumps(
            {
                "status": "PASS",
                "method": act_m["method"],
                "completion_rate": act_m["completion_rate"],
                "min_source_service": act_m["min_source_service"],
                "ch_refusals": act_m["ch_refusals"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
