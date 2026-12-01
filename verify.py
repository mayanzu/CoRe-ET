"""Verify package file manifest and AST closure; optionally run CoRe-ET smoke checks."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tomllib

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[0]


def _collect_runtime_closure(pkg_dir: Path, entry_modules: list[str]) -> set[str]:
    modules = {p.stem for p in pkg_dir.glob("*.py")}
    pending = list(entry_modules)
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in modules:
            continue
        seen.add(name)
        tree = ast.parse((pkg_dir / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                if node.module:
                    pending.append(node.module.split(".")[0])
                else:
                    for alias in node.names:
                        pending.append(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("etecb."):
                pending.append(node.module.split(".")[1])
    seen.add("__init__")
    return seen


def verify_files() -> dict:
    if not __debug__:
        raise RuntimeError("Python optimization disables integrity assertions; omit -O and PYTHONOPTIMIZE.")
    manifest = json.loads((ROOT / "source_manifest.json").read_text(encoding="utf-8"))

    actual_files: set[str] = set()
    for directory, subdirs, names in os.walk(ROOT):
        subdirs[:] = [d for d in subdirs if d not in {".git", "__pycache__"}]
        for name in names:
            if name == ".git" or name.endswith((".pyc", ".pyo")):
                continue
            actual_files.add((Path(directory) / name).relative_to(ROOT).as_posix())

    expected_files = set(manifest["files_sha256"]) | {"source_manifest.json"}
    assert actual_files == expected_files, (
        f"Unexpected or missing package files: extra={sorted(actual_files - expected_files)}, "
        f"missing={sorted(expected_files - actual_files)}"
    )

    for rel_path, expected_digest in manifest["files_sha256"].items():
        actual_digest = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
        assert actual_digest == expected_digest, f"SHA-256 mismatch for {rel_path}"

    pkg_dir = ROOT / "etecb"
    disk_modules = {p.stem for p in pkg_dir.glob("*.py")}
    closure = _collect_runtime_closure(pkg_dir, ["runner", "demo"])
    assert closure == disk_modules == set(manifest["runtime_modules"]), (
        f"Runtime module closure mismatch: closure={sorted(closure)}, disk={sorted(disk_modules)}"
    )
    return manifest


def run_smoke() -> dict:
    sys.path.insert(0, str(ROOT))
    from etecb.channel import ChannelModel
    from etecb.demo import run_demo
    from etecb.runner import (
        NetworkScenario,
        core_et_default_config,
        generate_exogenous_traces,
        run_protocol_episode,
    )

    with (ROOT / "configs" / "demo.toml").open("rb") as fh:
        demo_cfg = tomllib.load(fh)
    demo_out = run_demo(demo_cfg)
    assert demo_out["remote_report_sequence_still"] == 0

    proto = core_et_default_config()
    scenario = NetworkScenario(
        name="smoke_fading_24n_20r",
        num_nodes=24,
        field_size_m=100.0,
        bs_position=(50.0, 150.0),
        capacity_j=0.5,
        initial_j=0.10,
        total_rounds=20,
        arrival_rate=1.2,
        base_energy_per_round=7e-5,
        harvest_scale_factor=3.0e-8,
        target_completion=0.95,
        permanent_death=False,
        channel=ChannelModel(mode="fading"),
    )
    traces = generate_exogenous_traces(scenario, seed=1)
    res = run_protocol_episode("CoRe-ET", scenario, traces, proto, seed=1)
    assert res["post_admission_ch_refusals"] == 0
    assert res["grant_mismatch_drops"] == 0
    assert res["ch_refusals"] == 0
    assert res["delivered_tasks"] > 0
    assert 0.0 < res["completion_rate"] <= 1.0
    assert res["total_physical_energy_j"] > 0.0
    parts = (
        res["data_energy_j"]
        + res["control_energy_j"]
        + res["background_energy_j"]
        + res["cpu_energy_j"]
    )
    assert math.isclose(res["total_physical_energy_j"], parts, rel_tol=1e-9, abs_tol=1e-9)

    hs_scen = NetworkScenario(
        name="smoke_relay_hotspot_30n_40r",
        num_nodes=30,
        field_size_m=100.0,
        bs_position=(50.0, 200.0),
        capacity_j=0.08,
        initial_j=0.03,
        total_rounds=40,
        arrival_rate=0.25,
        hotspot_fraction=0.20,
        hotspot_multiplier=8.0,
        hotspot_mode="relay_corridor",
        corridor_ch_harvest_boost=2.2,
        hotspot_harvest_boost=1.5,
        channel=ChannelModel(mode="fading"),
    )
    hs_traces = generate_exogenous_traces(hs_scen, seed=7)
    hs_core = run_protocol_episode("CoRe-ET", hs_scen, hs_traces, proto, seed=7)
    hs_unif = run_protocol_episode("CoRe-ET-Uniform", hs_scen, hs_traces, proto, seed=7)
    assert hs_core["ch_refusals"] == 0
    assert hs_core["demand_samples_received"] > 0
    assert hs_unif["demand_samples_sent"] == 0

    return {
        "demo_remote_seq": demo_out["remote_report_sequence_still"],
        "smoke_rounds": 20,
        "smoke_nodes": 24,
        "completion_rate": round(res["completion_rate"], 6),
        "ch_refusals": res["ch_refusals"],
        "total_physical_energy_j": round(res["total_physical_energy_j"], 6),
        "hotspot_demand_samples_received": hs_core["demand_samples_received"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run synthetic demo + CoRe-ET multi-node smoke checks")
    args = parser.parse_args()

    manifest = verify_files()
    report: dict = {
        "status": "PASS",
        "implementation": manifest["implementation_id"],
        "runtime_modules": len(manifest["runtime_modules"]),
        "verified_files": len(manifest["files_sha256"]),
        "smoke_executed": False,
    }
    if args.smoke:
        report["smoke_executed"] = True
        report["smoke"] = run_smoke()

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
