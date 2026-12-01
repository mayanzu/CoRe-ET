# CoRe-ET Minimal Reproduction Package

**Package version:** `CoRe-ET-MINIMAL-20261201-V1` (updated 2026-12-01).

**CoRe-ET** (*Causal Collateralized Event-Triggered Control and Routing*) for energy-harvesting wireless sensor networks under strict three-domain causal state isolation ($\mathcal{I}^{\text{loc}}_i$, $\mathcal{I}^{\text{rel}}_h$, $\mathcal{I}^{\text{BS}}$).

Under the **minimal-closure principle**, this package contains **only** the pure Python 3.12+ standard-library core protocol, its deterministic verification suite, and two minimal same-stack grant-allocation controls (`CoRe-ET-Uniform` and `CoRe-ET-SharedPool`). Zero external third-party packages are required. (Full multi-baseline comparisons, external NSRDB trace ingestion, and NS-3 3.41 IEEE 802.15.4 packet-level validation remain in the full paper repository.)

## Core Mechanisms Implemented

- **Causal scarcity routing (`LocalRouter`)**: $O(1)$ per-packet scoring combining Lyapunov battery pricing, leaky bounded virtual debt (`ServiceDebt`), two-hop link reliability, bounded-transit TTL margin, and mobile-sink distance envelopes (`bs_position_at` / `_perturbed_sink_path`).
- **Backoff-governed event trigger (`EventTrigger`)**: Score-error proxy triggering `48`-bit piggybacks or standalone probes with drop-hop-invariant ACK-timeout escalation, segmented exponential backoff, survival gating (`0.15`), and two-tier `<18% / <12%` CH failover alerts.
- **Non-revoking CH collateral & demand feedback (`RelayCreditLedger`)**: Partitioned `avail` vs. `hold` grant locks with 16-bit charged live demand piggybacking (`demand_live_piggyback`), rate-limited overflow hints (`demand_overflow_hint`), idempotent duplicate suppression, and subadditive batch surplus release.
- **Cache-only BS clustering (`SlowCoordinator`)**: Fragmented MTU-bounded epoch updates and hysteresis-gated $k$-medoid switches over worst-case ACK-derived battery intervals.

## Requirements & Quick Verification

- Python >= 3.12 (standard library only)

Verify SHA-256 manifest integrity, AST runtime closure, synthetic single-packet walkthrough, and multi-node CoRe-ET + Relay Hotspot smoke checks:

```shell
python3 -B verify.py --smoke
```

Run the standalone unit, protocol-invariant, causal-isolation, and CoRe-ET mechanism test suite:

```shell
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

## Run & Reproduce Examples

Reproduce the reference 40-node Scarcity Fading episode and verify exact determinism against `examples/expected_example.json`:

```shell
python3 -B run.py --seed 1 --nodes 40 --rounds 120 --channel fading --output ../core-et-example
python3 -B tests/check_example.py ../core-et-example
```

Supported CLI options via `run.py` / `experiments/run.py`:
- `--method`: `CoRe-ET` (default), `CoRe-ET-Uniform`, `CoRe-ET-SharedPool`
- `--scenario`: `scarcity` (default), `relay_hotspot`, `mobile_sink`
- `--channel`: `fading` (default), `ideal`
- `--ack-delay`: integer rounds $>0$ to enable FIFO queued delayed-ACK mode (default `0`)
- `--bg-reserve-slots`: protected background reserve horizon in slots (default `16` for `relay_hotspot`, `0` otherwise; $>0$ enables background priority)

Run a Relay Hotspot comparison between demand-aware `CoRe-ET` and equal-share `CoRe-ET-Uniform`:

```shell
python3 -B run.py --scenario relay_hotspot --method CoRe-ET --nodes 40 --rounds 160 --seed 1
python3 -B run.py --scenario relay_hotspot --method CoRe-ET-Uniform --nodes 40 --rounds 160 --seed 1
```

Run the single-packet synthetic mechanism walkthrough directly:

```shell
python3 -B -m etecb.demo
```

## Package Layout

| Path | Purpose |
|---|---|
| `etecb/` | Pure stdlib CoRe-ET implementation (`runner.py`, `controller.py`, `relay.py`, `trigger.py`, `credit.py`, `energy.py`, `messaging.py`, `channel.py`, `demo.py`, `_validation.py`) |
| `configs/demo.toml` | Parameters for the single-packet mechanism demo |
| `experiments/run.py` | Standalone CoRe-ET episode runner (`--method`, `--scenario`, `--nodes`, `--rounds`, `--seed`, `--channel`, `--ack-delay`, `--output`) |
| `run.py` | Top-level entry point delegating to `experiments/run.py` |
| `verify.py` | SHA-256 manifest, AST runtime closure, and multi-node smoke verification |
| `tests/` & `examples/` | Unit/invariant/isolation suite and deterministic reference output check |
| `source_manifest.json` | Cryptographic inventory of every package file |

## License

MIT. See [LICENSE](LICENSE).
