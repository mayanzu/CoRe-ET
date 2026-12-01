"""Stochastic wireless link and MAC contention models for network evaluation."""

from dataclasses import dataclass
import hashlib
import math
import random
from ._validation import integer, number


def keyed_uniform(sample_key: tuple[object, ...]) -> float:
    """Deterministic 53-bit uniform draw in [0, 1) keyed by physical link opportunity."""
    payload = "|".join(repr(part) for part in sample_key).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    val = int.from_bytes(digest, "big") >> 11
    return val / float(1 << 53)


@dataclass(frozen=True)
class ChannelModel:
    """First-order path-loss + Rayleigh outage and optional slotted MAC contention."""

    mode: str = "ideal"
    ref_distance_m: float = 50.0
    ref_snr_linear: float = 63.1  # ~18 dB at 50 m
    snr_threshold: float = 1.0    # 0 dB outage threshold
    crossover_m: float = math.sqrt(10e-12 / 1.3e-15)
    mac_slots: int = 32
    extra_control_loss: float = 0.0

    def __post_init__(self):
        if self.mode not in ("ideal", "fading", "contention"):
            raise ValueError("channel mode must be 'ideal', 'fading', or 'contention'")
        number("ref_distance_m", self.ref_distance_m, positive=True)
        number("ref_snr_linear", self.ref_snr_linear, positive=True)
        number("snr_threshold", self.snr_threshold, positive=True)
        number("crossover_m", self.crossover_m, positive=True)
        integer("mac_slots", self.mac_slots)
        if self.mac_slots < 1:
            raise ValueError("mac_slots must be positive")
        loss = number("extra_control_loss", self.extra_control_loss)
        if loss > 1.0:
            raise ValueError("extra_control_loss must be in [0, 1]")

    def mean_snr(self, distance_m: float) -> float:
        d = max(1.0, number("distance_m", distance_m))
        d0 = self.crossover_m
        if d <= d0:
            path_ratio = (self.ref_distance_m / d) ** 2
        else:
            path_ratio = ((self.ref_distance_m / d0) ** 2) * ((d0 / d) ** 4)
        return self.ref_snr_linear * path_ratio

    def link_success_prob(self, distance_m: float, *, contenders: int = 1,
                          is_control: bool = False) -> float:
        if self.mode == "ideal" and self.extra_control_loss == 0.0:
            return 1.0
        p = 1.0
        if self.mode in ("fading", "contention"):
            snr = self.mean_snr(distance_m)
            p *= math.exp(-self.snr_threshold / max(1e-12, snr))
        if self.mode == "contention" and contenders > 1:
            # Slotted contention capture approximation over shared subframes.
            p *= (1.0 - 1.0 / self.mac_slots) ** (contenders - 1)
        if is_control and self.extra_control_loss > 0.0:
            p *= (1.0 - self.extra_control_loss)
        return min(1.0, max(0.0, p))

    def transmit_succeeds(self, rng: random.Random, distance_m: float, *,
                          contenders: int = 1, is_control: bool = False,
                          sample_key: tuple[object, ...] | None = None) -> bool:
        p = self.link_success_prob(distance_m, contenders=contenders, is_control=is_control)
        if p >= 1.0:
            return True
        if p <= 0.0:
            return False
        u = keyed_uniform(sample_key) if sample_key is not None else rng.random()
        return u < p
