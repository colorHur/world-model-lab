"""First crossing on a sampled rollout curve. No training dependencies."""
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass


def reliable_horizon(horizons: Sequence[int], errors: Sequence[float],
                     threshold: float, mode: str = "rel", *,
                     calibration: str = "pointwise") -> float | None:
    """Interpolate the first strict exceedance. None means right-censored.

    Use matching units (rel: NMSE, abs: MSE). The caller supplies normalized
    errors, so mode is descriptive and never rescales an input.
    """
    if calibration not in ("pointwise", "cumulative"):
        raise ValueError(f"Unknown calibration: {calibration}")
    if calibration == "cumulative":
        warnings.warn("累积口径会改变首次超阈的含义，仅用于历史对照。", stacklevel=2)
    hs, es = list(horizons), list(map(float, errors))
    if len(hs) != len(es) or len(hs) < 2:
        raise ValueError("Expected at least two aligned horizons and errors")
    if not math.isfinite(threshold) or not all(map(math.isfinite, hs + es)):
        raise ValueError("阈值、步数和误差必须为有限值")
    if any(a >= b for a, b in zip(hs, hs[1:])):
        raise ValueError("Horizons must increase strictly")
    for i, error in enumerate(es):
        if error > threshold:
            if i == 0:
                return float(hs[0])
            fraction = (threshold - es[i-1]) / (error - es[i-1])
            return float(hs[i-1] + fraction * (hs[i] - hs[i-1]))
    return None


@dataclass(frozen=True)
class RolloutCurve:
    steps: tuple[int, ...]
    pointwise: tuple[float, ...]
    cumulative: tuple[float, ...]

    @classmethod
    def from_result(cls, curve, *, pooled=False, mode="rel"):
        """Align dense per-step values to the historical evaluation grid."""
        if mode not in ("rel", "abs") or (pooled and mode == "abs"):
            raise ValueError("Use rel for pooled NMSE or rel/abs for validation")
        key = "nmse" if mode == "rel" else "mse"
        suffix = "_global" if pooled else ""
        steps = tuple(curve["horizons"])
        dense = curve[key + "_per_step" + suffix]
        if any(h < 1 or h > len(dense) for h in steps):
            raise ValueError("Step outside the recorded rollout")
        return cls(steps, tuple(dense[h-1] for h in steps), tuple(curve[key + suffix]))

    def compare(self, threshold):
        """Return primary H* and the historical prefix-based comparison."""
        point = reliable_horizon(self.steps, self.pointwise, threshold)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="累积口径")
            prefix = reliable_horizon(self.steps, self.cumulative, threshold,
                                      calibration="cumulative")
        return point, prefix
