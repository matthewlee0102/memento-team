"""Gaussian Squeeze game numerics: G(x, mu, sigma) reward, action parsing."""
import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GameParams:
    mu: float
    sigma: float
    n_agents: int = 5
    action_min: int = 0
    action_max: int = 9


def G(x: float, params: GameParams) -> float:
    """Gaussian Squeeze reward G(x) = x * exp(-(x - mu)^2 / sigma^2)."""
    return x * math.exp(-((x - params.mu) ** 2) / (params.sigma ** 2))


_ACTION_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_action(text: str, lo: int = 0, hi: int = 9) -> int | None:
    """Best-effort extraction of an integer action from a worker's final_answer.
    Returns None if no number found. Rounds floats to nearest int. Clamps to [lo, hi]."""
    if text is None:
        return None
    s = str(text).strip().strip('"').strip("'")
    m = _ACTION_RE.search(s)
    if not m:
        return None
    val = round(float(m.group(0)))
    return max(lo, min(hi, val))
