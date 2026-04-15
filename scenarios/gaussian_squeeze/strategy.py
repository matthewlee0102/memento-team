"""GSStrategy — the upper-level decompose call.

Given the orchestrator's log, it asks the LLM to estimate the hidden mu and
propose a per-agent allocation tau_vec. The LLM does inference; pure-numeric
bookkeeping (per-agent bias means) is computed by code and shown as features.
"""
import json
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Any

from memory.base import MemoryPort
from orchestrator.llm import LLM
from orchestrator.orchestrator import OrchContext, Subtask
from scenarios.gaussian_squeeze.game import GameParams


_RECORD_RE = re.compile(
    r"x=(?P<x>-?\d+(?:\.\d+)?)\s+"
    r"reward=(?P<reward>-?\d+(?:\.\d+)?)\s+"
    r"tau=(?P<tau>\[[^\]]*\])\s+"
    r"actions=(?P<actions>\[[^\]]*\])"
)


def _parse_int_list(s: str) -> list[int]:
    return [int(round(float(x.strip()))) for x in s.strip("[]").split(",") if x.strip()]


def _parse_float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in s.strip("[]").split(",") if x.strip()]


@dataclass
class History:
    records: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_log(cls, log_text: str, tail: int = 10) -> "History":
        records = []
        for m in _RECORD_RE.finditer(log_text):
            records.append({
                "x": int(round(float(m["x"]))),
                "reward": float(m["reward"]),
                "tau": _parse_float_list(m["tau"]),
                "actions": _parse_int_list(m["actions"]),
            })
        return cls(records=records[-tail:])

    def bias_per_agent(self, n: int) -> list[float]:
        if not self.records:
            return [0.0] * n
        sums = [0.0] * n
        counts = [0] * n
        for rec in self.records:
            tau = rec["tau"]
            actions = rec["actions"]
            for i in range(min(n, len(tau), len(actions))):
                sums[i] += actions[i] - tau[i]
                counts[i] += 1
        return [(sums[i] / counts[i]) if counts[i] else 0.0 for i in range(n)]


_DECOMPOSE_PROMPT = """\
You are the strategic planner of a Gaussian Squeeze coordination game.

Game rules:
- N = {n} agents, each picks integer action a_i in [0, 9].
- Joint sum x = sum of a_i. Hidden target mu unknown to you.
- Shared reward G(x) = x * exp(-(x - mu)^2 / sigma^2), peaks at x ≈ mu.
- Goal: keep x close to mu.

Recent history (most recent last; empty if first timestep):
{history_block}

Per-agent bias (mean of a_i - tau_i over history; 0 if no history):
{bias_block}

Your job: estimate mu, then propose a per-agent allocation tau (list of {n} reals,
each in [0, 9]) such that sum(tau) ≈ your estimate of mu, AND each tau_i is offset
by the negative of that agent's historical bias (so a_i = tau_i + bias_i ≈ desired).

Output ONLY one JSON object:
{{"mu_hat": <float>, "tau": [<float>, ...], "reasoning": "<one short sentence>"}}
"""


def _format_history(h: History) -> str:
    if not h.records:
        return "(no prior timesteps)"
    return "\n".join(
        f"  t-{len(h.records)-i}: x={r['x']} reward={r['reward']:.3f} tau={r['tau']} actions={r['actions']}"
        for i, r in enumerate(h.records)
    )


def _format_bias(biases: list[float]) -> str:
    return ", ".join(f"agent_{i}={b:+.2f}" for i, b in enumerate(biases))


def _extract_json_object(text: str) -> dict:
    """Extract first balanced {...} from `text`, respecting string literals."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                return json.loads(s[start:i + 1])
    raise ValueError(f"no JSON object in: {text[:200]}")


def _safe_float(v: object, fallback: float) -> float:
    """Coerce to finite float; on NaN, Infinity, or coerce failure, return `fallback`."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(f):
        return fallback
    return f


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class GSStrategy:
    """Implements DecomposeStrategy.decompose for Gaussian Squeeze."""

    def __init__(
        self, llm: LLM, params: GameParams, log_memory: MemoryPort, last_k: int = 10
    ):
        self.llm = llm
        self.params = params
        self.log = log_memory
        self.last_k = last_k
        self.last_tau: list[float] = []  # exposed for driver to log

    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]:
        history = History.from_log(self.log.read(), tail=self.last_k)
        raw_biases = history.bias_per_agent(self.params.n_agents)
        # Shrinkage: don't fully trust the bias until we have ≥3 samples.
        # Prevents over-correction in the first few timesteps (single-sample "bias" is mostly noise).
        n_samples = len(history.records)
        shrinkage = min(1.0, n_samples / 3.0)
        biases = [b * shrinkage for b in raw_biases]
        prompt = _DECOMPOSE_PROMPT.format(
            n=self.params.n_agents,
            history_block=_format_history(history),
            bias_block=_format_bias(biases),
        )
        try:
            resp = self.llm.complete([{"role": "user", "content": prompt}])
            parsed = _extract_json_object(resp.content)
        except Exception as e:  # noqa: BLE001 — strategy must not crash a timestep on a single bad LLM reply
            print(f"warning: GSStrategy LLM/parse failed ({type(e).__name__}: {e}); using fallback", file=sys.stderr)
            parsed = {}

        mu_hat = _safe_float(parsed.get("mu_hat"), self.params.mu)
        tau_raw = parsed.get("tau") or []
        if len(tau_raw) != self.params.n_agents:
            target = mu_hat
            tau_raw = [target / self.params.n_agents] * self.params.n_agents
        tau = [
            _clamp(_safe_float(v, mu_hat / self.params.n_agents), self.params.action_min, self.params.action_max)
            for v in tau_raw
        ]
        self.last_tau = list(tau)
        reasoning = str(parsed.get("reasoning", ""))

        subs: list[Subtask] = []
        for i in range(self.params.n_agents):
            description = (
                f"You are agent {i} of {self.params.n_agents} in the Gaussian Squeeze game.\n"
                f"Orchestrator's estimate of hidden mu: mu_hat = {mu_hat:.2f}\n"
                f"Your allocation this timestep: τ_{i} = {tau[i]:.2f}\n"
                f"Your historical bias mean(a_i - τ_i) = {biases[i]:+.2f}"
                f"  (informational only — the orchestrator has already compensated for it)\n"
                f"Strategist note: {reasoning}\n\n"
                f"Default action: commit_action(action=round(τ_{i})). Only deviate with a concrete reason.\n"
                f"After commit, respond with that integer as your final answer."
            )
            subs.append(Subtask(index=i, description=description, role_name="gs_player"))
        return subs
