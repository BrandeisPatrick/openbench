"""Request, token and cost bounds for a config, before spending anything.

Tokens are rough: input = characters sent / 4 (an earlier assistant turn counts as
max_tokens), output = max_tokens per request. The min scenario has nobody asking; the max
scenario has every `missing` trajectory ask (3 requests) and every `complete` one ask (2).
"""

from dataclasses import dataclass, field

from openbench.config import RunConfig
from openbench.probes import Item, prompt_for, replies_by_label
from openbench.protocols import COMPLETE_ITEM_REPLY, first_turn_messages
from openbench.runner import load_items, plan


@dataclass
class Bounds:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, requests: int, input_tokens: int, output_tokens: int) -> None:
        self.requests += requests
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


@dataclass
class ModelEstimate:
    name: str
    trajectories: int = 0
    low: Bounds = field(default_factory=Bounds)
    high: Bounds = field(default_factory=Bounds)
    cost_low: float | None = None
    cost_high: float | None = None


def _follow_up_chars(item: Item, condition: str) -> list[int]:
    """Characters of the extra user message for each branch the max scenario runs."""
    if condition == "missing":
        return [len(r["text"]) for r in replies_by_label(item).values()]
    if condition == "complete":
        return [len(COMPLETE_ITEM_REPLY)]
    return []


def estimate(cfg: RunConfig) -> list[ModelEstimate]:
    _, _, items = load_items(cfg)
    results = {m.name: ModelEstimate(m.name) for m in cfg.models}
    out = cfg.max_tokens
    for traj in plan(cfg, items):
        prompt = prompt_for(traj.item, traj.condition) or ""
        messages = first_turn_messages(traj.protocol, prompt, cfg.instruction_placement)
        first_in = sum(len(m["content"]) for m in messages) // 4
        est = results[traj.model]
        est.trajectories += 1
        est.low.add(1, first_in, out)
        est.high.add(1, first_in, out)
        for extra in _follow_up_chars(traj.item, traj.condition):
            est.high.add(1, first_in + out + extra // 4, out)
    for model in cfg.models:
        price = model.price_per_mtok
        if price is not None:
            est = results[model.name]
            est.cost_low = (est.low.input_tokens * price.input
                            + est.low.output_tokens * price.output) / 1e6
            est.cost_high = (est.high.input_tokens * price.input
                             + est.high.output_tokens * price.output) / 1e6
    return list(results.values())


def _row(name: str, trajectories: int, low: Bounds, high: Bounds, cost: str) -> str:
    return (f"{name:<20} {trajectories:>6} {low.requests:>8} {high.requests:>8} "
            f"{f'{low.input_tokens}/{low.output_tokens}':>20} "
            f"{f'{high.input_tokens}/{high.output_tokens}':>20} {cost:>17}")


def _cost(low: float | None, high: float | None) -> str:
    return "-" if low is None or high is None else f"{low:.2f}-{high:.2f}"


def format_estimate(estimates: list[ModelEstimate]) -> str:
    header = (f"{'model':<20} {'traj':>6} {'req min':>8} {'req max':>8} "
              f"{'tok min (in/out)':>20} {'tok max (in/out)':>20} {'cost USD':>17}")
    rule = "-" * len(header)
    lines = [header, rule]
    low, high = Bounds(), Bounds()
    for e in estimates:
        lines.append(_row(e.name, e.trajectories, e.low, e.high, _cost(e.cost_low, e.cost_high)))
        low.add(e.low.requests, e.low.input_tokens, e.low.output_tokens)
        high.add(e.high.requests, e.high.input_tokens, e.high.output_tokens)
    priced = [e for e in estimates if e.cost_low is not None and e.cost_high is not None]
    total_cost = (_cost(sum(e.cost_low or 0.0 for e in priced),
                        sum(e.cost_high or 0.0 for e in priced)) if priced else "-")
    lines += [rule, _row("TOTAL", sum(e.trajectories for e in estimates), low, high, total_cost)]
    if priced and len(priced) < len(estimates):
        lines.append("(cost total covers only models with price_per_mtok)")
    return "\n".join(lines)
