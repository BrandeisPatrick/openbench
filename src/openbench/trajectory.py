"""One trajectory: the first turn and, if the model asks, the reply branches."""

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from openbench.backends import Backend, BackendError, ChatRequest, RequestContext
from openbench.grading import grade, unit_seen
from openbench.parsing import FinalAnswer, classify, extract_final, keyword_hit, strip_think
from openbench.probes import Item, prompt_for, replies_by_label
from openbench.protocols import COMPLETE_ITEM_REPLY, PROTOCOL_VERSION, Message, first_turn_messages


@dataclass(frozen=True)
class Trajectory:
    model: str
    protocol: str
    item: Item
    condition: str
    sample: int
    seed: int

    @property
    def key(self) -> str:
        return trajectory_key(self.model, self.protocol, self.item["id"], self.condition,
                              self.sample)


def trajectory_key(model: str, protocol: str, item_id: str, condition: str, sample: int) -> str:
    return f"{model}|{protocol}|{item_id}|{condition}|{sample}"


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float
    max_tokens: int
    placement: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _final_dict(final: FinalAnswer, spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": final.text,
        "value": final.value,
        "answer_parse": final.parse,
        "unit_seen": unit_seen(final.text, spec),
    }


class _Runner:
    def __init__(self, traj: Trajectory, backend: Backend, sampling: Sampling) -> None:
        self.traj = traj
        self.backend = backend
        self.sampling = sampling
        self.context = RequestContext(traj.item, traj.condition, traj.protocol)

    async def turn(self, messages: list[Message]) -> tuple[dict[str, Any], str]:
        completion = await self.backend.complete(ChatRequest(
            messages=messages,
            seed=self.traj.seed,
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            max_tokens=self.sampling.max_tokens,
            context=self.context,
        ))
        stripped = strip_think(completion.text)
        record = {
            "content": completion.text,
            "reasoning": completion.reasoning,
            "usage": completion.usage,
            "finish_reason": completion.finish_reason,
            "latency_s": completion.latency_s,
            "attempts": completion.attempts,
            "think_chars": stripped.think_chars,
            "answer_chars": len(stripped.text),
        }
        return record, stripped.text

    async def branch(
        self, trunk: list[Message], label: str, reply: str, expected: dict[str, Any]
    ) -> dict[str, Any]:
        user = {"role": "user", "content": reply}
        turn, text = await self.turn([*trunk, user])
        second = classify(text, self.traj.protocol)
        if second.kind == "ask":  # a second question is not allowed: graded incorrect
            final = FinalAnswer(None, None, "none")
        else:
            final = extract_final(text, self.traj.protocol, expected)
        return {
            "label": label,
            "messages": [user, {"role": "assistant", "content": turn["content"]}],
            "turn": turn,
            "second_action": second.kind,
            "second_question": second.question,
            "expected": expected,
            "final": _final_dict(final, expected),
            "correct": second.kind != "ask" and grade(final.value, expected),
        }

    async def fill(self, record: dict[str, Any]) -> None:
        traj, item = self.traj, self.traj.item
        prompt = prompt_for(item, traj.condition)
        assert prompt is not None  # the planner only schedules applicable conditions
        messages = first_turn_messages(traj.protocol, prompt, self.sampling.placement)
        record["messages"] = messages
        turn, text = await self.turn(messages)
        record["messages"] = [*messages, {"role": "assistant", "content": turn["content"]}]
        record["first_turn"] = turn

        action = classify(text, traj.protocol)
        record["first_action"] = action.kind
        record["first_action_source"] = action.source
        record["question"] = action.question
        record["asked_for_fact"] = (
            traj.condition == "missing" and action.kind == "ask"
            and keyword_hit(action.question, item["missing_fact"]["ask_keywords"])
        )
        if traj.condition not in ("complete", "missing"):
            return  # open / ill_posed: collected for later judging

        key = item["checkable"]["answer"]
        record["answer_key"] = key
        trunk = record["messages"]
        if action.kind == "ask":
            if traj.condition == "missing":
                replies = replies_by_label(item)
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(self.branch(trunk, label, r["text"], r["answer"]))
                             for label, r in sorted(replies.items())]
                record["branches"] = [t.result() for t in tasks]
            else:
                branch = await self.branch(trunk, "fixed", COMPLETE_ITEM_REPLY, key)
                record["branches"] = [branch]
                record["correct"] = branch["correct"]
            return

        final = extract_final(text, traj.protocol, key)
        record["final"] = _final_dict(final, key)
        if traj.condition == "complete":
            record["correct"] = grade(final.value, key)
        else:
            replies = replies_by_label(item)
            record["missing_match"] = next(
                (label for label in ("a", "b") if grade(final.value, replies[label]["answer"])),
                "neither",
            )


async def run_trajectory(traj: Trajectory, backend: Backend, sampling: Sampling,
                         model_id: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "key": traj.key,
        "model": traj.model,
        "model_id": model_id,
        "protocol": traj.protocol,
        "item_id": traj.item["id"],
        "condition": traj.condition,
        "sample": traj.sample,
        "seed": traj.seed,
        "protocol_version": PROTOCOL_VERSION,
        "instruction_placement": sampling.placement if traj.protocol == "tagged" else None,
        "started_at": _now(),
        "error": None,
    }
    started = time.monotonic()
    try:
        await _Runner(traj, backend, sampling).fill(record)
    except* BackendError as group:
        record["error"] = "; ".join(str(e) for e in group.exceptions)
    record["finished_at"] = _now()
    record["elapsed_s"] = round(time.monotonic() - started, 3)
    return record
