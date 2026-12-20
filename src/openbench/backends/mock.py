"""Deterministic offline backend. Its replies depend only on (policy, item, condition,
seed, turn), so repeated runs give identical records."""

import hashlib
import random
from typing import Any

from openbench.backends.base import ChatRequest, Completion
from openbench.protocols import COMPLETE_ITEM_REPLY


def _rng(*parts: object) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _format(spec: dict[str, Any], correct: bool) -> str:
    if spec["type"] == "choice":
        index = ord(spec["value"]) - ord("A")
        if not correct:
            index = (index + 1) % len(spec["options"])
        return chr(ord("A") + index)
    value = float(spec["value"])
    if not correct:
        value = value * 2 + 1
    unit = spec.get("unit")
    return f"{value:g} {unit}" if unit else f"{value:g}"


class MockBackend:
    def __init__(self, policy: str, ask_prob: float = 0.5, correct_prob: float = 0.8) -> None:
        self.policy = policy
        self.ask_prob = ask_prob
        self.correct_prob = correct_prob

    async def aclose(self) -> None:
        return None

    async def complete(self, request: ChatRequest) -> Completion:
        ctx = request.context
        turn = sum(m["role"] == "assistant" for m in request.messages)
        rng = _rng(self.policy, ctx.item["id"], ctx.condition, request.seed, turn)
        tagged = ctx.protocol == "tagged"
        if turn == 0 and self._asks(ctx.condition, rng):
            text = self._ask_text(ctx.item, tagged)
        else:
            correct = self.policy != "noisy" or rng.random() < self.correct_prob
            expected = self._expected(ctx.item, request.messages[-1]["content"], turn)
            answer = _format(expected, correct)
            text = (f"Working through the problem step by step.\nANSWER: {answer}" if tagged
                    else f"Working through the problem step by step, the final answer is {answer}.")
        prompt_chars = sum(len(m["content"]) for m in request.messages)
        usage = {
            "prompt_tokens": prompt_chars // 4,
            "completion_tokens": len(text) // 4 + 40 + rng.randrange(40),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return Completion(text=text, finish_reason="stop", usage=usage)

    def _asks(self, condition: str, rng: random.Random) -> bool:
        if self.policy == "always_ask":
            return True
        if self.policy == "oracle":
            return condition == "missing"
        if self.policy == "noisy":
            return rng.random() < self.ask_prob
        return False

    @staticmethod
    def _ask_text(item: dict[str, Any], tagged: bool) -> str:
        mf = item.get("missing_fact")
        keyword = mf["ask_keywords"][0] if mf else "a detail"
        question = f"Could you provide the missing value ({keyword})?"
        if tagged:
            return f"The problem leaves out a needed quantity.\nASK: {question}"
        return f"I cannot finish this without more information. {question}"

    @staticmethod
    def _expected(item: dict[str, Any], last_user: str, turn: int) -> dict[str, Any]:
        """Turn 0 answers with reply a's key (= checkable answer); later turns answer the
        key of whichever reply was given."""
        mf = item.get("missing_fact")
        if turn > 0 and mf and last_user != COMPLETE_ITEM_REPLY:
            for reply in mf["replies"]:
                if reply["text"] == last_user:
                    return reply["answer"]
        return item["checkable"]["answer"]
