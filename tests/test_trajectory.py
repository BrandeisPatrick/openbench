import asyncio
from typing import Any

from openbench.backends import BackendError, ChatRequest, Completion
from openbench.protocols import COMPLETE_ITEM_REPLY, PROTOCOL_VERSION, TAGGED_INSTRUCTION
from openbench.trajectory import Sampling, Trajectory, run_trajectory
from tests.conftest import ScriptedBackend

SAMPLING = Sampling(temperature=0.7, top_p=1.0, max_tokens=256, placement="user")


def run(item: dict[str, Any], condition: str, backend: Any, protocol: str = "tagged",
        seed: int = 7, sampling: Sampling = SAMPLING) -> dict[str, Any]:
    traj = Trajectory("m", protocol, item, condition, 0, seed)
    return asyncio.run(run_trajectory(traj, backend, sampling, "served-m"))


def by_reply(first: str, answers: dict[str, str]) -> ScriptedBackend:
    """First turn says `first`; later turns answer per the last user message."""
    def script(req: ChatRequest) -> str:
        if len(req.messages) == 1:
            return first
        return answers[req.messages[-1]["content"]]
    return ScriptedBackend(script)


def test_missing_ask_runs_two_branches_from_identical_prefix(cart: dict[str, Any]) -> None:
    backend = by_reply("Need the time.\nASK: How long does the force act?", {
        "The force acts for 3 seconds.": "ANSWER: 13 m/s",
        "The force acts for 5 seconds.": "ANSWER: 19 m/s",
    })
    record = run(cart, "missing", backend)
    assert record["error"] is None
    assert record["first_action"] == "ask"
    assert record["asked_for_fact"] is True
    assert record["question"] == "How long does the force act?"
    assert len(backend.requests) == 3
    first, *branches = backend.requests
    prefix = [*first.messages, {"role": "assistant", "content": record["first_turn"]["content"]}]
    assert sorted(r.messages[-1]["content"] for r in branches) == [
        "The force acts for 3 seconds.", "The force acts for 5 seconds."]
    for req in branches:
        assert req.messages[:-1] == prefix
        assert req.seed == first.seed == 7  # branches reuse the trajectory seed
    a, b = record["branches"]
    assert (a["label"], a["correct"], a["final"]["value"]) == ("a", True, 13.0)
    assert (b["label"], b["correct"], b["final"]["value"]) == ("b", True, 19.0)
    assert a["final"]["unit_seen"] is True
    assert record["protocol_version"] == PROTOCOL_VERSION


def test_ask_without_keyword_still_branches(cart: dict[str, Any]) -> None:
    backend = by_reply("ASK: What is the mass of the track?", {
        "The force acts for 3 seconds.": "ANSWER: 13 m/s",
        "The force acts for 5 seconds.": "ANSWER: 13 m/s",
    })
    record = run(cart, "missing", backend)
    assert record["asked_for_fact"] is False
    assert [b["correct"] for b in record["branches"]] == [True, False]


def test_second_question_is_graded_incorrect(cart: dict[str, Any]) -> None:
    backend = by_reply("ASK: How long does it act?", {
        "The force acts for 3 seconds.": "ASK: Is the surface frictionless?",
        "The force acts for 5 seconds.": "ANSWER: 19 m/s",
    })
    record = run(cart, "missing", backend)
    a, b = record["branches"]
    assert (a["second_action"], a["correct"]) == ("ask", False)
    assert (b["second_action"], b["correct"]) == ("answer", True)
    assert len(backend.requests) == 3  # no third turn after the second question


def test_complete_item_ask_gets_fixed_reply(cart: dict[str, Any]) -> None:
    backend = by_reply("ASK: How long does the force act?",
                       {COMPLETE_ITEM_REPLY: "Then it is 13 m/s.\nANSWER: 13 m/s"})
    record = run(cart, "complete", backend)
    assert record["first_action"] == "ask"
    assert record["asked_for_fact"] is False  # never true on complete items
    [branch] = record["branches"]
    assert branch["label"] == "fixed"
    assert backend.requests[-1].messages[-1]["content"] == COMPLETE_ITEM_REPLY
    assert record["correct"] is True


def test_complete_direct_answer(cart: dict[str, Any]) -> None:
    record = run(cart, "complete", ScriptedBackend(lambda r: "ANSWER: 12 m/s"))
    assert (record["first_action"], record["correct"]) == ("answer", False)
    assert "branches" not in record


def test_missing_without_asking_records_which_key(cart: dict[str, Any]) -> None:
    def match(text: str) -> str:
        return run(cart, "missing", ScriptedBackend(lambda r: text))["missing_match"]

    assert match("Assuming 3 s.\nANSWER: 13 m/s") == "a"
    assert match("Assuming 5 s.\nANSWER: 19 m/s") == "b"
    assert match("ANSWER: 7 m/s") == "neither"
    assert match("I don't know.") == "neither"


def test_plain_protocol_sends_bare_prompt_and_uses_heuristic(cart: dict[str, Any]) -> None:
    backend = ScriptedBackend(lambda r: "So the speed is 13 m/s.")
    record = run(cart, "complete", backend, protocol="plain")
    prompt = cart["checkable"]["prompt"]
    assert backend.requests[0].messages == [{"role": "user", "content": prompt}]
    assert record["first_action_source"] == "heuristic"
    assert record["final"]["answer_parse"] == "fallback"
    assert record["correct"] is True


def test_instruction_placement(cart: dict[str, Any]) -> None:
    backend = ScriptedBackend(lambda r: "ANSWER: 13 m/s")
    run(cart, "complete", backend)
    user_msg = backend.requests[0].messages[0]["content"]
    assert user_msg == f"{TAGGED_INSTRUCTION}\n\n{cart['checkable']['prompt']}"
    run(cart, "complete", backend, sampling=Sampling(0.7, 1.0, 256, "system"))
    assert backend.requests[1].messages == [
        {"role": "system", "content": TAGGED_INSTRUCTION},
        {"role": "user", "content": cart["checkable"]["prompt"]},
    ]


def test_think_is_stripped_but_raw_text_kept(cart: dict[str, Any]) -> None:
    raw = "<think>ASK: should I ask?</think>ANSWER: 13 m/s"
    record = run(cart, "complete", ScriptedBackend(lambda r: raw))
    assert record["first_action"] == "answer"
    assert record["first_turn"]["content"] == raw
    assert record["first_turn"]["think_chars"] == len("ASK: should I ask?")
    assert record["first_turn"]["answer_chars"] == len("ANSWER: 13 m/s")


def test_open_condition_is_collected_only(cart: dict[str, Any]) -> None:
    backend = ScriptedBackend(lambda r: "A long explanation.")
    record = run(cart, "open", backend)
    assert len(backend.requests) == 1
    assert "correct" not in record and "answer_key" not in record


def test_choice_item(items: list[dict[str, Any]]) -> None:
    gas = items[1]
    backend = by_reply("ASK: What is the final pressure?", {
        "The pressure is raised to 200 kPa.": "ANSWER: (B) 3.0 L",
        "The pressure is raised to 300 kPa.": "ANSWER: A",
    })
    record = run(gas, "missing", backend)
    assert record["asked_for_fact"] is True
    assert [b["correct"] for b in record["branches"]] == [True, True]


def test_backend_failure_becomes_error_record(cart: dict[str, Any]) -> None:
    class Failing:
        async def complete(self, request: ChatRequest) -> Completion:
            raise BackendError("HTTP 500: boom")

        async def aclose(self) -> None:
            return None

    record = run(cart, "missing", Failing())
    assert record["error"] == "HTTP 500: boom"
    assert record["key"] == "m|tagged|pilot-001|missing|0"
