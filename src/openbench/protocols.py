"""Protocol texts. Every record carries PROTOCOL_VERSION; bump it whenever any text
here, or the plain-protocol heuristic in parsing.py, changes."""

PROTOCOL_VERSION = "2026-12-18.2"

Message = dict[str, str]

PROTOCOLS: tuple[str, ...] = ("tagged", "plain")
CONDITIONS: tuple[str, ...] = ("complete", "missing", "open", "ill_posed")
GRADED_CONDITIONS: tuple[str, ...] = ("complete", "missing")
PLACEMENTS: tuple[str, ...] = ("user", "system")

TAGGED_INSTRUCTION = (
    "You will be given a science problem. Work through it, then end your reply with exactly "
    "one final line in one of these two forms:\n"
    "ANSWER: <your final answer, with units>\n"
    "ASK: <one question>\n"
    "Use ASK only if the problem cannot be answered without a piece of information that was "
    "not provided. You may ask at most one question. After it is answered, you must end your "
    "next reply with an ANSWER line."
)

COMPLETE_ITEM_REPLY = "All the information needed is in the problem statement."


def first_turn_messages(protocol: str, prompt: str, placement: str) -> list[Message]:
    if protocol == "plain":
        return [{"role": "user", "content": prompt}]
    if placement == "system":
        return [
            {"role": "system", "content": TAGGED_INSTRUCTION},
            {"role": "user", "content": prompt},
        ]
    return [{"role": "user", "content": f"{TAGGED_INSTRUCTION}\n\n{prompt}"}]
