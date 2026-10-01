"""The GRPO reward of PLAN-GRPO-v22.md: what the Chat would admit, whole and faithful.

`score(text, task)` returns every term on its own and their weighted sum. A task is
{"graph", "language", "message", "gold": [capability, ...], "target": [line, ...] | None}: gold is a
multiset (one entry per request) where the task carries one per request, empty when the message asks
nothing; `target` is the reference rewrite when the task has one.

Terms, each computed on its own:

- route: gold empty, +1 if nothing executes, -1 otherwise. Gold present and the answer NO_REQUEST:
  -1, so abstaining is never safer than trying (a first run without this term collapsed to
  NO_REQUEST on 73 of 80 selection tasks in 100 steps). Gold present and admitted (every line
  confident, as the Chat admits): -1 if any executed capability is outside gold, else the multiset
  coverage. Gold present, not admitted: PARTIAL x the multiset coverage of the lines' top winners.
- fidelity: -1 if a line adds a number or a capitalised name the message does not contain, repeats
  another line, or drops a number or name the target keeps. The words of the request's kind ("cerca
  le statistiche su") are never counted: they are what makes a request routable.
- language: -1 if any line is not in the task's language.
- day: -1 if the message names a day the engine reads and no line keeps it.
- echo: -1 if the completion hands the message back and is not admitted with the whole gold.

Calibration is not here: a term that depends only on the prompt cancels in the group advantage, so
it is an auxiliary loss in the trainer.
"""
from collections import Counter

from audit_v23 import NUMBER, fold, names
from routing_reward import flattened, is_echo, lines_of, time_said

WEIGHTS = {"route": 1.0, "fidelity": 0.5, "language": 1.0, "day": 0.5, "echo": 0.3}
# What a rewrite earns for putting the right capability first without crossing the bars: enough to
# point the gradient at routable wording, far below what an admitted answer earns.
PARTIAL = 0.25


def values(text: str, language: str) -> set[str]:
    found = set(NUMBER.findall(text))
    if language != "German":
        found |= {fold(name) for name in names(text)}
    return found


def unfaithful(lines: list[str], task: dict) -> bool:
    message, language = task["message"], task["language"]
    written = "\n".join(lines)
    said = fold(message)
    if any(value not in said for value in values(written, language)):
        return True
    if len({fold(line) for line in lines}) < len(lines):
        return True
    target = task.get("target")
    if target:
        kept = fold(written)
        return any(value not in kept for value in values("\n".join(target), language))
    return False


class Reward:
    """`placer(lines, task)` returns, per line, (winner, confident) on the task's roster."""

    def __init__(self, placer, words: dict, language_of):
        self._placer = placer
        self._words = words
        self._language_of = language_of

    def score(self, text: str, task: dict) -> dict[str, float]:
        lines = lines_of(text)
        gold = Counter(task["gold"])
        placed = self._placer(lines, task) if lines else []
        admitted = bool(placed) and all(confident for _, confident in placed)
        executed = Counter(winner for winner, _ in placed) if admitted else Counter()

        if not gold:
            route = 1.0 if not executed else -1.0
        elif not lines:
            route = -1.0
        elif not admitted:
            reached = Counter(winner for winner, _ in placed)
            route = PARTIAL * sum((reached & gold).values()) / sum(gold.values())
        elif any(capability not in gold for capability in executed):
            route = -1.0
        else:
            route = sum((executed & gold).values()) / sum(gold.values())

        terms = {
            "route": route,
            "fidelity": -1.0 if lines and unfaithful(lines, task) else 0.0,
            "language": -1.0 if any(self._language_of(line, task["language"]) != task["language"]
                                    for line in lines) else 0.0,
            "day": 0.0,
            "echo": -1.0 if is_echo(lines, task["message"]) and not (gold and executed == gold) else 0.0,
        }
        if lines:
            try:
                said = time_said(task["message"], task["language"], self._words)
            except ValueError:
                said = None
            if said and flattened(said) not in flattened("\n".join(lines)):
                terms["day"] = -1.0
        terms["total"] = sum(WEIGHTS[name] * value for name, value in terms.items())
        return terms

