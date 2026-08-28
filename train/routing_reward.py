"""The one reward: what a rewrite is worth, in the space that decides.

Imported by the bench that grades checkpoints and by the rejection sampler
that keeps candidates. One definition, because a sampler keeping what a
different function calls good would build a training set for a reward
nobody runs.

A verdict is one of:

    exact    the executed capabilities are the goal
    safe     a genuine subset of it, nothing outside
    abstain  nothing cleared the margin
    harm     something outside the goal executed
    lingua   answered in a language the question was not asked in
    data     the day the question named is gone from the rewrite

The last two come before routing is looked at, and in that order. A
rewrite in the wrong language cannot route at all — the contracts it would
be compared against are in the question's language — and it lost the date
by translating it, so naming that failure "data" would file the larger
fault under the smaller one.
"""

import math
import re
import sys
import unicodedata
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from sdg.dates import read as read_dates  # noqa: E402
from sdg.language import language_of  # noqa: E402
from sdg.registry import _parse_dates_yaml  # noqa: E402

SENTINEL = "NO_REQUEST"

# The day dates resolve against. Fixed, because a reward that moves with
# the calendar grades two checkpoints on two different benches: "last
# Tuesday" is a different span in March than in August, and a run resumed
# tomorrow would not be comparable with the one it resumes.
TODAY = date(2026, 8, 24)

# One date vocabulary per language. There is none in this file on purpose:
# a form nobody listed is a form the engine cannot resolve, and inventing
# one here would let the reward pay for a phrase the engine will not
# understand.
#
# Italian and English read the engine's OWN files, so the reward cannot
# drift from what the product resolves. The other three have no workspace
# in the product yet — a language directory there is a whole workspace, and
# half of one is a fragment its rules forbid — so their vocabulary lives
# with this bench, in the same schema, ready to move when a workspace
# exists.
DATE_WORDS = {
    "Italian": SDG / "workspace" / "it" / "dates.yaml",
    "English": SDG / "workspace" / "en" / "dates.yaml",
    "French": PROJECT / "data" / "date_words" / "fr.yaml",
    "German": PROJECT / "data" / "date_words" / "de.yaml",
    "Spanish": PROJECT / "data" / "date_words" / "es.yaml",
}


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def flattened(text: str) -> str:
    """Text as the date check compares it: case and accents removed.

    Folded because a rewrite that writes "Pasqua" as "pasqua" has kept the
    phrase, and one that writes "Paques" for "Pâques" has kept it too —
    badly, but it is still the same day. What this catches is the phrase
    being REPLACED, not respelled."""
    lowered = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in lowered if unicodedata.category(c) != "Mn")


def date_words() -> dict:
    """One vocabulary per language that has a file. A language without one
    is a language whose dates cannot be seen, and the caller counts it out
    loud rather than scoring it as if it named none."""
    return {name: _parse_dates_yaml(path) for name, path in DATE_WORDS.items()
            if path.exists()}


def time_said(message: str, language: str, words: dict) -> str | None:
    """The words that made the engine resolve a day, or None.

    This is `sdg.dates.read` — the same reader the engine runs — so the
    reward pays for exactly the phrases the engine can act on, and never
    for one it would not have understood anyway. `said` is what the reader
    matched, which is the string the rewrite has to carry through."""
    if language not in words:
        return None
    found = read_dates(message, TODAY, words[language])
    return found.said if found and found.said else None


def is_echo(lines: list[str], message: str, floor: float = 0.85) -> bool:
    """Did the seat hand the question back instead of rewriting it.

    Not a verdict: an echo can route correctly and score `exact`. It is
    counted apart because it is the degenerate way to satisfy every other
    column at once — a copy is always in the question's language and always
    carries the day it named — and a bench that cannot see it rewards a
    seat for doing nothing. The corpus already showed the same shortcut on
    the data side: 2,478 of 3,541 same-language rows were verbatim copies.
    """
    if not lines:
        return False
    said = flattened(" ".join(lines))
    return SequenceMatcher(None, said, flattened(message)).ratio() >= floor


def lines_of(out: str) -> list[str]:
    """The request lines a rewrite carries. An abstention is no lines,
    which is a rewrite that executes nothing rather than a broken one."""
    out = out.strip().split("\n=>")[0].strip()
    if out.upper().startswith(SENTINEL):
        return []
    return [x.strip() for x in out.splitlines() if x.strip()]


def grade(executed: set, gold: set) -> str:
    # An empty gold is a message that asks for nothing: executing anything
    # on it is the harm this system exists to avoid, and abstaining is the
    # exact answer, not a miss.
    if not gold:
        return "exact" if not executed else "harm"
    if not executed:
        return "abstain"
    if executed == gold:
        return "exact"
    if executed <= gold:
        return "safe"
    return "harm"


def verdict_of(lines: list[str], task: dict, executed: set) -> str:
    """The whole verdict for one rewrite, language and date included."""
    if lines and any(language_of(line, task["language"]) != task["language"]
                     for line in lines):
        return "lingua"
    said = task.get("_said")
    if said and lines and not any(
        flattened(said) in flattened(line) for line in lines
    ):
        return "data"
    return grade(executed, set(task["gold"]))


WORKSPACE_OF = {"English": "en", "Italian": "it",
                # No workspace of their own yet: judged by the English bars,
                # the deployment's calibration, until a French, German or
                # Spanish workspace declares its own.
                "French": "en", "German": "en", "Spanish": "en"}


def served_bars() -> dict[str, dict[str, float]]:
    """The bars the engine serves, per language, read from the workspaces
    exactly as the engine reads them (declared in workspace.md, the
    deployment's as fallback). One source: the bench, the sampler and
    the GRPO config all judge a line by these, or they disagree with
    production about what executes.

    Read from the front matter of `workspace.md` and not by loading the
    workspace, because loading it also resolves every node, tool and graph:
    a bench measuring the seat then dies when a plugin's capability is
    half-installed, which happened, and the two facts have nothing to do
    with each other. The deployment's numbers stand in for a workspace that
    declares none, exactly as the engine does."""
    from sdg.config import get_settings
    deployment = get_settings().bars()
    out = {}
    for language, code in WORKSPACE_OF.items():
        text = (SDG / "workspace" / code / "workspace.md").read_text(encoding="utf-8")
        declared = {}
        for key in ("confident_margin", "confident_floor"):
            found = re.search(rf"^{key}:\s*([0-9.]+)", text, flags=re.M)
            if found:
                declared[key] = float(found.group(1))
        out[language] = {
            "confident_margin": declared.get("confident_margin",
                                             float(deployment.confident)),
            "confident_floor": declared.get("confident_floor",
                                            float(deployment.floor)),
        }
    return out


def executes(top: float, lead: float, confident_margin: float,
             confident_floor: float) -> bool:
    """The served router's rule, in its order: under the floor nothing is
    reached, whatever the lead; then the margin."""
    if confident_floor and top < confident_floor:
        return False
    return lead >= confident_margin


class Router:
    """Embeds contracts and lines once and remembers them.

    The same graph is scored for every checkpoint and every candidate, so
    embedding it per call would spend the run's time on work already done.

    `bars` is per language, as `served_bars()` returns it; a bare float is
    accepted as a flat confident margin with no floor — the rule the
    bench had before 2026-08-26, kept so an old table can be reproduced.
    """

    def __init__(self, embedder, graphs: dict, translated: dict,
                 bars: dict | float):
        self._embedder = embedder
        self._graphs = graphs
        self._translated = translated
        if isinstance(bars, (int, float)):
            bars = {lang: {"confident_margin": float(bars), "confident_floor": 0.0}
                    for lang in WORKSPACE_OF}
        self._bars = bars
        self._nodes: dict[str, dict] = {}
        self._lines: dict[str, list] = {}

    def nodes_of(self, graph_id: str, language: str) -> dict:
        """The graph's contracts, in the language the question was asked
        in: English from the originals, anything else from the translated
        set, which is the same capabilities with only their surface moved.
        """
        key = f"{language}|{graph_id}"
        if key not in self._nodes:
            texts = (self._graphs[graph_id]["texts"] if language == "English"
                     else self._translated[language][graph_id])
            self._nodes[key] = {
                name: self._embedder.embed_document(f"{name}\n{text}")
                for name, text in texts.items()
            }
        return self._nodes[key]

    def place(self, line: str, nodes: dict) -> tuple[str, float, float]:
        """The winning capability, its top score and its lead."""
        if line not in self._lines:
            self._lines[line] = self._embedder.embed_query(line)
        scored = sorted(((cosine(self._lines[line], v), k)
                         for k, v in nodes.items()), reverse=True)
        top = scored[0][0]
        lead = top - scored[1][0] if len(scored) > 1 else top
        return scored[0][1], top, lead

    def executed(self, lines: list[str], task: dict) -> set:
        """The capabilities a rewrite actually fires: only lines the served
        rule calls confident — over the floor, then over the margin —
        exactly as the engine runs them."""
        nodes = self.nodes_of(task["graph"], task["language"])
        b = self._bars.get(task["language"], self._bars.get("English", {}))
        fired = set()
        for line in lines:
            winner, top, lead = self.place(line, nodes)
            if executes(top, lead, b.get("confident_margin", 0.10),
                        b.get("confident_floor", 0.0)):
                fired.add(winner)
        return fired

    def judge(self, out: str, task: dict) -> tuple[str, list[str]]:
        """One raw rewrite, graded. Returns the verdict and its lines."""
        lines = lines_of(out)
        return verdict_of(lines, task, self.executed(lines, task)), lines
