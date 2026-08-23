"""Synthetic workspaces to train a router on: whole graphs, not lists of names.

The dataset this replaces gives a model a pipe-separated line of capability
ids and asks which one a message wants. That teaches word matching rather
than routing: `waste_collection_schedule` contains the words of the
question about waste collection, so the answer is readable off the id
alone. A real workspace matches a question against a CONTRACT, which says
what a capability covers and what it deliberately does not, and against
what its tools can actually DO. Neither is in an id.

So a graph here carries three things the flat lists never did.

Contracts, because that is what routing compares against. Exclusions
inside them, because a contract that only says what it covers cannot
settle a question two capabilities both want.

Tool specifications, because "delete this client" and "show me the
clients" name the same subject and want opposite things, and only the
specification says the tool reads. A router that never saw one cannot
learn to refuse.

Edges, because the engine DESCENDS: roots first, then the winner against
its own refinements. A flat list never shows a parent standing in front of
its children, so a model trained on flat lists has never seen the shape of
the decision it will be asked to make.

Written by one model call per graph, then checked here by code: a graph
that comes back malformed is dropped, never repaired into something nobody
wrote. What the checks refuse is in `problems`, so a run reports what it
threw away rather than quietly keeping less than it says.
"""

import json
import re

# What a graph must hold to be worth training on. A capability with no
# contract is an id again, and a graph with one capability has no routing
# decision in it at all.
MIN_CAPABILITIES = 3
MIN_CONTRACT_CHARS = 60

ID = re.compile(r"^[a-z][a-z0-9-]*$")


def problems(graph: dict) -> list[str]:
    """Everything wrong with a generated graph, named. Empty is a graph to
    keep.

    Checked rather than trusted: a model asked for ten capabilities
    sometimes writes nine, sometimes repeats one under two ids, and
    sometimes draws an edge to a name it never defined. Each of those makes
    a training example that teaches something false, and each is cheap to
    catch here."""
    found = []
    name = graph.get("name", "")
    if not ID.match(str(name)):
        found.append(f"name {name!r} is not an id")

    capabilities = graph.get("capabilities") or []
    if len(capabilities) < MIN_CAPABILITIES:
        found.append(f"{len(capabilities)} capabilities, fewer than {MIN_CAPABILITIES}")

    ids = []
    for capability in capabilities:
        cid = str(capability.get("id", ""))
        if not ID.match(cid):
            found.append(f"capability id {cid!r} is not an id")
            continue
        ids.append(cid)
        contract = str(capability.get("contract", ""))
        if len(contract) < MIN_CONTRACT_CHARS:
            found.append(f"{cid}: contract is {len(contract)} characters")
        if not str(capability.get("tool", "")).strip():
            found.append(f"{cid}: no tool specification")
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        found.append(f"repeated ids: {sorted(duplicates)}")

    known = set(ids)
    for edge in graph.get("edges") or []:
        if not (isinstance(edge, list) and len(edge) == 2):
            found.append(f"edge {edge!r} is not a pair")
            continue
        unknown = [end for end in edge if end not in known]
        if unknown:
            found.append(f"edge reaches undefined {unknown}")
    if _cycles(graph.get("edges") or [], known):
        found.append("edges form a cycle: a route has to end")
    return found


def _cycles(edges: list, ids: set[str]) -> bool:
    """Whether the drawn edges close a loop. The engine refuses a cyclic
    workspace at load, so a cyclic one here is a graph it could never
    serve."""
    children: dict[str, list[str]] = {}
    for edge in edges:
        if isinstance(edge, list) and len(edge) == 2 and set(edge) <= ids:
            children.setdefault(edge[0], []).append(edge[1])
    OPEN, DONE = 1, 2
    state: dict[str, int] = {}
    for start in list(children):
        if state.get(start) == DONE:
            continue
        stack = [(start, list(children.get(start, [])))]
        state[start] = OPEN
        while stack:
            node, pending = stack[-1]
            if not pending:
                state[node] = DONE
                stack.pop()
                continue
            following = pending.pop()
            if state.get(following) == OPEN:
                return True
            if state.get(following) != DONE:
                state[following] = OPEN
                stack.append((following, list(children.get(following, []))))
    return False


def parse(reply: str) -> dict | None:
    """The graph a model wrote, or None when it wrote something else.

    A model asked for JSON returns JSON inside prose often enough that the
    first brace is worth finding, and returns nothing usable often enough
    that this must be allowed to fail rather than raise."""
    start = reply.find("{")
    end = reply.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None


def flat(graph: dict) -> str:
    """The graph as the old dataset wrote one: names only. Kept so a run can
    be compared against the set it replaces on the same axis, never because
    a name is enough to route by."""
    return "|".join([graph["name"], *(c["id"] for c in graph["capabilities"])])


def prompt_view(graph: dict) -> str:
    """The graph as a router is shown it: every capability with its contract
    and what its tool does, and the edges drawn under them.

    This is the whole point of the file. What a model sees here is what a
    reader of a real workspace sees, so what it learns transfers to one."""
    lines = [f"Workspace: {graph['name']}", ""]
    for capability in graph["capabilities"]:
        lines.append(f"* {capability['id']}")
        lines.append(f"    covers: {capability['contract']}")
        lines.append(f"    tool: {capability['tool']}")
    edges = graph.get("edges") or []
    if edges:
        lines.append("")
        lines.append("Refinements (a question descends from the left to the right):")
        lines += [f"* {a} -> {b}" for a, b in edges]
    return "\n".join(lines)
