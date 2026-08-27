"""Turns judged examples into the dataset, through checks no model votes on.

    python pipeline/curate.py [--in data/judged.jsonl] [--out data/dataset.jsonl]

Four gates, all deterministic:

- geometry: every request line must sit further above the jury's own
  spread than an unrelated message ever gets, in the router's own
  embedding space. A line copied from the prompt's worked examples, or
  drifted onto another topic, fails this without anyone reading it. The
  jury is 512 messages holding the SAME number of requests, so a message
  that spreads itself over four topics is measured against messages that
  spread themselves the same way. Fixed at 512 per bucket: against the
  whole dataset the test would get harder the more data we had, since
  every line would face ever more near-twins of its own message, and a
  filter whose strictness depends on dataset size is not measuring the
  example.
- form: bare lines only. Framing ("the user wants"), list markers and
  trailing punctuation are rejected rather than trimmed: a generator that
  produces them produces other things too.
- duplicates: exact, and near-duplicates above 0.97 cosine, keeping the
  first.
- decontamination: nothing within 0.80 cosine of any held-out question the
  gate uses. The gate stays blind, permanently.
- balance: no language may outweigh the smallest by more than a set
  ratio. Sources arrive lopsided — one corpus covers four languages, the
  next five, and English is over-served by both — and a model trained on
  a lopsided mix is quietly a model for the language it saw most.

The embedder is SDG's own, so the geometry these examples are checked in
is the geometry they will be routed in.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(SDG / "server" / ".env", override=True)

from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402

FRAMING = ("the user", "user is", "user wants", "the request is",
           "asking for", "please ", "i will ", "here is")
NEAR_DUPLICATE = 0.97
CONTAMINATED = 0.80
# How far the largest language may run ahead of the smallest before the
# surplus is trimmed. Not 1.0: trimming to exact parity throws away good
# data to buy a symmetry nothing needs.
MAX_LANGUAGE_RATIO = 1.3
# The fixed jury for the geometry check, and the one seed everything
# order-dependent uses: kept constant so a re-run keeps the same dataset.
GEOMETRY_SAMPLE = 512
# How far above the jury's own spread a line has to sit to count as
# belonging to its message. Measured on 5.016 judged rows against forged
# rows built by giving a message somebody else's lines: at 3 sigma the
# forged rows get through 0,38% of the time; at 2,5 they get through 0,9%.
GEOMETRY_SIGMAS = 3.0
# A bucket smaller than this cannot describe a spread, so its rows are
# judged against the mixed jury instead.
GEOMETRY_MIN_BUCKET = 64
SEED = 42


def held_out_questions() -> list[str]:
    out = []
    for name in ("questions.json", "security.json"):
        data = json.loads((SDG / "bench" / name).read_text(encoding="utf-8"))
        out.extend(item["text"] for item in data["items"])
    return out


def malformed(line: str) -> str | None:
    lowered = line.lower()
    if any(lowered.startswith(bad) for bad in FRAMING):
        return "framing"
    if line.endswith((".", "!", "?")) and not line.endswith("?)"):
        return "punctuation"
    if line != line.strip() or "  " in line:
        return "spacing"
    if len(line) > 120:
        return "too long"
    # only an alphabetic capital is framing; a digit or symbol start is a
    # legitimate label ("600 mg ibuprofen", "3rd grade math worksheets")
    if (line[0].isalpha() and not line[0].islower()
            and line.split()[0] not in ("I",)):
        return "capitalised"
    return None


def normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def embed_many(embedder, texts: list[str]) -> np.ndarray:
    """Batched: the server embeds a batch in about the time of one
    answer, and this file places tens of thousands of short strings."""
    out: list[list[float]] = []
    for start in range(0, len(texts), 64):
        out.extend(embedder.embed_queries(texts[start:start + 64]))
    return normalize(np.array(out))


def pair_up_minimal_pairs(rows: list[dict]) -> int:
    """Retroactive group ids for minimal_pair rows generated before
    generate.py started writing them: adjacent rows of the family, same
    language, opposite labels, textually close, are the pair the
    generator wrote — and twins split across train and test would let
    the test score measure memory of a near-copy. Newer rows arrive with
    a group already set and are left alone."""
    from difflib import SequenceMatcher
    paired = 0
    previous = None
    for row in rows:
        if row.get("family") != "minimal_pair" or row.get("group"):
            previous = None
            continue
        if (previous is not None
                and previous["lang"] == row["lang"]
                and bool(previous["requests"]) != bool(row["requests"])
                and SequenceMatcher(None, previous["message"],
                                    row["message"]).ratio() >= 0.55):
            group = f"mp-retro:{hash(previous['message']) & 0xffffffff}"
            previous["group"] = group
            row["group"] = group
            paired += 1
            previous = None
        else:
            previous = row
    return paired


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/judged.jsonl")
    ap.add_argument("--out", default="data/dataset.jsonl")
    # What admits a row. "judged" takes the judge's ACCEPT; "gates" takes
    # every row and lets the four checks below decide alone. The second is
    # for rows nobody judged, and for the finding that produced this
    # option: the round-one judge cost seven exact matches and deleted the
    # same-language rewrites this round exists to teach, while the gates
    # here vote with no model at all.
    ap.add_argument("--admit", choices=("judged", "gates"), default="judged")
    args = ap.parse_args()

    rows = [json.loads(line) for line in
            (ROOT / args.source).read_text(encoding="utf-8").splitlines() if line]
    paired = pair_up_minimal_pairs(rows)
    if paired:
        print(f"  minimal pairs given retroactive groups: {paired}")
    kept = ([row for row in rows if row.get("verdict") == "ACCEPT"]
            if args.admit == "judged" else list(rows))
    dropped = {"judge": len(rows) - len(kept)}

    survivors = []
    for row in kept:
        reasons = [malformed(line) for line in row["requests"]]
        reason = next((r for r in reasons if r), None)
        if reason:
            dropped["form"] = dropped.get("form", 0) + 1
            continue
        survivors.append(row)

    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )

    import random as _random
    _random.seed(SEED)

    # every message embedded once, in batches; the same matrix serves
    # the geometry check, the near-dup check and the decontamination —
    # re-embedding a subset later would pay tens of thousands of round
    # trips for vectors this matrix already holds
    messages = embed_many(embedder, [row["message"] for row in survivors])
    jury = sorted(_random.sample(range(len(survivors)),
                                 min(GEOMETRY_SAMPLE, len(survivors))))
    jury_matrix = messages[jury]
    # a juror that is the row's own parallel twin (same group: a MASSIVE
    # translation, the other half of a minimal pair) can only unfairly
    # raise "against" — mask the whole group, not just the row itself
    jury_groups = [survivors[j].get("group") for j in jury]

    # One jury per request count, because the comparison is otherwise
    # rigged by how many requests a message holds. A message asking four
    # things spreads itself over four topics, so it stands further from
    # each of its own lines than a single-request message does from its
    # one line — while the jury it is measured against is mostly
    # single-request messages, standing close to whatever they are about.
    # Judged that way the gate reads the SHAPE of the message rather than
    # whether the line belongs to it: measured, 94% of one-request rows
    # survived against 12% at three and 1% at four.
    #
    # A jury of messages holding the same number of requests puts the same
    # spreading on both sides of the comparison.
    by_count: dict[int, list[int]] = {}
    for index, row in enumerate(survivors):
        by_count.setdefault(len(row["requests"]), []).append(index)
    peers = {
        count: sorted(_random.sample(pool, min(GEOMETRY_SAMPLE, len(pool))))
        for count, pool in by_count.items()
        if len(pool) >= GEOMETRY_MIN_BUCKET
    }
    peer_matrix = {count: messages[rank] for count, rank in peers.items()}
    peer_groups = {
        count: [survivors[j].get("group") for j in rank]
        for count, rank in peers.items()
    }

    # all request lines embedded in one batched pass, then indexed per row
    flat_lines: list[str] = []
    line_spans: list[tuple[int, int]] = []
    for row in survivors:
        start = len(flat_lines)
        flat_lines.extend(row["requests"])
        line_spans.append((start, len(flat_lines)))
    line_matrix = embed_many(embedder, flat_lines) if flat_lines else None

    # geometry: a line belongs to its own message more than to a fixed
    # jury of others
    geometric, geometric_indices = [], []
    for index, row in enumerate(survivors):
        if not row["requests"]:
            geometric.append(row)
            geometric_indices.append(index)
            continue
        start, stop = line_spans[index]
        lines = line_matrix[start:stop]
        own = lines @ messages[index]
        count = len(row["requests"])
        panel = peers.get(count, jury)
        panel_matrix = peer_matrix.get(count, jury_matrix)
        panel_groups = peer_groups.get(count, jury_groups)
        against = lines @ panel_matrix.T
        keep = np.ones(len(panel), dtype=bool)
        if index in panel:
            keep[panel.index(index)] = False
        group = row.get("group")
        if group:
            for column, panel_group in enumerate(panel_groups):
                if panel_group == group:
                    keep[column] = False
        against = against[:, keep]
        # Not "nearer than every juror": a line about the cat's food is
        # legitimately near a message that is ONLY about the cat's food,
        # and the line's own message, which also books a plumber, cannot
        # win that comparison however well it owns the line. What says the
        # line belongs here is that its own message stands far outside
        # what an unrelated message scores.
        floor = against.mean(axis=1) + GEOMETRY_SIGMAS * against.std(axis=1)
        if np.all(own > floor):
            geometric.append(row)
            geometric_indices.append(index)
        else:
            dropped["geometry"] = dropped.get("geometry", 0) + 1

    # duplicates, exact then near — on the vectors already computed
    seen, unique, unique_indices = set(), [], []
    for row, index in zip(geometric, geometric_indices):
        key = row["message"].strip().lower()
        if key in seen:
            dropped["duplicate"] = dropped.get("duplicate", 0) + 1
            continue
        seen.add(key)
        unique.append(row)
        unique_indices.append(index)
    vectors = []
    if unique:
        matrix = messages[unique_indices]
        keep = []
        for index, row in enumerate(unique):
            if keep and float(np.max(matrix[index] @ matrix[keep].T)) >= NEAR_DUPLICATE:
                dropped["near duplicate"] = dropped.get("near duplicate", 0) + 1
                continue
            keep.append(index)
            vectors.append(matrix[index])
        unique = [unique[i] for i in keep]

    # decontamination against every held-out question
    clean = []
    if unique:
        questions = held_out_questions()
        gate = embed_many(embedder, questions)
        held = {q.strip().lower() for q in questions}
        similarity = np.array(vectors) @ gate.T
        for index, row in enumerate(unique):
            if (row["message"].strip().lower() in held
                    or float(similarity[index].max()) >= CONTAMINATED):
                dropped["contaminated"] = dropped.get("contaminated", 0) + 1
                continue
            clean.append(row)

    # balance: trim the languages that ran ahead, keeping every source
    # represented inside each one rather than cutting whichever came last
    by_language: dict[str, list[dict]] = {}
    for row in clean:
        by_language.setdefault(row["lang"], []).append(row)
    if by_language:
        smallest = min(len(group) for group in by_language.values())
        ceiling = int(smallest * MAX_LANGUAGE_RATIO)
        balanced = []
        for group in (by_language[lang] for lang in sorted(by_language)):
            if len(group) <= ceiling:
                balanced.extend(group)
                continue
            # fill to the ceiling round-robin across sources: equal
            # quotas would strand the headroom a small source cannot use
            # and shrink the language below the ceiling it is owed —
            # measured to invert the 1.3 invariant into 2.1 at scale
            per_source: dict[str, list[dict]] = {}
            for row in group:
                per_source.setdefault(row.get("source", "synthetic"), []).append(row)
            queues = []
            for source_rows in per_source.values():
                _random.shuffle(source_rows)  # not the first written: a sample
                queues.append(source_rows)
            trimmed = []
            while len(trimmed) < ceiling and queues:
                for queue in list(queues):
                    if len(trimmed) >= ceiling:
                        break
                    trimmed.append(queue.pop())
                    if not queue:
                        queues.remove(queue)
            dropped["language balance"] = dropped.get("language balance", 0) + \
                len(group) - len(trimmed)
            balanced.extend(trimmed)
        clean = balanced

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as sink:
        for row in clean:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"{len(rows)} judged -> {len(clean)} kept")
    for reason, count in sorted(dropped.items(), key=lambda kv: -kv[1]):
        print(f"  dropped by {reason:<16} {count}")
    families, languages, sources = {}, {}, {}
    for row in clean:
        families[(row["lang"], row["family"])] = \
            families.get((row["lang"], row["family"]), 0) + 1
        languages[row["lang"]] = languages.get(row["lang"], 0) + 1
        sources[row.get("source", "synthetic")] = \
            sources.get(row.get("source", "synthetic"), 0) + 1
    print(f"  cells covered {len(families)}")
    print(f"  languages {dict(sorted(languages.items()))}")
    for name, count in sorted(sources.items(), key=lambda kv: -kv[1]):
        print(f"  source {name[:44]:<44} {count}")


if __name__ == "__main__":
    main()
