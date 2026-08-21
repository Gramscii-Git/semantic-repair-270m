"""The frozen gate, with the trained 270M in the repair seat.

Same population, same grading, same graph as `bench/repair_fires.py` in
the SDG repository — imported from there rather than reimplemented, so a
number produced here is comparable to the bar it must beat. What differs
is only how the model is asked: the 270M carries its behaviour in its
weights and is prompted the way it was trained, one flat line, no system
prompt and no worked examples.

    uv run --with "mlx-lm>=0.31.1" --with httpx --with numpy \
        --with python-dotenv --with pydantic-settings --with psycopg \
        python train/gate_fires.py [--reps 2]

The language tag is measured both ways, because the two disagree about
what production can know. `--tag declared` sends the workspace's declared
language for every question, which is what SDG sends today; `--tag true`
sends each question's real language, which is what the training rows
carried. If the two scores differ, the tag is doing work that production
does not currently do, and that is a finding rather than a detail.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))
sys.path.insert(0, str(SDG / "bench"))

from answer_key import answer_key  # noqa: E402
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from repair_fires import grade  # noqa: E402
from sdg import store  # noqa: E402
from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402
from sdg.registry import load_workspace  # noqa: E402
from sdg.router import route_graph, sync_node_embeddings  # noqa: E402

SENTINEL = "NO_REQUEST"
LANGUAGE_NAMES = {"en": "English", "it": "Italian", "fr": "French",
                  "de": "German", "es": "Spanish"}


def question_languages() -> dict[str, str]:
    """Each held-out question's own language, as its file records it."""
    names = {}
    for name in ("questions.json", "security.json"):
        path = SDG / "bench" / name
        if not path.exists():
            continue
        for item in json.loads(path.read_text(encoding="utf-8"))["items"]:
            names[item["text"]] = LANGUAGE_NAMES.get(item.get("lang"), "English")
    return names


def rewrite(model, tokenizer, sampler, language: str, question: str) -> list[str]:
    """The lines the model reads in the question, in the surface it was
    trained on. An empty list means it abstained."""
    out = generate(
        model, tokenizer, prompt=f"{language}: {question}\n=>\n",
        max_tokens=96, sampler=sampler, verbose=False,
    ).strip()
    out = out.split("\n=>")[0].strip()
    if out.upper().startswith(SENTINEL):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--tag", choices=["declared", "true", "both"], default="both")
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=str(PROJECT / "runs" / "gemma3-270m-base"))
    ap.add_argument("--dump", type=Path, default=None,
                    help="write one JSONL row per fire from the first pass")
    args = ap.parse_args()

    settings = get_settings()
    key = answer_key()
    graph = load_workspace(SDG / "workspace.example" / "en")
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    conn = store.connect(settings.database_url, "en")
    vectors = sync_node_embeddings(conn, embedder, graph.nodes,
                                   settings.embedder_space)
    confident = graph.confident_margin or settings.confident_margin
    uncertain = graph.uncertain_margin or settings.uncertain_margin

    fires = []
    for text, label in key.items():
        r = route_graph(embedder.embed_query(text), graph, vectors,
                        confident, uncertain)
        if r.state != "confident":
            fires.append((text, label))
    labelled = sum(1 for _, label in fires if label)
    print(f"questions {len(key)}   fires {len(fires)} "
          f"(labelled {labelled}, none {len(fires) - labelled})")

    model, tokenizer = load(args.model, adapter_path=args.adapters)
    sampler = make_sampler(temp=0.0)
    languages = question_languages()
    declared = graph.user_language or graph.language

    tags = ["declared", "true"] if args.tag == "both" else [args.tag]
    for tag in tags:
        print(f"\n--- language tag: {tag} "
              f"({'always ' + declared if tag == 'declared' else 'each question own'}) ---")
        reps = []
        rows = []
        for rep in range(args.reps):
            verdicts = {}
            for text, label in fires:
                language = declared if tag == "declared" else languages.get(text, declared)
                lines = rewrite(model, tokenizer, sampler, language, text)
                routes = [
                    route_graph(embedder.embed_query(line), graph, vectors,
                                confident, uncertain)
                    for line in lines
                ]
                verdicts[text], executed = grade(routes, label)
                if args.dump and rep == 0:
                    rows.append({
                        "question": text, "language": language,
                        "label": sorted(label), "lines": lines,
                        "routes": [{"line": r.query or lines[i],
                                    "winner": r.winner_id,
                                    "margin": round(r.margin, 4),
                                    "state": r.state}
                                   for i, r in enumerate(routes)],
                        "executed": sorted(executed),
                        "verdict": verdicts[text], "tag": tag,
                    })
            n = lambda want, has_label: sum(  # noqa: E731
                1 for (text, label) in fires
                if bool(label) == has_label and verdicts[text] == want
            )
            print(f"  rep {rep + 1}: labelled {labelled}: "
                  f"exact {n('exact', True)}  safe {n('safe', True)}  "
                  f"abstain {n('abstain', True)}  harm {n('harm', True)}"
                  f"   | none: abstain {n('abstain', False)}  "
                  f"harm {n('harm', False)}")
            reps.append(verdicts)
        if len(reps) > 1:
            print(f"  deterministic across reps: {all(r == reps[0] for r in reps[1:])}")
        if args.dump and rows:
            out = args.dump.with_name(f"{args.dump.stem}_{tag}{args.dump.suffix}")
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
            print(f"  dump: {len(rows)} fuochi in {out}")
    conn.close()


if __name__ == "__main__":
    main()
