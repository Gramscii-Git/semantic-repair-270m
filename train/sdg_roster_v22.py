"""The live SDG roster the GRPO reward routes against, written once so the trainer needs no engine.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m-v23/train/sdg_roster_v22.py

Writes `data/sdg_roster.json`: per workspace language, the capabilities a chat without sources may be
answered from, each with the text the router embeds ("title\\ndescription").
"""
import json
from pathlib import Path

from sdg.capability_runs import routable_nodes
from sdg.config import get_settings
from sdg.plugins import enabled_roots, load_plugins
from sdg.registry import language_dir, load_workspace

OUT = Path(__file__).resolve().parents[1] / "data" / "sdg_roster.json"
LANGUAGE = {"it": "Italian", "en": "English"}


def main() -> None:
    settings = get_settings()
    registry = load_plugins(settings.plugins_dir)
    roster = {}
    for code, language in LANGUAGE.items():
        graph = load_workspace(language_dir(settings.workspace_dir, code), settings.http_credentials,
                               plugins=enabled_roots(registry, code),
                               installed=[plugin.manifest.id for plugin in registry.installed])
        allowed = routable_nodes(graph, {"document": []})
        roster[language] = {node.id: f"{node.title}\n{node.description}" for node in graph.nodes if node.id in allowed}
    OUT.write_text(json.dumps(roster, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print({language: sorted(nodes) for language, nodes in roster.items()})


if __name__ == "__main__":
    main()
