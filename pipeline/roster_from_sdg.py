"""The roster the generator reads, from the live SDG workspace: each language's routable capabilities (every installed
plugin's included, as a space with all of them assigned sees them), as {"<code>": {"<id>": {"title", "description"}}};
with --documents, as a chat with documents selected sees them, the capabilities that read them included.

    cd <sdg>/server && .venv/bin/python ~/progetti/semantic-repair-270m/pipeline/roster_from_sdg.py OUT.json [--documents]
"""

import json
import sys
from pathlib import Path


def main() -> None:
    from sdg.capability_runs import routable_nodes
    from sdg.config import get_settings
    from sdg.plugins import PluginRoot, load_plugins
    from sdg.registry import language_dir, load_workspace

    settings = get_settings()
    registry = load_plugins(settings.plugins_dir)
    roster = {}
    for code in ("it", "en"):
        roots = [PluginRoot(id=plugin.manifest.id, root=plugin.workspace_root(code), graphs=plugin.graphs_dir())
                 for plugin in registry.installed if plugin.workspace_root(code) is not None]
        graph = load_workspace(language_dir(settings.workspace_dir, code), settings.http_credentials, plugins=roots,
                               installed=[plugin.manifest.id for plugin in registry.installed])
        allowed = routable_nodes(graph, {"document": ["selected"] if "--documents" in sys.argv else []})
        roster[code] = {node.id: {"title": node.title, "description": " ".join(node.description.split())}
                        for node in graph.nodes if node.id in allowed}
    Path(sys.argv[1]).write_text(json.dumps(roster, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print({code: len(items) for code, items in roster.items()})


if __name__ == "__main__":
    main()
