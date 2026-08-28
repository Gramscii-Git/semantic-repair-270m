"""Every repair model against the workspace SDG actually serves.

    cd server && uv run --with mlx-lm==0.31.3 python \
        ../../semantic-repair-270m/train/score_on_workspace.py

The twin of `score_on_env.py`, and the reason both exist. That one measures
against the reward environment: ten thousand graphs from another corpus,
judged with bars calibrated on this one. This one measures the workspace a
reader actually talks to, with its own served bars and the held-out key
three blind judges wrote against these capabilities.

Run both. Measured 2026-08-28, the two do not rank the middle of the field
the same way: v18 won the reward environment at exact 41 of 900 and came
fourth here, below v16 from two rounds earlier, with the only wrong
execution in the table. A round that climbs one bench has not been shown to
climb the other, and only this one is the thing readers experience.

Only the eight capabilities the judges saw are in the contest. The five
added since (figure-list, library-topics, meeting-notes, presentations,
web-search) are left out: a question landing on one of them would be
counted wrong against a key that never offered it.

Only English and Italian: they are the languages this workspace has
contracts in, and a French question scored against English contracts
measures the fallback, not the model.
"""
import json, sys, collections
from pathlib import Path
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
R = Path.home() / "progetti" / "semantic-repair-270m"
sys.path.insert(0, str(SDG / "server"))
from sdg.config import get_settings
from sdg.embeddings import Embedder
from sdg.registry import load_workspace, load_date_words
from sdg.router import cosine_similarity
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

LINGUA = {"en": "English", "it": "Italian"}
BARRE = {"English": (0.0002, 0.498), "Italian": (0.1007, 0.4526)}

key = json.loads((SDG / "bench" / "questions.json").read_text())
ammesse = set(key["capabilities"])
domande = [i for i in key["items"] if i["lang"] in LINGUA]

s = get_settings()
emb = Embedder(s.embedder_url, prompts_path=s.embedder_prompts_path,
               dense2_path=s.embedder_dense2_path, dense3_path=s.embedder_dense3_path)
nodi = {}
for code, lingua in LINGUA.items():
    ws = load_workspace(SDG / "workspace" / code)
    nodi[lingua] = {n.id: emb.embed_document(f"{n.id}\n{n.description}")
                    for n in ws.nodes if n.id in ammesse}

def eseguite(righe, lingua):
    margine, floor = BARRE[lingua]
    out = set()
    for r in righe:
        if not r.strip():
            continue
        q = emb.embed_query(r)
        p = sorted(((cosine_similarity(q, v), k) for k, v in nodi[lingua].items()), reverse=True)
        top, vinc = p[0]
        lead = top - p[1][0] if len(p) > 1 else top
        if top >= floor and lead >= margine:
            out.add(vinc)
    return out

def voto(fatte, gold):
    if not gold:
        return "exact" if not fatte else "harm"
    if not fatte:
        return "abstain"
    if fatte == gold:
        return "exact"
    if fatte <= gold:
        return "safe"
    return "harm"

def misura(nome, righe_di):
    c = collections.Counter()
    multi_ok = multi_tot = 0
    for d in domande:
        lingua = LINGUA[d["lang"]]
        gold = set(d["label"])
        fatte = eseguite(righe_di(d, lingua), lingua)
        v = voto(fatte, gold)
        c[v] += 1
        if len(gold) > 1:
            multi_tot += 1
            multi_ok += v == "exact"
    return c, multi_ok, multi_tot

print(f"{len(domande)} domande ({sum(1 for d in domande if len(d['label'])>1)} a piu' capacita', "
      f"{sum(1 for d in domande if not d['label'])} di sola astensione) su {len(ammesse)} capacita'")
print(f"{'modello':16} {'exact':>6} {'safe':>5} {'astiene':>8} {'SBAGLIA':>8} {'multi':>8}")

c, mo, mt = misura("nuda", lambda d, l: [d["text"]])
print(f"{'domanda nuda':16} {c['exact']:>6} {c['safe']:>5} {c['abstain']:>8} {c['harm']:>8} {f'{mo}/{mt}':>8}")

for nome, adapter in [("nudo", None)] + [(f"v{n}", str(R / "runs" / f"gemma3-270m-v{n}")) for n in range(14, 20)]:
    try:
        model, tok = load(str(R / "train" / "model"), adapter_path=adapter)
    except Exception as e:
        print(f"{nome:16} non caricabile: {e}")
        continue
    cache = {}
    def righe_di(d, lingua, model=model, tok=tok, cache=cache):
        if d["text"] not in cache:
            out = generate(model, tok, prompt=f"{lingua}: {d['text']}\n=>\n",
                           max_tokens=96, sampler=make_sampler(temp=0.0), verbose=False)
            testo = out.strip().split("\n=>")[0].strip()
            cache[d["text"]] = ([] if testo.upper().startswith("NO_REQUEST")
                                else [x.strip() for x in testo.splitlines() if x.strip()])
        return cache[d["text"]]
    c, mo, mt = misura(nome, righe_di)
    print(f"{nome:16} {c['exact']:>6} {c['safe']:>5} {c['abstain']:>8} {c['harm']:>8} {f'{mo}/{mt}':>8}", flush=True)
