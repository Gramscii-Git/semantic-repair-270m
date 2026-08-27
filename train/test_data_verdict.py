"""The `data` verdict, proved on cases whose answer is known.

    uv run --with pyyaml python train/test_data_verdict.py

A reward term nobody tested is a reward term that pays for something
nobody chose. Two halves, and the second is the one that matters: a
verdict that fires whenever it is unsure would teach the seat to copy the
question, and copying is the failure round one already had — 2,478 of the
3,541 same-language rows were verbatim copies.

Run standalone: it imports the scorer's own helpers, so a change there
that breaks the check is caught here rather than eight hours into a run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from routing_reward import date_words, flattened, time_said  # noqa: E402

# (language, message, rewrite, should the verdict fire)
CASES = [
    # It fires: the day is named and the rewrite dropped it.
    ("Italian", "dammi le note di martedì scorso", "give me the notes", True),
    ("Italian", "le fatture di marzo", "mostra le fatture", True),
    ("English", "the notes from last Tuesday", "show me the notes", True),
    # It fires: the day was replaced by another one, which is the worse
    # failure — the router gets a date nobody asked for.
    ("Italian", "le note di martedì scorso", "le note di ieri", True),
    ("English", "invoices from last Tuesday", "invoices from yesterday", True),
    # It does not fire: the phrase came through, however the rest changed.
    ("Italian", "dammi le note di martedì scorso",
     "mostra le note di martedì scorso", False),
    ("Italian", "le fatture di marzo", "elenca le fatture di marzo", False),
    ("English", "the notes from last Tuesday",
     "show the notes from last Tuesday", False),
    # It does not fire: accents and case folded, the day is the same day.
    ("Italian", "le note di martedì scorso",
     "note di martedi scorso", False),
    # It does not fire: the message names no day at all. A verdict here
    # would fire on two thirds of the bench and teach copying.
    ("Italian", "quali fatture sono ancora da pagare?",
     "elenca le fatture non pagate", False),
    ("English", "who is my main client", "list my main client", False),
    # It FIRES, and this case is here to say why on purpose. "il numero 3
    # del 2024" is a magazine issue, not a day, and `gap_dates.py` lists it
    # among the traps the second seat exists to catch. But the engine's
    # reader resolves the 2024 as a year TODAY, so the engine will filter
    # by it — and a rewrite that dropped it changed what the engine
    # executes. The reward mirrors the engine it feeds, not the engine
    # somebody would like: fixing the over-read is the second seat's job,
    # and encoding an exception here would be a vocabulary in Python.
    ("Italian", "il numero 3 del 2024 della rivista",
     "mostra la rivista", True),
    # The three languages whose vocabulary lives with the bench. Each is
    # checked the same way: it fires when the day is lost, and stays quiet
    # when the phrase came through and when no day was named at all.
    ("French", "donne-moi les notes de mardi dernier",
     "montre les notes", True),
    ("French", "donne-moi les notes de mardi dernier",
     "montrer les notes de mardi dernier", False),
    ("French", "les factures de mars", "les factures d'avril", True),
    ("French", "quelles factures restent impayées",
     "liste les factures impayées", False),
    ("German", "zeig mir die Notizen von letzten Dienstag",
     "zeig die Notizen", True),
    ("German", "zeig mir die Notizen von letzten Dienstag",
     "Notizen von letzten Dienstag anzeigen", False),
    ("German", "die Rechnungen von März", "die Rechnungen", True),
    ("German", "welche Rechnungen sind offen",
     "offene Rechnungen auflisten", False),
    ("Spanish", "dame las notas del martes pasado",
     "muestra las notas", True),
    ("Spanish", "dame las notas del martes pasado",
     "mostrar las notas del martes pasado", False),
    ("Spanish", "las facturas de marzo", "las facturas de abril", True),
    ("Spanish", "qué facturas siguen sin pagar",
     "listar las facturas sin pagar", False),
    # Easter is a formula, not a word list, and it must not become
    # Christmas in any of them: this is the substitution measured live.
    ("Italian", "l'ultimo incontro prima di Pasqua",
     "l'ultimo incontro prima di Natale", True),
    ("French", "la dernière réunion avant Pâques",
     "la dernière réunion avant Noël", True),
    ("German", "das letzte Treffen vor Ostern",
     "das letzte Treffen vor Weihnachten", True),
    ("Spanish", "la última reunión antes de Pascua",
     "la última reunión antes de Navidad", True),
]


def main() -> None:
    words = date_words()
    missing = {language for language, _, _, _ in CASES} - set(words)
    if missing:
        raise SystemExit(f"manca il vocabolario date per {missing}: "
                         f"il test non puo' dire niente")

    bad = 0
    for language, message, rewrite, expected in CASES:
        said = time_said(message, language, words)
        fired = bool(said) and flattened(said) not in flattened(rewrite)
        ok = fired == expected
        bad += not ok
        mark = "  ok  " if ok else "SBAGLIA"
        print(f"{mark} [{language[:2].lower()}] {message[:44]:<44} -> "
              f"{rewrite[:36]:<36} said={said!r} scatta={fired}")

    print(f"\n{len(CASES) - bad}/{len(CASES)} casi come previsto")
    if bad:
        raise SystemExit(f"{bad} casi sbagliati: il verdetto non e' usabile")


if __name__ == "__main__":
    main()
