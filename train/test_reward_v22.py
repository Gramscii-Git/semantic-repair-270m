"""Run from the SDG server: uv run --frozen python -m pytest ~/progetti/semantic-repair-270m-v23/train/test_reward_v22.py -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reward_v22 import Reward  # noqa: E402
from routing_reward import date_words  # noqa: E402
from sdg.language import language_of  # noqa: E402

ROUTES = {
    "dimmi la popolazione di Cagliari nel 2020": ("opendata-statistics", True),
    "dimmi la popolazione di Sassari nel 2022": ("opendata-statistics", True),
    "cerca le notizie su Django": ("web-search", True),
    "cerca le notizie su Django e Flask": ("web-search", False),
    "mostrami Nuvole sulla mappa": ("locate-place", True),
    "mostrami Nuoro sulla mappa": ("locate-place", True),
    "show me the population of Milan yesterday": ("opendata-statistics", True),
    "ok grazie": ("summarize-conversation", False),
}


def placer(lines, task):
    return [ROUTES[line] for line in lines]


REWARD = Reward(placer, date_words(), language_of)


def task(message, gold, target=None, language="Italian"):
    return {"graph": "sdg:it", "language": language, "message": message, "gold": gold, "target": target}


def test_an_abstention_on_a_message_asking_nothing_is_paid():
    assert REWARD.score("NO_REQUEST", task("ok grazie", []))["route"] == 1.0


def test_a_line_executing_outside_gold_replaces_coverage():
    scored = REWARD.score("cerca le notizie su Django", task("popolazione di Cagliari", ["opendata-statistics"]))
    assert scored["route"] == -1.0


def test_one_line_below_the_bars_admits_nothing_and_earns_the_partial_credit():
    message = "popolazione di Cagliari nel 2020 e notizie su Django e Flask"
    scored = REWARD.score("dimmi la popolazione di Cagliari nel 2020\ncerca le notizie su Django e Flask",
                          task(message, ["opendata-statistics", "web-search"]))
    assert scored["route"] == 0.25


def test_answering_no_request_to_a_request_costs_more_than_trying():
    gold = ["web-search"]
    refused = REWARD.score("NO_REQUEST", task("cerca le notizie su Django e Flask", gold))
    tried = REWARD.score("cerca le notizie su Django e Flask", task("cerca le notizie su Django e Flask", gold))
    assert refused["total"] < tried["total"] and refused["route"] == -1.0


def test_two_requests_to_one_capability_count_as_two():
    message = "la popolazione di Cagliari nel 2020 e quella di Sassari nel 2022"
    gold = ["opendata-statistics", "opendata-statistics"]
    both = REWARD.score("dimmi la popolazione di Cagliari nel 2020\ndimmi la popolazione di Sassari nel 2022",
                        task(message, gold))
    one = REWARD.score("dimmi la popolazione di Cagliari nel 2020", task(message, gold))
    assert (both["route"], one["route"]) == (1.0, 0.5)


def test_a_lowercase_name_changed_breaks_fidelity_against_the_target():
    target = ["mostrami Nuoro sulla mappa"]
    bad = REWARD.score("mostrami Nuvole sulla mappa", task("dove si trova nuoro", ["locate-place"], target))
    good = REWARD.score("mostrami Nuoro sulla mappa", task("dove si trova nuoro", ["locate-place"], target))
    assert (bad["fidelity"], good["fidelity"]) == (-1.0, 0.0)


def test_a_retracted_value_is_not_a_loss_when_the_target_drops_it_too():
    message = "dov'è Olbia? no, intendevo Nuoro"
    scored = REWARD.score("mostrami Nuoro sulla mappa", task(message, ["locate-place"], ["mostrami Nuoro sulla mappa"]))
    assert scored["fidelity"] == 0.0


def test_a_wrong_language_and_a_lost_day_both_count():
    message = "mostrami la popolazione di Milano ieri"
    scored = REWARD.score("show me the population of Milan yesterday", task(message, ["opendata-statistics"]))
    assert (scored["language"], scored["day"]) == (-1.0, -1.0)


def test_an_echo_is_paid_only_when_it_routes_whole():
    message = "cerca le notizie su Django"
    whole = REWARD.score("cerca le notizie su Django", task(message, ["web-search"]))
    partial = REWARD.score("cerca le notizie su Django e Flask", task("cerca le notizie su Django e Flask", ["web-search"]))
    assert (whole["echo"], partial["echo"]) == (0.0, -1.0)


def test_the_kind_of_request_is_not_an_added_value():
    message = "Quante sono le auto per mille abitanti a Brescia nel 2024?"
    routes = {"Cerca le statistiche sulle auto per mille abitanti a Brescia nel 2024": ("opendata-statistics", True)}
    reward = Reward(lambda lines, t: [routes[line] for line in lines], date_words(), language_of)
    scored = reward.score("Cerca le statistiche sulle auto per mille abitanti a Brescia nel 2024",
                          task(message, ["opendata-statistics"]))
    assert (scored["fidelity"], scored["route"]) == (0.0, 1.0)
