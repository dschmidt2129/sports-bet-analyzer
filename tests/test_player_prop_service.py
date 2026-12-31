import math
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from sports_bet_analyzer import player_prop_service
from sports_bet_analyzer.player_prop_service import (
    PlayerPropService,
    consensus_over_probabilities,
    market_over_probabilities,
)
from sports_bet_analyzer.player_stats import ladder_over_probability


def _starts_in(days):
    return {"startsAt": (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()}


class FakeClient:
    def __init__(self, events):
        self.response = events
        self.calls = []

    def events(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeHistory:
    def __init__(self):
        self.saved = []

    def save_player_prop_snapshots(self, quotes):
        self.saved.extend(quotes)


@pytest.fixture
def open_week(monkeypatch):
    """A week window around the current time, so tests do not depend on the weekday."""
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(
        player_prop_service,
        "current_week_window",
        lambda: (now - timedelta(days=3), now + timedelta(days=4)),
    )


def test_service_persists_and_caches_player_prop_quotes(open_week):
    client = FakeClient(
        [
            {
                "eventID": "event-1",
                "status": _starts_in(1),
                "players": {"player-1": {"name": "Player One", "teamID": "team-1"}},
                "odds": {
                    "rushing_yards-player-1-game-ou-over": {
                        "oddID": "rushing_yards-player-1-game-ou-over",
                        "statID": "rushing_yards",
                        "statEntityID": "player-1",
                        "playerID": "player-1",
                        "periodID": "game",
                        "betTypeID": "ou",
                        "sideID": "over",
                        "byBookmaker": {
                            "draftkings": {
                                "available": True,
                                "overUnder": "65.5",
                                "odds": "-110",
                            }
                        },
                    }
                },
            }
        ]
    )
    history = FakeHistory()
    service = PlayerPropService(client=client, history=history)

    first = service.load_player_props("nfl")
    second = service.load_player_props("nfl")

    assert first == second
    assert len(client.calls) == 1
    assert client.calls[0]["league_id"] == "NFL"
    assert history.saved == first
    assert first[0]["line"] == 65.5


def _event(event_id, period_id="game"):
    return {
        "eventID": event_id,
        "status": _starts_in(1),
        "players": {"p": {"name": "P"}},
        "odds": {
            "o": {
                "statID": "rushing_yards",
                "playerID": "p",
                "periodID": period_id,
                "betTypeID": "ou",
                "sideID": "over",
                "byBookmaker": {"draftkings": {"overUnder": "10.5", "odds": "-110"}},
            }
        },
    }


def test_only_full_game_quotes_are_saved(open_week):
    history = FakeHistory()
    service = PlayerPropService(
        client=FakeClient([_event("full"), _event("quarter", "1q")]), history=history
    )

    assert len(service.load_player_props("nfl")) == 2
    assert [q["event_id"] for q in history.saved] == ["full"]


def test_an_empty_answer_is_retried_but_games_without_props_are_cached(open_week):
    client = FakeClient([])  # what the client returns when a request fails
    service = PlayerPropService(client=client, history=FakeHistory())
    assert service.load_player_props("nfl") == []
    client.response = [_event("e1")]
    assert len(service.load_player_props("nfl")) == 1

    no_props = FakeClient([{**_event("e2"), "odds": {}}])
    service = PlayerPropService(client=no_props, history=FakeHistory())
    service.load_player_props("nfl")
    service.load_player_props("nfl")
    assert len(no_props.calls) == 1


def test_refresh_time_is_kept_per_league_and_only_moves_on_a_real_load(open_week):
    service = PlayerPropService(
        client=FakeClient([_event("e1")]), history=FakeHistory()
    )
    service.load_player_props("nfl")
    first = service.refreshed_at["nfl"]

    service.load_player_props("college-football")
    service.load_player_props("nfl")  # served from the cache

    assert service.refreshed_at["nfl"] is first


def test_overlapping_requests_share_one_load(open_week):
    class SlowClient(FakeClient):
        def events(self, **kwargs):
            time.sleep(0.1)
            return super().events(**kwargs)

    client = SlowClient([_event("e1")])
    service = PlayerPropService(client=client, history=FakeHistory())
    threads = [
        threading.Thread(target=service.load_player_props, args=("nfl",))
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(client.calls) == 1


def test_service_keeps_only_upcoming_events_this_week(open_week):
    def event(event_id, days):
        return {
            "eventID": event_id,
            "status": _starts_in(days),
            "players": {"p": {"name": "P"}},
            "odds": {
                "o": {
                    "oddID": "o",
                    "statID": "rushing_yards",
                    "playerID": "p",
                    "betTypeID": "ou",
                    "sideID": "over",
                    "byBookmaker": {
                        "draftkings": {
                            "available": True,
                            "overUnder": "10.5",
                            "odds": "-110",
                        }
                    },
                }
            },
        }

    client = FakeClient(
        [
            event("old", -14),
            event("started", -0.05),
            event("next", 1),
            event("later", 30),
        ]
    )
    service = PlayerPropService(client=client, history=FakeHistory())

    assert {q["event_id"] for q in service.load_player_props("nfl")} == {"next"}


def test_service_rejects_unknown_league():
    service = PlayerPropService(client=FakeClient([]), history=FakeHistory())

    try:
        service.load_player_props("mlb")
    except ValueError as exc:
        assert "Unsupported player-prop league" in str(exc)
    else:
        raise AssertionError("Expected unsupported league to be rejected")


class MarketOnlyPredictor:
    def has_weights(self, bet_type, league=None):
        return False

    def predict_probability(self, bet_type, features, league=None):
        raise AssertionError("The model must not run without weights")


class StatModelPredictor:
    """A 'trained' model that fully trusts the stat model: p = sigmoid(market_logit + stat_edge)."""

    def has_weights(self, bet_type, league=None):
        return True

    def predict_probability(self, bet_type, features, league=None):
        return 1 / (1 + math.exp(-(features["market_logit"] + features["stat_edge"])))


class FakeStatsProvider:
    def index(self, league):
        return object()


def _quote(
    odd_id,
    side,
    odds=-110,
    book="draftkings",
    player="p",
    line=100.0,
    period="game",
    **extra,
):
    return {
        "event_id": "e1",
        "league": "nfl",
        "odd_id": odd_id,
        "player_id": player,
        "player_name": player,
        "team_id": None,
        "opponent_team_id": None,
        "stat_id": "rushing_yards",
        "period_id": period,
        "side_id": side,
        "bookmaker_id": book,
        "line": line,
        "odds": odds,
        "fair_odds": None,
        "captured_at": "t",
        **extra,
    }


def _pair(name, over_odds=-110, under_odds=-110, **kwargs):
    """Both sides of one market at one book, so a no-vig price can be computed."""
    kwargs.setdefault("player", name)
    return [
        _quote(name, "over", odds=over_odds, **kwargs),
        _quote(f"{name}-under", "under", odds=under_odds, **kwargs),
    ]


def _service(quotes, monkeypatch=None, stat_over=None):
    """A service over cached quotes; with stat_over ({player: P(over)}) the trained-model path is on."""
    if stat_over is None:
        service = PlayerPropService(
            client=FakeClient([]),
            history=FakeHistory(),
            predictor=MarketOnlyPredictor(),
        )
    else:

        def fake_inputs(
            index, player_name, team_id, opponent_team_id, stat_id, line, before
        ):
            if player_name not in stat_over:
                return None
            return {
                "season_avg": 1.0,
                "last3_avg": 1.0,
                "opponent_factor": 0.0,
                "stat_over_probability": stat_over[player_name],
            }

        monkeypatch.setattr(player_prop_service, "prop_inputs", fake_inputs)
        service = PlayerPropService(
            client=FakeClient([]),
            history=FakeHistory(),
            predictor=StatModelPredictor(),
            stats_provider=FakeStatsProvider(),
        )
    service._cache["nfl"] = (float("inf"), quotes)
    return service


def test_without_a_model_props_use_the_book_price_and_keep_the_best_value_book():
    quotes = _pair("a") + _pair("a", over_odds=105, under_odds=-125, book="fanduel")

    ranked = _service(quotes).ranked_player_props("nfl")

    over = next(q for q in ranked if q["side_id"] == "over")
    assert len(ranked) == 2
    assert (
        over["bookmaker_id"] == "fanduel"
    )  # better expected value than DraftKings' -110
    assert over["probability"] == pytest.approx(over["market_probability"])
    assert over["market_probability"] == pytest.approx(0.4675, abs=0.001)


def test_trained_model_orders_props_and_prices_unders_as_the_complement(monkeypatch):
    quotes = [q for i in range(9) for q in _pair(f"o{i}")]
    stat_over = {f"o{i}": 0.51 + i * 0.01 for i in range(9)}

    top = _service(quotes, monkeypatch, stat_over).ranked_player_props("nfl")

    assert len(top) == 18
    assert [q["odd_id"] for q in top[:9]] == [f"o{i}" for i in range(8, -1, -1)]
    assert top[0]["probability"] == pytest.approx(0.59)
    under = next(q for q in top if q["odd_id"] == "o8-under")
    assert under["probability"] == pytest.approx(0.41)


def test_trained_model_falls_back_to_the_market_without_player_history(monkeypatch):
    ranked = _service(_pair("rookie"), monkeypatch, stat_over={}).ranked_player_props(
        "nfl"
    )

    assert all(q["probability"] == pytest.approx(0.5) for q in ranked)


def test_trained_model_is_not_applied_to_partial_game_props(monkeypatch):
    quotes = _pair("q1", period="1q")

    ranked = _service(quotes, monkeypatch, {"q1": 0.6}).ranked_player_props(
        "nfl", periods=None
    )

    assert all(q["probability"] == pytest.approx(0.5) for q in ranked)


def test_ranked_player_props_can_require_a_bookmaker():
    quotes = _pair("market-dk", book="draftkings") + _pair("market-fd", book="fanduel")

    ranked = _service(quotes).ranked_player_props("nfl", bookmaker_id="draftkings")

    assert {quote["odd_id"] for quote in ranked} == {"market-dk", "market-dk-under"}
    assert all(quote["bookmaker_id"] == "draftkings" for quote in ranked)


@pytest.mark.parametrize("book", ["bovada", "espnbet"])
def test_ranked_player_props_never_suggests_excluded_books(book):
    # The excluded book has the best price on "a" and is the only book on "b".
    quotes = (
        _pair("a")
        + _pair("a", over_odds=105, under_odds=105, book=book)
        + _pair("b", book=book)
    )

    ranked = _service(quotes).ranked_player_props("nfl")

    assert {q["odd_id"] for q in ranked} == {"a", "a-under"}
    assert all(q["bookmaker_id"] == "draftkings" for q in ranked)


def test_ranked_player_props_drops_one_sided_markets():
    # The real case: only an over is offered, so SportsGameOdds' fair price (-2842) is meaningless.
    quote = _quote("td-over", "over", odds=25000, line=1.5, fair_odds=-2842)

    assert _service([quote]).ranked_player_props("nfl") == []


def test_ranked_player_props_uses_fair_odds_only_at_the_same_line():
    mismatched = _pair(
        "td", over_odds=500, under_odds=-800, line=1.5, fair_odds=-2842, fair_line=0.5
    )
    ranked = _service(mismatched).ranked_player_props("nfl")
    over = next(q for q in ranked if q["side_id"] == "over")
    assert over["probability"] == pytest.approx(over["market_probability"])
    assert over["probability"] == pytest.approx(0.158, abs=0.001)

    matched = _pair(
        "td", over_odds=500, under_odds=-800, line=1.5, fair_odds=550, fair_line=1.5
    )
    over = next(
        q
        for q in _service(matched).ranked_player_props("nfl")
        if q["side_id"] == "over"
    )
    assert over["probability"] == pytest.approx(100 / 650)


def test_ranked_player_props_drops_estimates_far_from_the_market(monkeypatch):
    # The model says 0.80 on the over, but the book's no-vig price is 0.50.
    ranked = _service(_pair("far"), monkeypatch, {"far": 0.8}).ranked_player_props(
        "nfl"
    )

    assert ranked == []


def test_ranked_player_props_defaults_to_full_game_periods():
    quotes = _pair("q1", period="1q")

    assert _service(quotes).ranked_player_props("nfl") == []
    assert len(_service(quotes).ranked_player_props("nfl", periods=None)) == 2


def test_one_sided_lines_are_priced_from_the_players_two_sided_line():
    def td(side, odds, line, book="draftkings"):
        return {
            **_quote(
                f"td-{line}-{side}",
                side,
                odds=odds,
                line=line,
                book=book,
                player="star",
            ),
            "stat_id": "touchdowns",
        }

    anytime_over = (150 / 250) / (150 / 250 + 100 / 220)  # -150 / +120 two-sided
    quotes = [td("over", -150, 0.5), td("under", 120, 0.5), td("over", 400, 1.5)]

    markets = market_over_probabilities(quotes)
    over, derived = markets[("e1", "star", "touchdowns", "game", 1.5)]
    assert derived is True
    assert over == pytest.approx(
        ladder_over_probability("touchdowns", 0.5, anytime_over, 1.5)
    )
    assert markets[("e1", "star", "touchdowns", "game", 0.5)] == (
        pytest.approx(anytime_over),
        False,
    )

    ranked = _service(quotes).ranked_player_props("nfl")
    two_plus = next(q for q in ranked if q["line"] == 1.5)
    assert two_plus["market_derived"] is True
    assert two_plus["probability"] == pytest.approx(over)


def test_yes_only_touchdown_props_use_a_plausible_fair_price_and_price_two_plus_from_it():
    def td(line, odds, fair_odds, fair_line):
        return {
            **_quote(
                f"td-{line}",
                "over",
                odds=odds,
                line=line,
                player="star",
                fair_odds=fair_odds,
                fair_line=fair_line,
            ),
            "stat_id": "touchdowns",
        }

    anytime = td(
        0.5, 135, 149, 0.5
    )  # books post "yes" only; fair price removes the margin
    two_plus = td(
        1.5, 1200, -2842, 1.5
    )  # nonsense fair price, far from the book's +1200

    markets = market_over_probabilities([anytime, two_plus])

    anytime_over, anytime_derived = markets[("e1", "star", "touchdowns", "game", 0.5)]
    assert anytime_derived is True
    assert anytime_over == pytest.approx(100 / 249)
    two_plus_over, _ = markets[("e1", "star", "touchdowns", "game", 1.5)]
    assert two_plus_over == pytest.approx(
        ladder_over_probability("touchdowns", 0.5, 100 / 249, 1.5)
    )

    ranked = {
        q["line"]: q for q in _service([anytime, two_plus]).ranked_player_props("nfl")
    }
    assert ranked[1.5]["probability"] == pytest.approx(
        two_plus_over
    )  # -2842 is never used
    assert ranked[0.5]["probability"] == pytest.approx(100 / 249)


def test_a_one_sided_book_uses_other_books_consensus_at_the_same_line():
    quotes = _pair("p", book="fanduel") + [_quote("p", "over", odds=-105, player="p")]

    ranked = _service(quotes).ranked_player_props("nfl", bookmaker_id="draftkings")

    assert len(ranked) == 1
    assert ranked[0]["market_probability"] == pytest.approx(0.5)
    assert ranked[0]["market_derived"] is False


def test_consensus_over_probability_averages_books_at_the_same_line():
    quotes = (
        _pair("p", over_odds=-110, under_odds=-110)
        + _pair("p", over_odds=-130, under_odds=110, book="fanduel")
        + _pair("p", over_odds=-200, under_odds=150, book="caesars", line=90.5)
    )

    consensus = consensus_over_probabilities(quotes)

    fanduel_over = (130 / 230) / (130 / 230 + 100 / 210)
    assert consensus[("e1", "p", "rushing_yards", "game", 100.0)] == pytest.approx(
        (0.5 + fanduel_over) / 2
    )
    assert ("e1", "p", "rushing_yards", "game", 90.5) in consensus


def test_current_week_window_runs_wednesday_to_wednesday():
    from sports_bet_analyzer.player_prop_service import current_week_window

    start, end = current_week_window(
        datetime(2026, 10, 17, 15, 30, tzinfo=timezone.utc)
    )

    assert start == datetime(2026, 10, 14, 8, tzinfo=timezone.utc)
    assert end == datetime(2026, 10, 21, 8, tzinfo=timezone.utc)

    # Tuesday-night games kick off after 00:00 UTC on Wednesday and belong to the ending week.
    tuesday_kickoff = datetime(2026, 11, 11, 0, 0, tzinfo=timezone.utc)
    start, end = current_week_window(tuesday_kickoff - timedelta(hours=8))
    assert start <= tuesday_kickoff < end
    assert current_week_window(tuesday_kickoff + timedelta(hours=7)) == (start, end)
    assert current_week_window(tuesday_kickoff + timedelta(hours=8))[0] == end
