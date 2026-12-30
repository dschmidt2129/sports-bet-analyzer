import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from sports_bet_analyzer import recommendation_service
from sports_bet_analyzer.models import Game, TeamStats
from sports_bet_analyzer.recommendation_service import RecommendationService


class FailedScoreboardClient:
    def fpi(self, league):
        return {}

    def scoreboard(self, league):
        return None


class RecordingHistory:
    def __init__(self):
        self.saved_snapshots = []

    def save_team_stat_snapshot(self, *args, **kwargs):
        self.saved_snapshots.append((args, kwargs))

    def save_game_result(self, game):
        pass


def test_failed_scoreboard_does_not_persist_snapshots():
    history = RecordingHistory()
    service = RecommendationService(
        client=FailedScoreboardClient(),
        predictor=object(),
        history=history,
    )

    assert service.load_recommendations(["nfl"]) == []
    assert history.saved_snapshots == []


class CountingClient(FailedScoreboardClient):
    def __init__(self):
        self.scoreboard_calls = 0

    def scoreboard(self, league):
        self.scoreboard_calls += 1


def test_failed_recommendation_loads_are_not_cached():
    client = CountingClient()
    service = RecommendationService(
        client=client,
        predictor=object(),
        history=RecordingHistory(),
        cache_ttl_seconds=600,
    )

    service.load_recommendations(["nfl"])
    service.load_recommendations(["nfl"])

    assert client.scoreboard_calls == 2


def _service_with_loader(results_by_call, failed_by_call):
    service = RecommendationService(
        client=CountingClient(),
        predictor=object(),
        history=RecordingHistory(),
        cache_ttl_seconds=600,
    )
    calls = []

    def fake_loader(leagues):
        index = len(calls)
        calls.append(tuple(leagues))
        return results_by_call[index], failed_by_call[index]

    service._load_recommendations = fake_loader
    return service, calls


def test_successful_non_empty_recommendations_are_cached_per_league_set_until_ttl_expires():
    service, calls = _service_with_loader([["pick"]] * 4, [False] * 4)

    assert service.load_recommendations(["nfl"]) == ["pick"]
    assert service.load_recommendations(["nfl"]) == ["pick"]
    assert len(calls) == 1

    service.load_recommendations(["college-football"])
    assert len(calls) == 2

    service.cache_ttl_seconds = 0
    service.load_recommendations(["nfl"])
    assert len(calls) == 3


def test_empty_recommendations_are_cached_unless_the_load_failed():
    service, calls = _service_with_loader([[], [], ["pick"]], [True, False, False])

    assert service.load_recommendations(["nfl"]) == []  # failed: tried again
    assert service.load_recommendations(["nfl"]) == []
    assert service.load_recommendations(["nfl"]) == []
    assert len(calls) == 2


def test_partially_failed_recommendations_are_not_cached():
    service, calls = _service_with_loader([["pick"], ["pick"]], [True, False])

    service.load_recommendations(["nfl"])
    service.load_recommendations(["nfl"])
    service.load_recommendations(["nfl"])

    assert len(calls) == 2


def _game(completed=False, kickoff_in_hours=24):
    kickoff = datetime.now(timezone.utc) + timedelta(hours=kickoff_in_hours)
    return Game(
        game_id="g1",
        league="nfl",
        date=kickoff.isoformat(),
        home_team=TeamStats("1", "Home"),
        away_team=TeamStats("2", "Away"),
        completed=completed,
    )


@pytest.mark.parametrize(
    ("completed", "kickoff_in_hours", "ranked"),
    [(False, 24, 1), (False, -1, 0), (True, -5, 0)],
)
def test_only_games_that_have_not_started_are_ranked(
    monkeypatch, completed, kickoff_in_hours, ranked
):
    game = _game(completed, kickoff_in_hours)
    monkeypatch.setattr(
        recommendation_service, "parse_games_from_scoreboard", lambda raw, lg: [game]
    )
    monkeypatch.setattr(
        recommendation_service, "rank_games", lambda games, predictor: list(games)
    )
    service = RecommendationService(
        client=StatsClient(), predictor=object(), history=RecordingHistory()
    )

    assert len(service.load_recommendations(["nfl"])) == ranked


class StatsClient(FailedScoreboardClient):
    """Serves one game's team stats; `down` makes the stats requests fail like a timeout."""

    def __init__(self):
        self.down = False
        self.points = 28.0
        self.request_failure_count = 0

    def scoreboard(self, league):
        return {"events": []}

    def teams(self, league):
        return {}

    def team_statistics(self, league, team_id):
        if self.down:
            self.request_failure_count += 1
            return {}
        return {"stats": [{"name": "avgPointsFor", "value": self.points}]}


def _stats_service(monkeypatch):
    monkeypatch.setattr(
        recommendation_service, "parse_games_from_scoreboard", lambda raw, lg: [_game()]
    )
    monkeypatch.setattr(
        recommendation_service,
        "rank_games",
        lambda games, predictor: [g.home_team.points_per_game for g in games],
    )
    client, history = StatsClient(), RecordingHistory()
    return (
        RecommendationService(client=client, predictor=object(), history=history),
        client,
        history,
    )


def test_an_espn_outage_is_neither_cached_nor_saved(monkeypatch):
    service, client, history = _stats_service(monkeypatch)
    client.down = True
    service.load_recommendations(["nfl"])
    assert history.saved_snapshots == []

    client.down = False
    assert service.load_recommendations(["nfl"]) == [28.0]
    assert len(history.saved_snapshots) == 2


def test_team_stats_are_fetched_again_after_a_day(monkeypatch):
    service, client, _ = _stats_service(monkeypatch)
    service.cache_ttl_seconds = 0
    assert service.load_recommendations(["nfl"]) == [28.0]

    client.points = 31.0
    assert service.load_recommendations(["nfl"]) == [28.0]
    service._team_stats_cached_at -= recommendation_service.TEAM_STATS_TTL_SECONDS
    assert service.load_recommendations(["nfl"]) == [31.0]


def test_overlapping_requests_share_one_load():
    service, calls = _service_with_loader([["pick"]] * 3, [False] * 3)
    load = service._load_recommendations

    def slow_load(leagues):
        time.sleep(0.1)
        return load(leagues)

    service._load_recommendations = slow_load
    threads = [
        threading.Thread(target=service.load_recommendations, args=(["nfl"],))
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1


def test_refresh_time_only_moves_on_a_real_load():
    service, _ = _service_with_loader([["pick"]] * 2, [False] * 2)
    service.load_recommendations(["nfl"])
    first = service.refreshed_at[("nfl",)]

    service.load_recommendations(["nfl"])  # served from the cache
    assert service.refreshed_at[("nfl",)] is first

    service.cache_ttl_seconds = 0
    service.load_recommendations(["nfl"])
    assert service.refreshed_at[("nfl",)] is not first
