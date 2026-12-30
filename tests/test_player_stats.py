import math
from datetime import datetime, timezone

import pytest

from sports_bet_analyzer.player_stats import (
    FINAL_AFTER,
    PlayerStatsIndex,
    implied_mean,
    ladder_over_probability,
    normalize_name,
    over_probability,
    parse_box_score,
    prop_inputs,
    stat_values,
    sync_box_scores,
)


def _summary(completed=True, neutral=False):
    def team(name, categories):
        return {"team": {"displayName": name}, "statistics": categories}

    return {
        "header": {
            "competitions": [
                {
                    "date": "2026-11-29T18:00Z",
                    "neutralSite": neutral,
                    "status": {"type": {"completed": completed}},
                }
            ]
        },
        "boxscore": {
            "players": [
                team(
                    "Kansas City Chiefs",
                    [
                        {
                            "name": "passing",
                            "keys": [
                                "completions/passingAttempts",
                                "passingYards",
                                "passingTouchdowns",
                                "interceptions",
                            ],
                            "athletes": [
                                {
                                    "athlete": {
                                        "id": "15",
                                        "displayName": "Patrick Mahomes",
                                    },
                                    "stats": ["20/38", "238", "2", "1"],
                                }
                            ],
                        },
                        {
                            "name": "rushing",
                            "keys": [
                                "rushingAttempts",
                                "rushingYards",
                                "rushingTouchdowns",
                                "longRushing",
                            ],
                            "athletes": [
                                {
                                    "athlete": {
                                        "id": "15",
                                        "displayName": "Patrick Mahomes",
                                    },
                                    "stats": ["4", "-3", "1", "6"],
                                },
                                {
                                    "athlete": {
                                        "id": "22",
                                        "displayName": "Travis Etienne Jr.",
                                    },
                                    "stats": ["15", "47", "0", "16"],
                                },
                            ],
                        },
                        {
                            "name": "receiving",
                            "keys": [
                                "receptions",
                                "receivingYards",
                                "receivingTouchdowns",
                                "longReception",
                            ],
                            "athletes": [
                                {
                                    "athlete": {
                                        "id": "22",
                                        "displayName": "Travis Etienne Jr.",
                                    },
                                    "stats": ["3", "21", "1", "12"],
                                }
                            ],
                        },
                    ],
                ),
                team(
                    "Buffalo Bills",
                    [
                        {
                            "name": "defensive",
                            "keys": [
                                "totalTackles",
                                "soloTackles",
                                "sacks",
                                "defensiveTouchdowns",
                            ],
                            "athletes": [
                                {
                                    "athlete": {
                                        "id": "90",
                                        "displayName": "Von Miller",
                                    },
                                    "stats": ["6", "4", "1.5", "0"],
                                }
                            ],
                        }
                    ],
                ),
            ]
        },
    }


def test_normalize_name_ignores_punctuation_accents_and_suffixes():
    assert normalize_name("Travis Etienne Jr.") == normalize_name("Travis Etienne")
    assert normalize_name("Ja'Marr Chase") == "jamarrchase"
    assert normalize_name("A.J. Brown") == normalize_name("AJ Brown")
    assert normalize_name("Amon-Ra St. Brown") == "amonrastbrown"
    assert normalize_name("José Núñez") == "josenunez"


def test_stat_values_combines_and_splits_box_score_lines():
    values = stat_values(
        {
            "rushing": {"rushingYards": 47.0, "rushingTouchdowns": 1.0},
            "receiving": {"receivingYards": 21.0, "receivingTouchdowns": 1.0},
            "defensive": {"totalTackles": 6.0, "soloTackles": 4.0},
        }
    )
    assert values["rushing+receiving_yards"] == 68.0
    assert values["touchdowns"] == 2.0
    assert values["defense_assistedTackles"] == 2.0
    assert "passing_yards" not in values


def test_parse_box_score_reads_players_teams_and_compound_stats():
    box = parse_box_score(_summary(neutral=True))

    assert box["neutral_site"] is True
    assert box["game_date"] == "2026-11-29T18:00Z"
    appearances = {a["athlete_id"]: a for a in box["appearances"]}
    assert appearances["15"]["team_key"] == "kansascitychiefs"
    assert appearances["90"]["opponent_key"] == "kansascitychiefs"
    stats = {(s["athlete_id"], s["stat_id"]): s["value"] for s in box["stats"]}
    assert stats[("15", "passing_completions")] == 20
    assert stats[("15", "passing_attempts")] == 38
    assert stats[("15", "passing+rushing_yards")] == 235
    assert stats[("15", "touchdowns")] == 1  # passing touchdowns are not his own
    assert stats[("90", "defense_sacks")] == 1.5


def test_college_box_scores_estimate_plays_from_rushes_and_pass_attempts():
    summary = _summary()
    summary["boxscore"]["teams"] = [
        {
            "team": {"id": "333", "displayName": "Alabama Crimson Tide"},
            "statistics": [
                {"name": "totalYards", "displayValue": "505"},
                {"name": "rushingAttempts", "displayValue": "40"},
                {"name": "completionAttempts", "displayValue": "30/36"},
            ],
        }
    ]

    team = parse_box_score(summary)["teams"][0]

    assert team["plays"] == 76.0
    assert team["total_yards"] == 505.0


def test_parse_box_score_requires_a_final_game():
    assert parse_box_score(_summary(completed=False)) is None
    assert parse_box_score({}) is None


def test_poisson_over_probability_matches_closed_form():
    assert over_probability("receiving_receptions", 1.0, None, 0.5) == pytest.approx(
        1 - math.exp(-1)
    )
    expected = 1 - sum(math.exp(-4.2) * 4.2**k / math.factorial(k) for k in range(5))
    assert over_probability("receiving_receptions", 4.2, None, 4.5) == pytest.approx(
        expected
    )
    # A whole-number line pushes at the line, so "over" needs strictly more.
    assert over_probability("touchdowns", 0.5, None, 1.0) == pytest.approx(
        1 - math.exp(-0.5) * (1 + 0.5)
    )


def test_gamma_over_probability_matches_exponential_when_cv_is_one():
    assert over_probability("receiving_yards", 50.0, 1.0, 30.5) == pytest.approx(
        math.exp(-30.5 / 50)
    )
    assert over_probability("receiving_yards", 50.0, 1.0, 90.5) == pytest.approx(
        math.exp(-90.5 / 50)
    )


def test_gamma_over_probability_tightens_with_lower_dispersion():
    wide = over_probability("passing_yards", 250.0, 0.6, 300.5)
    narrow = over_probability("passing_yards", 250.0, 0.2, 300.5)
    assert narrow < wide < 0.5
    assert over_probability("passing_yards", 250.0, 0.2, 200.5) > 0.8


def _appearance(game_id, date, athlete_id, name, team, opponent):
    return {
        "game_id": game_id,
        "game_date": date,
        "athlete_id": athlete_id,
        "player_name": name,
        "team_key": team,
        "opponent_key": opponent,
    }


def _index():
    appearances, stats = [], []
    receptions = [2, 4, 6, 8, 10]
    for week, value in enumerate(receptions, start=1):
        game_id = f"g{week}"
        date = f"2026-10-{week * 2:02d}T17:00Z"
        opponent = "buffalobills" if week == 5 else f"team{week}"
        appearances.append(
            _appearance(
                game_id, date, "11", "Travis Kelce", "kansascitychiefs", opponent
            )
        )
        stats.append(
            {
                "game_id": game_id,
                "athlete_id": "11",
                "stat_id": "receiving_receptions",
                "value": value,
            }
        )
        # Every opponent's own receiver, so teams have "allowed" totals to compare.
        appearances.append(
            _appearance(
                game_id, date, f"o{week}", f"Other {week}", opponent, "kansascitychiefs"
            )
        )
        stats.append(
            {
                "game_id": game_id,
                "athlete_id": f"o{week}",
                "stat_id": "receiving_receptions",
                "value": 5,
            }
        )
    # A game Kelce missed (no appearance) does not count as a zero.
    appearances.append(
        _appearance("g6", "2026-10-14T17:00Z", "o6", "Other 6", "team6", "buffalobills")
    )
    return PlayerStatsIndex(appearances, stats)


def test_profile_only_uses_games_before_the_cutoff():
    index = _index()
    before_week4 = datetime(2026, 10, 8, 12, tzinfo=timezone.utc)

    profile = index.profile("Travis Kelce", "receiving_receptions", before_week4)

    assert profile["games"] == 3
    assert profile["season_avg"] == pytest.approx(4.0)
    assert profile["last3_avg"] == pytest.approx(4.0)
    assert (
        index.profile(
            "Travis Kelce",
            "receiving_receptions",
            datetime(2026, 10, 5, tzinfo=timezone.utc),
        )
        is None
    )


def test_profile_uses_recent_form_and_zero_for_missing_stat_lines():
    index = _index()
    late = datetime(2026, 12, 1, tzinfo=timezone.utc)

    profile = index.profile("Travis Kelce", "receiving_receptions", late)
    assert profile["season_avg"] == pytest.approx(6.0)
    assert profile["last3_avg"] == pytest.approx(8.0)
    # He appeared every week but never threw a pass: that is zero, not missing.
    assert index.profile("Travis Kelce", "passing_yards", late)["season_avg"] == 0.0


def test_actual_value_and_event_matching():
    index = _index()
    capture = datetime(2026, 10, 9, tzinfo=timezone.utc)

    game_id, kickoff = index.game_for_event(
        frozenset({"kansascitychiefs", "buffalobills"}), capture
    )

    assert game_id == "g5"
    assert kickoff == datetime(2026, 10, 10, 17, tzinfo=timezone.utc)
    assert index.actual_value("g5", "Travis Kelce", "receiving_receptions") == 10
    assert index.actual_value("g5", "Travis Kelce", "receiving_yards") == 0.0
    assert index.actual_value("g5", "Somebody Else", "receiving_receptions") is None
    assert (
        index.game_for_event(frozenset({"kansascitychiefs", "buffalobills"}), kickoff)
        is None
    )


def test_prop_inputs_projects_from_history_as_of_kickoff():
    index = _index()
    kickoff = datetime(2026, 10, 10, 17, tzinfo=timezone.utc)

    inputs = prop_inputs(
        index,
        "Travis Kelce",
        "KANSAS_CITY_CHIEFS_NFL",
        "BUFFALO_BILLS_NFL",
        "receiving_receptions",
        5.5,
        kickoff,
    )

    assert inputs["season_avg"] == pytest.approx(5.0)
    assert inputs["last3_avg"] == pytest.approx(6.0)
    projection = 0.75 * 5.0 + 0.25 * 6.0
    assert inputs["stat_over_probability"] == pytest.approx(
        over_probability("receiving_receptions", projection, None, 5.5)
    )
    assert (
        prop_inputs(
            index,
            "Travis Kelce",
            None,
            None,
            "passing_longestCompletion",
            30.5,
            kickoff,
        )
        is None
    )


class FakeStore:
    def __init__(self):
        self.saved = {}
        self.participation = {}
        self.cutoff = None

    def synced_box_score_game_ids(self, league, with_participation=False):
        return (
            {"done", "done-with-rosters"}
            if with_participation is False
            else {"done-with-rosters"}
        )

    def games_for_box_scores(self, league, started_before):
        self.cutoff = started_before
        return [
            {"game_id": g, "completed": g != "stuck"}
            for g in ("done", "done-with-rosters", "new", "stuck")
        ]

    def save_box_score(self, league, game_id, box_score, participation=False):
        self.saved[game_id] = box_score
        self.participation[game_id] = participation


class FakeESPN:
    def __init__(self, unfinished=(), roster_fails=False):
        self.requested = []
        self.unfinished = set(unfinished)
        self.roster_fails = roster_fails
        self.athlete_lookups = []

    def summary(self, league, game_id):
        self.requested.append(game_id)
        summary = _summary(completed=game_id not in self.unfinished)
        summary["header"]["competitions"][0]["competitors"] = [
            {"id": "12", "homeAway": "home", "score": "27", "team": {"id": "12"}},
            {"id": "2", "homeAway": "away", "score": "20", "team": {"id": "2"}},
        ]
        summary["boxscore"]["teams"] = [
            {
                "team": {"id": "12", "displayName": "Kansas City Chiefs"},
                "statistics": [
                    {"name": "totalYards", "displayValue": "401"},
                    {"name": "totalOffensivePlays", "displayValue": "64"},
                    {"name": "turnovers", "displayValue": "1"},
                ],
            },
            {
                "team": {"id": "2", "displayName": "Buffalo Bills"},
                "statistics": [
                    {"name": "totalYards", "displayValue": "330"},
                    {"name": "totalOffensivePlays", "displayValue": "60"},
                    {"name": "turnovers", "displayValue": "2"},
                ],
            },
        ]
        return summary

    def game_roster(self, league, event_id, team_id):
        if self.roster_fails:
            return {}
        if team_id == "12":
            return {
                "entries": [
                    {"playerId": 15, "didNotPlay": False},  # in the box score already
                    {"playerId": 87, "didNotPlay": False},  # played, no stats
                    {"playerId": 99, "didNotPlay": True},  # inactive
                    {
                        "playerId": 55,
                        "didNotPlay": False,
                    },  # played, only findable by athlete lookup
                ]
            }
        return {"entries": []}

    def team_roster(self, league, team_id):
        return {
            "athletes": [
                {
                    "position": "offense",
                    "items": [{"id": "87", "fullName": "Noah Gray"}],
                }
            ]
        }

    def athlete(self, league, athlete_id):
        self.athlete_lookups.append(athlete_id)
        return {"fullName": "Practice Squad Callup"} if athlete_id == "55" else {}


def test_sync_box_scores_adds_rosters_and_repairs_games_never_marked_final():
    store, espn = FakeStore(), FakeESPN()
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)

    assert sync_box_scores(espn, store, "nfl", now=now) == 3

    assert store.cutoff == now - FINAL_AFTER
    assert espn.requested == ["done", "new", "stuck"]  # "done" lacked roster data
    assert all(store.participation.values())
    names = {a["player_name"] for a in store.saved["new"]["appearances"]}
    assert {"Noah Gray", "Practice Squad Callup", "Patrick Mahomes"} <= names
    assert espn.athlete_lookups == ["55"]
    teams = {t["team_id"]: t for t in store.saved["new"]["teams"]}
    assert teams["12"] == {
        "team_id": "12",
        "team_key": "kansascitychiefs",
        "home_away": "home",
        "points": 27.0,
        "total_yards": 401.0,
        "plays": 64.0,
        "turnovers": 1.0,
        "opponent_key": "buffalobills",
    }


def test_sync_box_scores_without_rosters_or_final_scores():
    store = FakeStore()

    espn = FakeESPN(unfinished={"stuck"}, roster_fails=True)
    assert (
        sync_box_scores(
            espn, store, "nfl", now=datetime(2026, 12, 1, tzinfo=timezone.utc)
        )
        == 2
    )
    assert set(store.saved) == {"done", "new"}
    assert not any(store.participation.values())  # retried for rosters next time

    store, espn = FakeStore(), FakeESPN()
    sync_box_scores(espn, store, "nfl", participation=False)
    assert espn.requested == ["new", "stuck"]


def test_played_without_stats_grades_as_zero_and_inactive_stays_void():
    box = parse_box_score(_summary())
    box["appearances"].append(
        {
            "athlete_id": "87",
            "player_name": "Noah Gray",
            "team_key": "kansascitychiefs",
            "opponent_key": "buffalobills",
        }
    )
    index = PlayerStatsIndex(
        [
            {**a, "game_id": "g1", "game_date": box["game_date"]}
            for a in box["appearances"]
        ],
        [{**s, "game_id": "g1"} for s in box["stats"]],
    )

    assert index.actual_value("g1", "Noah Gray", "receiving_receptions") == 0.0
    assert index.actual_value("g1", "Inactive Player", "receiving_receptions") is None


def test_implied_mean_inverts_the_distribution():
    mean = implied_mean("receiving_receptions", 4.5, 0.55)
    assert over_probability("receiving_receptions", mean, None, 4.5) == pytest.approx(
        0.55, abs=1e-6
    )
    yards = implied_mean("receiving_yards", 55.5, 0.5)
    assert over_probability("receiving_yards", yards, 0.75, 55.5) == pytest.approx(
        0.5, abs=1e-6
    )


def test_ladder_prices_two_plus_touchdowns_from_the_anytime_price():
    anytime = 0.30  # no-vig P(at least one touchdown)
    rate = -math.log(1 - anytime)

    two_plus = ladder_over_probability("touchdowns", 0.5, anytime, 1.5)

    assert two_plus == pytest.approx(1 - math.exp(-rate) * (1 + rate), abs=1e-6)
    assert ladder_over_probability("passing_longestCompletion", 30.5, 0.5, 35.5) is None


def test_opponent_factor_is_neutral_when_a_short_name_fits_several_teams():
    kickoff = datetime(2026, 10, 10, 18, tzinfo=timezone.utc)

    def index(*defenses):
        appearances, stats = [], []
        for team, yards in (*defenses, ("baylorbears", 100.0)):
            for week in range(2):
                game_id = f"{team}-{week}"
                appearances.append(
                    {
                        "game_id": game_id,
                        "athlete_id": "1",
                        "player_name": "Runner",
                        "game_date": f"2026-09-{10 + 7 * week}T18:00Z",
                        "team_key": "offense",
                        "opponent_key": team,
                    }
                )
                stats.append(
                    {
                        "game_id": game_id,
                        "athlete_id": "1",
                        "stat_id": "rushing_yards",
                        "value": yards,
                    }
                )
        return PlayerStatsIndex(appearances, stats)

    def factor(idx, opponent):
        return idx.profile("Runner", "rushing_yards", kickoff, opponent_key=opponent)[
            "opponent_factor"
        ]

    both = index(("iowastatecyclones", 200.0), ("iowahawkeyes", 60.0))
    assert factor(both, "iowa") == 0.0
    assert factor(both, "iowastate") > 0
    assert factor(index(("iowahawkeyes", 60.0)), "iowa") < 0
