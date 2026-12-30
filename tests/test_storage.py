import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from sports_bet_analyzer.models import Game, OddsLine, TeamStats
from sports_bet_analyzer.storage import HistoryStore

ALL_TIME = (
    datetime(1970, 1, 1, tzinfo=timezone.utc),
    datetime(9999, 1, 1, tzinfo=timezone.utc),
)


def _stored_game(store):
    return store.games_for_box_scores("nfl", ALL_TIME[1])[0]


def test_existing_snapshots_are_migrated_as_legacy(tmp_path):
    db_path = tmp_path / "history.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE team_stat_snapshots (
                league TEXT NOT NULL,
                team_id TEXT NOT NULL,
                as_of_week INTEGER NOT NULL,
                points_per_game REAL,
                points_allowed_per_game REAL,
                yards_per_play REAL,
                yards_allowed_per_play REAL,
                turnover_margin REAL,
                win_pct REAL,
                fpi REAL,
                PRIMARY KEY (league, team_id, as_of_week)
            )
            """
        )
        conn.execute(
            "INSERT INTO team_stat_snapshots (league, team_id, as_of_week) VALUES (?, ?, ?)",
            ("nfl", "team-1", 1),
        )
        conn.commit()

    store = HistoryStore(str(db_path))

    snapshot = store.team_stat_snapshot("nfl", "team-1", *ALL_TIME)
    assert snapshot["source"] == "legacy"
    assert snapshot["captured_at"] == "1970-01-01 00:00:00"
    assert store.team_stat_snapshot("nfl", "team-1", *ALL_TIME, source="live") is None


def test_live_snapshot_is_available_to_training_queries(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    team = TeamStats(team_id="team-1", name="Team One")

    store.save_team_stat_snapshot("nfl", team, 1, source="live")

    snapshot = store.team_stat_snapshot("nfl", "team-1", *ALL_TIME, source="live")
    assert snapshot is not None
    assert snapshot["source"] == "live"
    assert snapshot["captured_at"]


def test_snapshot_is_not_overwritten_within_three_days(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    original = TeamStats(team_id="team-1", name="Team One", points_per_game=20.0)
    refreshed = TeamStats(team_id="team-1", name="Team One", points_per_game=30.0)

    store.save_team_stat_snapshot("nfl", original, 1, source="live")
    first = store.team_stat_snapshot("nfl", "team-1", *ALL_TIME, source="live")
    store.save_team_stat_snapshot("nfl", refreshed, 1, source="live")
    second = store.team_stat_snapshot("nfl", "team-1", *ALL_TIME, source="live")

    assert first["points_per_game"] == 20.0
    assert second["points_per_game"] == 20.0
    assert second["captured_at"] == first["captured_at"]


def test_old_databases_gain_the_new_columns(tmp_path):
    db_path = tmp_path / "history.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, league TEXT NOT NULL, week INTEGER, date TEXT,"
            " home_team_id TEXT, away_team_id TEXT, home_score INTEGER, away_score INTEGER,"
            " home_spread REAL, over_under REAL, completed INTEGER NOT NULL DEFAULT 0)"
        )
        conn.commit()

    HistoryStore(str(db_path))

    with closing(sqlite3.connect(db_path)) as conn:
        game_columns = {row[1] for row in conn.execute("PRAGMA table_info(games)")}
        assert {
            "neutral_site",
            "home_spread_odds",
            "away_spread_odds",
            "closing_odds_synced",
        } <= game_columns
        prop_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(player_prop_snapshots)")
        }
    assert {"starts_at", "opponent_team_id", "fair_line"} <= prop_columns


def test_games_record_neutral_sites(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    game = Game(
        game_id="g1",
        league="nfl",
        date="2026-11-01T14:30Z",
        home_team=TeamStats(team_id="1", name="Home"),
        away_team=TeamStats(team_id="2", name="Away"),
        completed=True,
        home_score=20,
        away_score=17,
        neutral_site=True,
    )

    store.save_game_result(game)

    assert _stored_game(store)["neutral_site"] == 1


def _priced_game(odds, completed=False):
    return Game(
        game_id="g1",
        league="nfl",
        date="2026-11-01T14:30Z",
        home_team=TeamStats(team_id="1", name="Home"),
        away_team=TeamStats(team_id="2", name="Away"),
        odds=odds,
        completed=completed,
        home_score=20 if completed else None,
        away_score=17 if completed else None,
    )


def _spread_row(store):
    with closing(sqlite3.connect(store.db_path)) as conn:
        return conn.execute(
            "SELECT home_spread, home_spread_odds, away_spread_odds, closing_odds_synced FROM games"
        ).fetchone()


def test_spread_prices_are_stored_with_the_line_they_were_quoted_at(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))

    store.save_game_result(
        _priced_game(
            OddsLine(
                "DK", home_spread=-3.0, home_spread_odds=-115, away_spread_odds=-105
            )
        )
    )
    assert _spread_row(store) == (-3.0, -115, -105, 0)

    # A new line replaces the prices too, even if it came without any.
    store.save_game_result(_priced_game(OddsLine("DK", home_spread=-3.5)))
    assert _spread_row(store) == (-3.5, None, None, 0)

    # A finished game the scoreboard reports without odds keeps the last line and prices.
    store.save_game_result(
        _priced_game(
            OddsLine(
                "DK", home_spread=-4.0, home_spread_odds=-110, away_spread_odds=-110
            )
        )
    )
    store.save_game_result(_priced_game(None, completed=True))
    assert _spread_row(store) == (-4.0, -110, -110, 0)
    assert store.team_game_history("nfl")[0]["home_spread_odds"] == -110


def test_closing_odds_replace_the_line_and_are_not_overwritten(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    store.save_game_result(
        _priced_game(OddsLine("DK", home_spread=-3.0), completed=True)
    )
    assert store.games_missing_closing_odds("nfl") == ["g1"]

    store.save_closing_odds(
        "g1",
        OddsLine("DK", home_spread=-2.5, home_spread_odds=-112, away_spread_odds=-108),
    )

    assert _spread_row(store) == (-2.5, -112, -108, 1)
    assert store.games_missing_closing_odds("nfl") == []
    store.save_game_result(
        _priced_game(
            OddsLine("DK", home_spread=-7.0, home_spread_odds=-110), completed=True
        )
    )
    assert _spread_row(store) == (-2.5, -112, -108, 1)


def test_games_without_closing_odds_keep_their_line_and_are_not_refetched(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    store.save_game_result(
        _priced_game(OddsLine("DK", home_spread=-3.0), completed=True)
    )

    store.save_closing_odds("g1", None)

    assert _spread_row(store) == (-3.0, None, None, 1)
    assert store.games_missing_closing_odds("nfl") == []


def test_box_scores_round_trip_and_mark_games_synced(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    store.save_game_result(
        Game(
            game_id="g1",
            league="nfl",
            date="d",
            home_team=TeamStats(team_id="1", name="H"),
            away_team=TeamStats(team_id="2", name="A"),
            completed=True,
        )
    )
    box_score = {
        "game_date": "2026-11-01T18:00Z",
        "neutral_site": True,
        "appearances": [
            {
                "athlete_id": "11",
                "player_name": "Travis Kelce",
                "team_key": "kansascitychiefs",
                "opponent_key": "buffalobills",
            }
        ],
        "stats": [
            {"athlete_id": "11", "stat_id": "receiving_receptions", "value": 7.0}
        ],
    }

    store.save_box_score("nfl", "g1", box_score)

    appearances, stats = store.player_game_history("nfl")
    assert appearances[0]["player_name"] == "Travis Kelce"
    assert stats == [
        {
            "game_id": "g1",
            "athlete_id": "11",
            "stat_id": "receiving_receptions",
            "value": 7.0,
        }
    ]
    assert store.synced_box_score_game_ids("nfl") == {"g1"}
    assert _stored_game(store)["neutral_site"] == 1
    assert store.player_game_history("college-football") == ([], [])


def test_box_score_marks_stuck_games_final_and_stores_team_totals(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    store.save_game_result(
        Game(
            game_id="g1",
            league="nfl",
            date="2026-11-30T01:20Z",
            home_team=TeamStats(team_id="5", name="H"),
            away_team=TeamStats(team_id="13", name="A"),
            completed=False,
        )
    )
    store.save_game_result(
        Game(
            game_id="g2",
            league="nfl",
            date="2026-12-20T18:00Z",
            home_team=TeamStats(team_id="1", name="H"),
            away_team=TeamStats(team_id="2", name="A"),
            completed=False,
        )
    )

    stale = store.games_for_box_scores(
        "nfl", datetime(2026, 12, 1, tzinfo=timezone.utc)
    )
    assert [g["game_id"] for g in stale] == ["g1"]

    store.save_box_score(
        "nfl",
        "g1",
        {
            "game_date": "2026-11-30T01:20Z",
            "neutral_site": False,
            "appearances": [],
            "stats": [],
            "teams": [
                {
                    "team_id": "5",
                    "home_away": "home",
                    "points": 24.0,
                    "total_yards": 350.0,
                    "plays": 61.0,
                    "turnovers": 1.0,
                },
                {
                    "team_id": "13",
                    "home_away": "away",
                    "points": 10.0,
                    "total_yards": 280.0,
                    "plays": 58.0,
                    "turnovers": 3.0,
                },
            ],
        },
        participation=True,
    )

    history = store.team_game_history("nfl")
    assert len(history) == 1
    assert (history[0]["home_score"], history[0]["away_score"]) == (24, 10)
    assert (
        history[0]["home_yards"],
        history[0]["away_plays"],
        history[0]["away_turnovers"],
    ) == (350.0, 58.0, 3.0)
    assert store.synced_box_score_game_ids("nfl", with_participation=True) == {"g1"}


def test_last_prop_capture(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    assert store.last_prop_capture("nfl") is None
    base = {
        "event_id": "e1",
        "league": "nfl",
        "odd_id": "o1",
        "player_id": "p",
        "player_name": "P",
        "team_id": None,
        "stat_id": "s",
        "period_id": "game",
        "side_id": "over",
        "bookmaker_id": "b",
        "line": 1.5,
        "odds": -110,
        "fair_odds": None,
    }
    store.save_player_prop_snapshots(
        [
            {**base, "captured_at": "2026-12-01T12:00:00+00:00"},
            {**base, "captured_at": "2026-12-02T12:00:00+00:00"},
        ]
    )
    assert store.last_prop_capture("nfl") == "2026-12-02T12:00:00+00:00"


def test_prop_snapshots_keep_kickoff_and_opponent_for_training(tmp_path):
    store = HistoryStore(str(tmp_path / "history.db"))
    quote = {
        "event_id": "e1",
        "league": "nfl",
        "odd_id": "o1",
        "player_id": "p1",
        "player_name": "P",
        "team_id": "KANSAS_CITY_CHIEFS_NFL",
        "opponent_team_id": "BUFFALO_BILLS_NFL",
        "stat_id": "receiving_yards",
        "period_id": "game",
        "side_id": "over",
        "bookmaker_id": "draftkings",
        "line": 60.5,
        "odds": -110,
        "fair_odds": -105,
        "fair_line": 60.5,
        "starts_at": "2026-11-01T18:00:00Z",
        "captured_at": "2026-11-01T12:00:00+00:00",
    }

    store.save_player_prop_snapshots(
        [quote, {**quote, "odd_id": "o2", "period_id": "1q"}]
    )

    rows = store.player_prop_training_rows("nfl")
    assert len(rows) == 1
    assert rows[0]["starts_at"] == "2026-11-01T18:00:00Z"
    assert rows[0]["opponent_team_id"] == "BUFFALO_BILLS_NFL"


def test_snapshot_can_be_overwritten_after_three_days(tmp_path):
    db_path = str(tmp_path / "history.db")
    store = HistoryStore(db_path)
    original = TeamStats(team_id="team-1", name="Team One", points_per_game=20.0)
    refreshed = TeamStats(team_id="team-1", name="Team One", points_per_game=30.0)

    store.save_team_stat_snapshot("nfl", original, 1, source="live")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "UPDATE team_stat_snapshots SET captured_at = datetime('now', '-4 days')"
        )
        conn.commit()

    store.save_team_stat_snapshot("nfl", refreshed, 1, source="live")

    snapshot = store.team_stat_snapshot("nfl", "team-1", *ALL_TIME, source="live")
    assert snapshot["points_per_game"] == 30.0
    assert snapshot["captured_at"] != "1970-01-01 00:00:00"


def test_snapshot_lookup_uses_capture_time_not_week_number(tmp_path):
    # ESPN restarts at week 1 for bowl season, so a December snapshot can carry week 1.
    db_path = tmp_path / "history.db"
    store = HistoryStore(str(db_path))
    for week, fpi, captured_at in (
        (9, 1.0, "2025-11-01 12:00:00"),
        (3, 5.0, "2026-09-15 12:00:00"),
        (1, 20.0, "2026-12-18 00:05:00"),
    ):
        store.save_team_stat_snapshot(
            "nfl", TeamStats("team-1", "Team One", fpi=fpi), week, source="live"
        )
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                "UPDATE team_stat_snapshots SET captured_at = ? WHERE as_of_week = ?",
                (captured_at, week),
            )
            conn.commit()

    season = datetime(2026, 8, 1, tzinfo=timezone.utc)

    def lookup(*moment):
        return store.team_stat_snapshot(
            "nfl", "team-1", season, datetime(*moment, tzinfo=timezone.utc)
        )

    assert lookup(2026, 9, 10) is None  # only last season's rating exists
    assert lookup(2026, 9, 20)["fpi"] == 5.0
    assert lookup(2026, 12, 20)["fpi"] == 20.0
