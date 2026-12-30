import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import capture_props

NOW = datetime(2026, 12, 13, 17, 30, tzinfo=timezone.utc)


def test_captures_once_per_kickoff_window():
    kickoff = NOW + timedelta(minutes=30)

    assert capture_props.capture_reason(
        [kickoff], NOW - timedelta(hours=3), NOW
    ).startswith("kickoff at")
    # Already captured for this slot ten minutes ago.
    assert (
        capture_props.capture_reason([kickoff], NOW - timedelta(minutes=10), NOW)
        is None
    )


def test_daily_baseline_when_games_are_days_away():
    later = NOW + timedelta(days=2)

    assert capture_props.capture_reason([later], None, NOW) == "daily baseline"
    assert (
        capture_props.capture_reason([later], NOW - timedelta(hours=21), NOW)
        == "daily baseline"
    )
    assert capture_props.capture_reason([later], NOW - timedelta(hours=5), NOW) is None


def test_games_after_the_current_week_wait_until_their_prices_can_be_loaded():
    # Props are loaded up to Wednesday 08:00 UTC; ESPN shows the next week hours earlier.
    thursday_game = datetime(2027, 1, 1, 1, 15, tzinfo=timezone.utc)
    week_end = datetime(2026, 12, 30, 8, tzinfo=timezone.utc)

    before = week_end - timedelta(minutes=1)
    assert capture_props.capture_reason([thursday_game], None, before) is None
    assert (
        capture_props.capture_reason([thursday_game], None, week_end)
        == "daily baseline"
    )


def test_no_capture_without_upcoming_games():
    assert capture_props.capture_reason([], None, NOW) is None
    assert (
        capture_props.capture_reason(
            [NOW - timedelta(hours=1), NOW + timedelta(days=10)], None, NOW
        )
        is None
    )


class FakeESPN:
    def __init__(self, kickoff):
        self.kickoff = kickoff

    def scoreboard(self, league):
        def competitor(home_away, team_id):
            return {
                "homeAway": home_away,
                "team": {"id": team_id, "displayName": team_id},
                "score": "0",
            }

        return {
            "events": [
                {
                    "id": "401",
                    "date": self.kickoff,
                    "competitions": [
                        {
                            "competitors": [
                                competitor("home", "1"),
                                competitor("away", "2"),
                            ],
                            "status": {"type": {"completed": False}},
                        }
                    ],
                }
            ]
        }


class FakeStore:
    def __init__(self, last=None):
        self.last = last
        self.games = []

    def save_game_result(self, game):
        self.games.append(game.game_id)

    def last_prop_capture(self, league):
        return self.last


class FakePropService:
    def __init__(self):
        self.loaded = []

    def load_player_props(self, league):
        self.loaded.append(league)
        return [{}, {}]


def test_run_captures_only_when_the_schedule_calls_for_it():
    soon = (NOW + timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%MZ")
    store, props = FakeStore(last="2026-12-13T09:00:00+00:00"), FakePropService()

    decisions = capture_props.run(["nfl"], store, FakeESPN(soon), props, now=NOW)

    assert decisions["nfl"].startswith("kickoff at")
    assert props.loaded == ["nfl"]
    assert store.games == [
        "401"
    ]  # the schedule is saved so box-score sync sees the game


def test_run_dry_run_and_quiet_days_do_not_call_sportsgameodds():
    soon = (NOW + timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%MZ")
    props = FakePropService()

    capture_props.run(
        ["nfl"], FakeStore(), FakeESPN(soon), props, now=NOW, dry_run=True
    )
    capture_props.run(
        ["nfl"], FakeStore(last=NOW.isoformat()), FakeESPN(soon), props, now=NOW
    )

    assert props.loaded == []
