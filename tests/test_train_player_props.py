import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import train_player_props as trainer

from sports_bet_analyzer import features as feat
from sports_bet_analyzer.player_stats import PlayerStatsIndex

KC, BUF = "KANSAS_CITY_CHIEFS_NFL", "BUFFALO_BILLS_NFL"
KICKOFF = datetime(2026, 10, 10, 17, tzinfo=timezone.utc)


def _index():
    appearances, stats = [], []
    for week, receptions in enumerate([2, 4, 6, 8, 10], start=1):
        game_id, date = f"g{week}", f"2026-10-{week * 2:02d}T17:00Z"
        opponent = "buffalobills" if week == 5 else f"team{week}"
        appearances.append(
            {
                "game_id": game_id,
                "game_date": date,
                "athlete_id": "11",
                "player_name": "Travis Kelce",
                "team_key": "kansascitychiefs",
                "opponent_key": opponent,
            }
        )
        stats.append(
            {
                "game_id": game_id,
                "athlete_id": "11",
                "stat_id": "receiving_receptions",
                "value": receptions,
            }
        )
    appearances.append(
        {
            "game_id": "g5",
            "game_date": "2026-10-10T17:00Z",
            "athlete_id": "17",
            "player_name": "Bills Rookie",
            "team_key": "buffalobills",
            "opponent_key": "kansascitychiefs",
        }
    )
    stats.append(
        {
            "game_id": "g5",
            "athlete_id": "17",
            "stat_id": "receiving_receptions",
            "value": 5,
        }
    )
    return PlayerStatsIndex(appearances, stats)


def _row(player, team, stat, line, side, odds, captured, book="draftkings"):
    return {
        "event_id": "e1",
        "player_id": player,
        "player_name": player,
        "team_id": team,
        "opponent_team_id": None,
        "stat_id": stat,
        "period_id": "game",
        "side_id": side,
        "bookmaker_id": book,
        "line": line,
        "odds": odds,
        "starts_at": None,
        "captured_at": captured,
    }


def _both(player, team, stat, line, over, under, captured, book="draftkings"):
    return [
        _row(player, team, stat, line, "over", over, captured, book),
        _row(player, team, stat, line, "under", under, captured, book),
    ]


def test_build_examples_keeps_the_last_pre_kickoff_consensus_and_grades_from_box_scores():
    early, late, live = (
        "2026-10-09T12:00:00+00:00",
        "2026-10-10T12:00:00+00:00",
        "2026-10-10T18:00:00+00:00",
    )
    rows = (
        _both("Travis Kelce", KC, "receiving_receptions", 5.5, -110, -110, early)
        + _both("Travis Kelce", KC, "receiving_receptions", 5.5, -130, 110, late)
        + _both(
            "Travis Kelce",
            KC,
            "receiving_receptions",
            5.5,
            -120,
            100,
            late,
            book="fanduel",
        )
        + _both(
            "Travis Kelce", KC, "receiving_receptions", 5.5, -500, 300, live
        )  # in-game, ignored
        + _both(
            "Travis Kelce", KC, "receiving_receptions", 10.0, -110, -110, late
        )  # push
        + _both(
            "Travis Kelce", KC, "passing_longestCompletion", 0.5, -110, -110, late
        )  # not in box scores
        + [
            _row("Travis Kelce", KC, "receiving_yards", 60.5, "over", -110, late)
        ]  # one-sided
        + _both(
            "Bills Rookie", BUF, "receiving_receptions", 4.5, -110, -110, late
        )  # too little history
        + _both(
            "Ghost Player", KC, "receiving_receptions", 2.5, -110, -110, late
        )  # did not play
    )

    examples = trainer.build_examples(rows, _index())

    assert len(examples) == 1
    example = examples[0]
    dk = (130 / 230) / (130 / 230 + 100 / 210)
    fd = (120 / 220) / (120 / 220 + 0.5)
    assert example["market"] == pytest.approx((dk + fd) / 2)
    assert example["kickoff"] == KICKOFF
    assert example["label"] == 1  # 10 receptions > 5.5
    assert example["features"]["market_logit"] == pytest.approx(
        math.log(example["market"] / (1 - example["market"]))
    )


def test_build_examples_prices_one_sided_lines_from_the_same_capture():
    late = "2026-10-10T12:00:00+00:00"
    rows = (
        _both("Travis Kelce", KC, "receiving_receptions", 5.5, -110, -110, late)
        + [
            _row("Travis Kelce", KC, "receiving_receptions", 8.5, "over", 300, late)
        ]  # "yes" only
        + _both("Bills Rookie", BUF, "receiving_receptions", 4.5, -110, -110, late)
    )

    examples = {
        e["features"]["derived_market"]: e
        for e in trainer.build_examples(rows, _index())
    }

    assert set(examples) == {0.0, 1.0}
    derived = examples[1.0]
    assert derived["derived"] is True
    assert derived["market"] == pytest.approx(
        trainer.market_over_probabilities.__globals__["ladder_over_probability"](
            "receiving_receptions", 5.5, 0.5, 8.5
        )
    )
    assert derived["label"] == 1  # 10 receptions > 8.5


def test_build_examples_skips_events_whose_listed_start_disagrees_with_espn():
    rows = [
        {**row, "starts_at": "2026-10-17T17:00:00Z"}
        for row in _both(
            "Travis Kelce",
            KC,
            "receiving_receptions",
            5.5,
            -110,
            -110,
            "2026-10-10T12:00:00+00:00",
        )
        + _both(
            "Bills Rookie",
            BUF,
            "receiving_receptions",
            4.5,
            -110,
            -110,
            "2026-10-10T12:00:00+00:00",
        )
    ]

    assert trainer.build_examples(rows, _index()) == []


def _example(day, stat_edge, label, market=0.5):
    kickoff = datetime(2026, 9, 1, 17, tzinfo=timezone.utc) + timedelta(days=day)
    features = {
        "market_logit": math.log(market / (1 - market)),
        "stat_edge": stat_edge,
        "trend": 0.0,
        "opponent_factor": 0.0,
        "derived_market": 0.0,
    }
    return {
        "event_id": f"e{day}",
        "kickoff": kickoff,
        "stat_id": "s",
        "features": features,
        "market": market,
        "derived": False,
        "label": label,
    }


def test_time_split_holds_out_the_most_recent_game_days():
    examples = [_example(day, 0.0, 0) for day in range(8) for _ in range(10)]

    train, test = trainer.time_split(examples, test_fraction=0.25)

    assert len(train) == 60 and len(test) == 20
    assert max(e["kickoff"] for e in train) < min(e["kickoff"] for e in test)


def test_evaluate_and_market_gate():
    assert trainer.evaluate([0.5, 0.5], [1, 0]) == pytest.approx(
        {"log_loss": math.log(2), "brier": 0.25}
    )
    market = {"log_loss": 0.69, "brier": 0.25}
    assert trainer.beats_market({"log_loss": 0.68, "brier": 0.249}, market)
    assert not trainer.beats_market({"log_loss": 0.68, "brier": 0.26}, market)
    assert not trainer.beats_market({"log_loss": 0.70, "brier": 0.24}, market)


def _synthetic(signal_in_test):
    """The market is a coin flip; the stat model's edge predicts the outcome (or reverses in the test period)."""
    rng = random.Random(7)
    examples = []
    for day in range(40):
        for _ in range(60):
            edge = rng.uniform(-1.5, 1.5)
            sign = 1 if day < 30 or signal_in_test else -1
            label = int(rng.random() < 1 / (1 + math.exp(-sign * 1.5 * edge)))
            examples.append(_example(day, edge, label))
    return examples


@pytest.mark.parametrize("signal_in_test,written", [(True, True), (False, False)])
def test_main_writes_weights_only_when_the_model_beats_the_market(
    tmp_path, monkeypatch, signal_in_test, written
):
    class Store:
        def player_prop_training_rows(self, league):
            return []

    monkeypatch.setattr(trainer, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(trainer, "HistoryStore", lambda db: Store())
    monkeypatch.setattr(
        trainer.PlayerStatsIndex,
        "from_store",
        classmethod(lambda cls, store, league: None),
    )
    monkeypatch.setattr(
        trainer, "build_examples", lambda rows, index: _synthetic(signal_in_test)
    )
    monkeypatch.setattr(sys, "argv", ["train_player_props.py", "--no-sync"])

    trainer.main()

    path = tmp_path / "player_prop.json"
    assert path.exists() is written
    if written:
        model = json.loads(path.read_text(encoding="utf-8"))
        assert model["offset"] == feat.PLAYER_PROP_OFFSET
        assert model["weights"]["stat_edge"] > 0.5
        assert (
            model["metrics"]["model"]["log_loss"]
            < model["metrics"]["market"]["log_loss"]
        )


def test_main_skips_training_with_too_few_examples(tmp_path, monkeypatch):
    class Store:
        def player_prop_training_rows(self, league):
            return []

    monkeypatch.setattr(trainer, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(trainer, "HistoryStore", lambda db: Store())
    monkeypatch.setattr(
        trainer.PlayerStatsIndex,
        "from_store",
        classmethod(lambda cls, store, league: None),
    )
    monkeypatch.setattr(
        trainer, "build_examples", lambda rows, index: [_example(0, 0.0, 1)] * 999
    )
    monkeypatch.setattr(sys, "argv", ["train_player_props.py", "--no-sync"])

    trainer.main()

    assert not (tmp_path / "player_prop.json").exists()
