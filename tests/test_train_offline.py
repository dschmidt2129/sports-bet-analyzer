import json
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tools import train_offline


def _synthetic_spread(
    signal_in_test, days=40, per_day=8, seed=3, cold_start=None, market=None
):
    """ppg_diff predicts covering in the training period; in the test period it holds or reverses.

    cold_start: None (no estimate), "truth" (the real cover probability) or "overconfident"
    (the training-period relationship, far too sure of itself).
    market: None (no prices) or "truth" (prices that know the real cover probability).
    """
    rng = np.random.default_rng(seed)
    start = datetime(2026, 9, 1, 17, tzinfo=timezone.utc)
    rows, labels, kickoffs, estimates, prices = [], [], [], [], []
    for day in range(days):
        for _ in range(per_day):
            x = np.zeros(len(train_offline.feat.SPREAD_FEATURES))
            x[0] = rng.uniform(-2, 2)
            x[-1] = 1.0  # home_field
            sign = 1 if day < days * 0.75 or signal_in_test else -1
            truth = 1 / (1 + np.exp(-sign * 1.5 * x[0]))
            rows.append(x)
            labels.append(float(rng.random() < truth))
            kickoffs.append(start + timedelta(days=day))
            estimates.append(
                np.nan
                if cold_start is None
                else truth
                if cold_start == "truth"
                else 1 / (1 + np.exp(-5 * x[0]))
            )
            prices.append(np.nan if market is None else truth)
    return train_offline.SpreadDataset(
        np.array(rows),
        np.array(labels),
        kickoffs,
        np.array(estimates),
        np.array(prices),
    )


def _run(
    monkeypatch,
    tmp_path,
    league,
    signal_in_test,
    extra_args=(),
    cold_start=None,
    market=None,
):
    monkeypatch.setattr(train_offline, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(train_offline, "HistoryStore", lambda db: None)
    monkeypatch.setattr(
        train_offline,
        "build_spread_dataset",
        lambda store, lg: _synthetic_spread(
            signal_in_test, cold_start=cold_start, market=market
        ),
    )
    monkeypatch.setattr(
        sys, "argv", ["train_offline.py", "--league", league, "--no-sync", *extra_args]
    )
    train_offline.main()
    return json.loads((tmp_path / "spread.json").read_text(encoding="utf-8"))


def test_training_writes_a_league_that_beats_the_market_when_there_is_no_cold_start(
    tmp_path, monkeypatch
):
    nfl_model = {"bias": 1.0, "weights": {"ppg_diff": 0.1}}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": nfl_model}}), encoding="utf-8"
    )

    models = _run(monkeypatch, tmp_path, "college-football", signal_in_test=True)

    assert models["leagues"]["nfl"] == nfl_model  # other leagues untouched
    college = models["leagues"]["college-football"]
    assert college["weights"]["ppg_diff"] > 0.5
    assert (
        college["metrics"]["model"]["log_loss"]
        < college["metrics"]["market"]["log_loss"]
    )
    assert college["metrics"]["market"]["log_loss"] == pytest.approx(np.log(2))
    # Without a cold-start estimate the app makes no spread pick, so the baseline is the market.
    assert college["metrics"]["cold_start"] == college["metrics"]["market"]
    assert college["metrics"]["test_samples"] == 80
    assert college["metrics"]["test_samples_with_prices"] == 0


def test_a_model_that_loses_to_the_market_is_kept_when_cold_start_is_worse(
    tmp_path, monkeypatch
):
    # A fixed penalty keeps the model only mildly wrong once the signal reverses.
    models = _run(
        monkeypatch,
        tmp_path,
        "nfl",
        signal_in_test=False,
        cold_start="overconfident",
        extra_args=("--l2", "1"),
    )

    metrics = models["leagues"]["nfl"]["metrics"]
    assert metrics["model"]["log_loss"] > metrics["market"]["log_loss"]
    assert metrics["model"]["log_loss"] < metrics["cold_start"]["log_loss"]


def test_a_model_that_loses_to_cold_start_is_removed(tmp_path, monkeypatch):
    nfl_model = {"bias": 1.0, "weights": {"ppg_diff": 0.1}}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": nfl_model}}), encoding="utf-8"
    )

    models = _run(
        monkeypatch, tmp_path, "nfl", signal_in_test=False, cold_start="truth"
    )

    assert models == {"leagues": {}}


def test_as_recommended_blends_like_the_recommender():
    blended = train_offline.as_recommended([0.9, np.nan, 0.2], [0.5, 0.55, 0.6])

    assert blended == pytest.approx(
        [0.6 * 0.5 + 0.4 * 0.9, 0.55, 0.6 * 0.6 + 0.4 * 0.2]
    )


def test_quoted_spread_prices_set_the_market_baseline():
    X, y, _, cold_start, prices = _synthetic_spread(signal_in_test=True, market="truth")
    flat = {
        "bias": 0.0,
        "weights": {name: 0.0 for name in train_offline.feat.SPREAD_FEATURES},
    }

    scores = train_offline.held_out_metrics(flat, X, y, cold_start, prices)
    on_market = train_offline.held_out_metrics(
        {**flat, "offset": "market_logit"}, X, y, cold_start, prices
    )

    assert scores["market"] == train_offline.evaluate(prices, y)
    assert (
        scores["market"]["log_loss"] < np.log(2) - 0.05
    )  # prices that know the truth beat a coin flip
    assert (
        scores["cold_start"] == scores["market"]
    )  # no cold-start estimate: the app shows the market
    # A flat model without an offset dilutes the market; one trained on top of it returns the market.
    assert scores["model"]["log_loss"] > scores["market"]["log_loss"]
    assert on_market["model"]["log_loss"] == pytest.approx(scores["market"]["log_loss"])


def test_spread_model_learns_a_correction_to_the_market():
    # The market knows the ppg_diff signal at half strength; the model should learn the missing half.
    rng = np.random.default_rng(11)
    X = np.zeros((4000, len(train_offline.feat.SPREAD_FEATURES)))
    X[:, 0] = rng.uniform(-2, 2, len(X))
    market = 1 / (1 + np.exp(-0.75 * X[:, 0]))
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-1.5 * X[:, 0]))).astype(float)

    model = train_offline.fit_spread(X, y, 0.001, market)

    assert model["offset"] == "market_logit"
    assert model["weights"]["ppg_diff"] == pytest.approx(0.75, abs=0.15)
    assert abs(model["bias"]) < 0.1


def test_fully_shrunk_spread_model_returns_the_market_price():
    X, y, _, _, _ = _synthetic_spread(signal_in_test=True)
    market = np.linspace(0.4, 0.6, len(y))

    model = train_offline.fit_spread(X, y, 100.0, market)

    assert train_offline.spread_probability(model, X, market) == pytest.approx(
        market, abs=0.01
    )


def test_market_cover_probability_removes_the_vig():
    assert train_offline.market_cover_probability(
        {"home_spread_odds": -120, "away_spread_odds": 100}
    ) == pytest.approx((120 / 220) / (120 / 220 + 0.5))
    assert (
        train_offline.market_cover_probability(
            {"home_spread_odds": -110, "away_spread_odds": None}
        )
        is None
    )
    assert list(train_offline.with_default_market([np.nan, 0.53])) == [0.5, 0.53]


def test_sync_closing_odds_stores_core_prices_and_skips_failures():
    class Espn:
        def odds(self, league, game_id):
            if game_id == "bad":
                raise RuntimeError("timeout")
            if game_id == "failed":
                return {}  # what ESPNClient returns when a request fails
            if game_id == "none":
                return {"items": []}
            return {
                "items": [
                    {
                        "spread": -2.5,
                        "homeTeamOdds": {"spreadOdds": -112.0},
                        "awayTeamOdds": {"spreadOdds": -108.0},
                    }
                ]
            }

    class Store:
        def __init__(self):
            self.saved = {}

        def games_missing_closing_odds(self, league):
            return ["g1", "none", "bad", "failed"]

        def save_closing_odds(self, game_id, odds):
            self.saved[game_id] = odds

    store = Store()
    assert train_offline.sync_closing_odds(Espn(), store, "nfl") == 1
    assert store.saved["g1"].home_spread == -2.5
    assert (store.saved["g1"].home_spread_odds, store.saved["g1"].away_spread_odds) == (
        -112,
        -108,
    )
    assert store.saved["none"] is None  # fetched, nothing there: not fetched again
    assert "bad" not in store.saved  # retried on the next run
    assert "failed" not in store.saved


def test_a_league_that_loses_to_the_market_without_cold_start_is_removed(
    tmp_path, monkeypatch
):
    nfl_model = {"bias": 1.0, "weights": {"ppg_diff": 0.1}}
    college_model = {"bias": -1.0, "weights": {"ppg_diff": -0.1}}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": nfl_model, "college-football": college_model}}),
        encoding="utf-8",
    )

    models = _run(monkeypatch, tmp_path, "nfl", signal_in_test=False)

    assert models == {"leagues": {"college-football": college_model}}


def test_training_is_skipped_without_enough_held_out_games(tmp_path, monkeypatch):
    nfl_model = {"bias": 1.0, "weights": {"ppg_diff": 0.1}}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": nfl_model}}), encoding="utf-8"
    )

    models = _run(
        monkeypatch,
        tmp_path,
        "nfl",
        signal_in_test=True,
        extra_args=("--min-test-samples", "81"),
    )

    assert models == {"leagues": {"nfl": nfl_model}}


def test_time_split_indices_holds_out_the_latest_game_days():
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    kickoffs = [start + timedelta(days=d % 8) for d in range(80)]

    train, test = train_offline.time_split_indices(kickoffs, test_fraction=0.25)

    assert len(train) == 60 and len(test) == 20
    assert max(kickoffs[i] for i in train) < min(kickoffs[i] for i in test)


def _game(
    game_id,
    date,
    home,
    away,
    home_score,
    away_score,
    spread=-3.0,
    boxed=True,
    neutral=0,
):
    box = (
        {
            "home_yards": 400.0,
            "home_plays": 60.0,
            "home_turnovers": 1.0,
            "away_yards": 300.0,
            "away_plays": 60.0,
            "away_turnovers": 2.0,
        }
        if boxed
        else {
            "home_yards": None,
            "home_plays": None,
            "home_turnovers": None,
            "away_yards": None,
            "away_plays": None,
            "away_turnovers": None,
        }
    )
    return {
        "game_id": game_id,
        "date": date,
        "week": 1,
        "home_team_id": home,
        "away_team_id": away,
        "home_score": home_score,
        "away_score": away_score,
        "home_spread": spread,
        "neutral_site": neutral,
        **box,
    }


def test_team_stats_as_of_only_uses_earlier_games_and_espn_definitions():
    games = [
        _game("g1", "2026-09-10T00:20Z", "A", "B", 30, 20),
        _game("g2", "2026-09-17T00:20Z", "B", "A", 21, 21),
        _game("g3", "2026-09-24T00:20Z", "A", "B", 10, 13, boxed=False),
    ]
    histories = train_offline.build_team_histories(games)

    before_g3 = datetime(2026, 9, 24, tzinfo=timezone.utc)
    team = train_offline.team_stats_as_of(histories["A"], "A", before_g3, fpi=4.0)

    assert team.points_per_game == pytest.approx(25.5)
    assert team.points_allowed_per_game == pytest.approx(20.5)
    assert team.yards_per_play == pytest.approx(
        (400 + 300) / 120
    )  # home in g1, away in g2
    assert team.yards_allowed_per_play == pytest.approx((300 + 400) / 120)
    assert team.turnover_margin == pytest.approx((2 - 1) + (1 - 2))
    assert team.win_pct == pytest.approx(0.75)
    assert team.fpi == 4.0
    assert (
        train_offline.team_stats_as_of(
            histories["A"], "A", datetime(2026, 9, 12, tzinfo=timezone.utc)
        )
        is None
    )


def test_spread_dataset_has_varying_features_and_neutral_sites():
    class Store:
        def team_game_history(self, league):
            return [
                _game("g1", "2026-09-10T00:20Z", "A", "B", 30, 20),
                _game("g2", "2026-09-17T00:20Z", "B", "A", 24, 17),
                _game("g3", "2026-09-24T00:20Z", "A", "B", 27, 20, neutral=1),
                _game("g4", "2026-10-01T00:20Z", "B", "A", 10, 13),
                _game(
                    "g5", "2026-10-08T00:20Z", "A", "B", 23, 20
                ),  # push: A won by 3 laying 3
            ]

        def team_stat_snapshot(self, league, team_id, after, before, source=None):
            return None

    X, y, kickoffs, cold_start, market = train_offline.build_spread_dataset(
        Store(), "nfl"
    )

    assert X.shape == (2, len(train_offline.feat.SPREAD_FEATURES))
    home_field = list(train_offline.feat.SPREAD_FEATURES).index("home_field")
    assert list(X[:, home_field]) == [0.0, 1.0]
    papg = list(train_offline.feat.SPREAD_FEATURES).index("papg_diff")
    assert X[0, papg] != 0.0
    assert list(y) == [1.0, 0.0]  # A won by 7 laying 3; B lost by 3 laying 3
    assert (
        kickoffs == sorted(kickoffs) and len(kickoffs) == 2
    )  # the push (g5) is left out
    assert np.all(np.isnan(market))  # no stored prices
    # Recommender cold start from as-of season stats (no FPI): projected margin plus the spread, over 7.
    # g3: A projects +1.5 at a neutral site laying 3. g4: B projects -3.33 + 1.5 home field laying 3.
    assert cold_start == pytest.approx(
        [1 / (1 + np.exp(1.5 / 7)), 1 / (1 + np.exp((29 / 6) / 7))]
    )


def test_training_does_not_overwrite_legacy_model(tmp_path, monkeypatch):
    path = tmp_path / "spread.json"
    legacy = '{"bias": 1.0, "weights": {}}'
    path.write_text(legacy, encoding="utf-8")
    monkeypatch.setattr(train_offline, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(train_offline, "HistoryStore", lambda db: None)
    monkeypatch.setattr(
        train_offline,
        "build_spread_dataset",
        lambda store, league: (
            np.zeros((1, 1)),
            np.ones(1),
            [],
            np.zeros(1),
            np.zeros(1),
        ),
    )
    monkeypatch.setattr(train_offline, "train_logistic_regression", lambda *args: {})
    monkeypatch.setattr(
        sys, "argv", ["train_offline.py", "--min-samples", "1", "--no-sync"]
    )

    with pytest.raises(ValueError, match="migrate"):
        train_offline.main()
    assert path.read_text(encoding="utf-8") == legacy


def test_standardized_weights_are_returned_on_the_raw_feature_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(20, 5, size=(400, 1))  # points-per-game-like units
    y = (rng.random(400) < 1 / (1 + np.exp(-(x[:, 0] - 20) / 5))).astype(float)

    raw = train_offline.train_logistic_regression(
        x, y, ["ppg_diff"], l2=0.0, epochs=4000
    )
    scaled = train_offline.train_logistic_regression(
        x, y, ["ppg_diff"], l2=0.0, epochs=4000, standardize=True
    )

    p_scaled = train_offline.predict(scaled, x, ["ppg_diff"])
    assert scaled["weights"]["ppg_diff"] == pytest.approx(0.2, abs=0.08)
    # Unscaled gradient descent barely moves in 4000 steps; the standardized fit converges.
    assert (
        train_offline.evaluate(p_scaled, y)["log_loss"]
        < train_offline.evaluate(train_offline.predict(raw, x, ["ppg_diff"]), y)[
            "log_loss"
        ]
    )


def test_strong_l2_shrinks_the_spread_model_to_a_coin_flip():
    X, y = _synthetic_spread(signal_in_test=True)[:2]
    y[:] = 1.0  # even a lopsided cover rate is pulled back toward the market's 50%

    weak = train_offline.fit_spread(X, y, 0.001)
    strong = train_offline.fit_spread(X, y, 100.0)

    p_weak = train_offline.predict(weak, X, train_offline.feat.SPREAD_FEATURES)
    p_strong = train_offline.predict(strong, X, train_offline.feat.SPREAD_FEATURES)
    assert p_weak.mean() > 0.9
    assert np.all(np.abs(p_strong - 0.5) < 0.01)


def test_l2_selection_prefers_shrinkage_when_there_is_no_signal():
    rng = np.random.default_rng(0)
    X, _, kickoffs = _synthetic_spread(signal_in_test=True)[:3]
    X = rng.normal(size=X.shape)  # every feature is noise
    y = (rng.random(len(X)) < 0.5).astype(float)

    l2, scores = train_offline.select_spread_l2(X, y, kickoffs)

    assert l2 >= 1.0
    assert set(scores) == set(train_offline.SPREAD_L2_GRID)


def test_l2_is_chosen_from_training_games_only(tmp_path, monkeypatch):
    seen = []
    real = train_offline.select_spread_l2

    def spy(X, y, kickoffs, market=None, **kwargs):
        seen.append(max(kickoffs))
        return real(X, y, kickoffs, market, **kwargs)

    monkeypatch.setattr(train_offline, "select_spread_l2", spy)
    models = _run(monkeypatch, tmp_path, "nfl", signal_in_test=True)

    test_from = datetime.fromisoformat(models["leagues"]["nfl"]["metrics"]["test_from"])
    assert seen and seen[0] < test_from
    assert models["leagues"]["nfl"]["metrics"]["l2"] in train_offline.SPREAD_L2_GRID


def test_fixed_l2_skips_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(
        train_offline,
        "select_spread_l2",
        lambda *a, **k: pytest.fail("should not select"),
    )
    models = _run(
        monkeypatch, tmp_path, "nfl", signal_in_test=True, extra_args=("--l2", "0.05")
    )
    assert models["leagues"]["nfl"]["metrics"]["l2"] == 0.05
