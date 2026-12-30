import json
import math
from unittest.mock import Mock

import pytest

from sports_bet_analyzer.models import Game, OddsLine, TeamStats
from sports_bet_analyzer.predictor import Predictor
from sports_bet_analyzer.recommender import rank_games, recommend_for_game


def _game(home_fpi=10.0, away_fpi=0.0, home_spread=-3.5, over_under=45.0):
    home = TeamStats(team_id="1", name="Home", fpi=home_fpi)
    away = TeamStats(team_id="2", name="Away", fpi=away_fpi)
    odds = OddsLine(
        provider="ESPN BET",
        home_spread=home_spread,
        over_under=over_under,
        home_moneyline=-180,
        away_moneyline=150,
        home_spread_odds=-110,
        away_spread_odds=-105,
        over_odds=-115,
        under_odds=-105,
    )
    return Game(
        game_id="g1",
        league="nfl",
        date="2026-09-21",
        home_team=home,
        away_team=away,
        odds=odds,
    )


def test_recommend_for_game_cold_start_uses_market_anchored_fpi_fallback(tmp_path):
    predictor = Predictor(weights_dir=tmp_path)
    game = _game(home_fpi=20.0, away_fpi=0.0)

    results = recommend_for_game(game, predictor, threshold=0.5)

    bet_types = {r.bet_type for r in results}
    assert "spread" in bet_types
    assert "moneyline" in bet_types
    for r in results:
        assert 0.5 <= r.probability <= 1.0
        assert r.home_team_name == "Home"
        assert r.away_team_name == "Away"
        assert "blended with market" in r.reasoning


def test_cold_start_uses_current_season_scoring_stats(tmp_path):
    predictor = Predictor(weights_dir=tmp_path)
    game = _game(home_fpi=None, away_fpi=None)
    game.home_team.points_per_game = 30.0
    game.home_team.points_allowed_per_game = 18.0
    game.away_team.points_per_game = 18.0
    game.away_team.points_allowed_per_game = 30.0

    results = recommend_for_game(game, predictor, threshold=0.5)

    spread_result = next(result for result in results if result.bet_type == "spread")
    assert spread_result.probability > 0.5
    assert "season-stat/FPI estimate" in spread_result.reasoning


def test_cold_start_can_recommend_totals_from_season_stats(tmp_path):
    predictor = Predictor(weights_dir=tmp_path)
    game = _game(home_fpi=None, away_fpi=None, home_spread=-3.5, over_under=39.0)
    game.home_team.points_per_game = 30.0
    game.home_team.points_allowed_per_game = 20.0
    game.away_team.points_per_game = 25.0
    game.away_team.points_allowed_per_game = 21.0
    game.odds.home_spread_odds = -110
    game.odds.away_spread_odds = -110
    game.odds.home_moneyline = -110
    game.odds.away_moneyline = -110
    game.odds.over_odds = -110
    game.odds.under_odds = -110

    results = recommend_for_game(game, predictor, threshold=0.5)

    total_result = next(result for result in results if result.bet_type == "total")
    assert total_result.selection.startswith("Over")
    assert "season-stat/FPI estimate" in total_result.reasoning


def test_cold_start_abstains_without_market_or_season_inputs(tmp_path):
    predictor = Predictor(weights_dir=tmp_path)
    game = _game(home_fpi=None, away_fpi=None)
    game.odds = None

    assert recommend_for_game(game, predictor) == []


def test_cold_start_abstains_when_edge_does_not_clear_threshold(tmp_path):
    predictor = Predictor(weights_dir=tmp_path)
    game = _game(home_fpi=0.0, away_fpi=0.0)

    assert recommend_for_game(game, predictor) == []


def test_recommend_for_game_uses_trained_model_when_available(tmp_path):
    model = {"bias": 0.0, "weights": {"fpi_diff": 1.0}}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": model}}), encoding="utf-8"
    )
    predictor = Predictor(weights_dir=tmp_path)

    game = _game(home_fpi=20.0, away_fpi=0.0)
    results = recommend_for_game(game, predictor, threshold=0.0)

    spread_result = next(r for r in results if r.bet_type == "spread")
    assert "trained model" in spread_result.reasoning


def _market_model(tmp_path, weights, bias=0.0):
    model = {"bias": bias, "weights": weights, "offset": "market_logit"}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": model}}), encoding="utf-8"
    )
    return Predictor(weights_dir=tmp_path)


def test_market_based_spread_model_adjusts_the_no_vig_price_without_reblending(
    tmp_path,
):
    predictor = _market_model(tmp_path, {"fpi_diff": 0.1})
    game = _game(home_fpi=20.0, away_fpi=0.0)  # spread odds -110 / -105

    results = recommend_for_game(game, predictor, threshold=0.0)

    market = (110 / 210) / (110 / 210 + 105 / 205)
    expected = 1 / (1 + math.exp(-(math.log(market / (1 - market)) + 0.1 * 20.0)))
    spread_result = next(r for r in results if r.bet_type == "spread")
    assert spread_result.probability == pytest.approx(expected)
    assert "adjusting the market price" in spread_result.reasoning


def test_fully_shrunk_market_based_model_matches_the_market_and_makes_no_pick(tmp_path):
    predictor = _market_model(tmp_path, {"fpi_diff": 0.0})
    game = _game(home_fpi=20.0, away_fpi=0.0)

    results = recommend_for_game(game, predictor, threshold=0.0)

    assert "spread" not in {r.bet_type for r in results}  # no edge over the market


def test_market_based_model_without_spread_prices_makes_no_spread_pick(tmp_path):
    predictor = _market_model(tmp_path, {"fpi_diff": 1.0})
    game = _game(home_fpi=20.0, away_fpi=0.0)
    game.odds.home_spread_odds = None

    results = recommend_for_game(game, predictor, threshold=0.0)

    assert "spread" not in {r.bet_type for r in results}


def test_recommend_for_game_uses_cold_start_for_untrained_league(tmp_path):
    model = {"bias": 0.0, "weights": {"fpi_diff": 1.0}}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": model}}), encoding="utf-8"
    )
    predictor = Predictor(weights_dir=tmp_path)
    game = _game(home_fpi=20.0, away_fpi=0.0)
    game.league = "college-football"

    results = recommend_for_game(game, predictor, threshold=0.0)

    spread_result = next(r for r in results if r.bet_type == "spread")
    assert "season-stat/FPI estimate" in spread_result.reasoning


def test_rank_games_sorts_by_probability_desc(tmp_path):
    predictor = Predictor(weights_dir=tmp_path)
    strong = _game(home_fpi=30.0, away_fpi=0.0)
    strong.game_id = "strong"
    weak = _game(home_fpi=5.0, away_fpi=4.0)
    weak.game_id = "weak"

    ranked = rank_games([weak, strong], predictor, threshold=0.0)

    probabilities = [r.probability for r in ranked]
    assert probabilities == sorted(probabilities, reverse=True)


def test_recommendations_include_odds_for_selected_side():
    predictor = Mock()
    predictor.predict_probability.return_value = 0.8  # home covers
    # Season stats favour the away team and a low-scoring game.
    game = _game(home_fpi=None, away_fpi=None)
    game.home_team.points_per_game = game.away_team.points_allowed_per_game = 10.0
    game.away_team.points_per_game = game.home_team.points_allowed_per_game = 24.0

    results = recommend_for_game(game, predictor, threshold=0.0)

    assert next(r for r in results if r.bet_type == "spread").odds == -110
    assert next(r for r in results if r.bet_type == "moneyline").odds == 150
    assert next(r for r in results if r.bet_type == "total").odds == -105
