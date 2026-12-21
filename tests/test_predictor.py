import json

import pytest

from sports_bet_analyzer.predictor import Predictor, sigmoid


def test_sigmoid_bounds():
    assert 0.0 < sigmoid(0.0) < 1.0
    assert sigmoid(1000) == 1.0
    assert sigmoid(-1000) == 0.0


def test_predict_probability_with_no_weights_returns_none(tmp_path):
    predictor = Predictor(weights_dir=tmp_path)
    assert (
        predictor.predict_probability("spread", {"ppg_diff": 5}, league="nfl") is None
    )
    assert predictor.has_weights("spread", league="nfl") is False


def test_predict_probability_with_weights(tmp_path):
    model = {"bias": 0.0, "weights": {"ppg_diff": 0.1, "home_field": 0.2}}
    (tmp_path / "spread.json").write_text(
        json.dumps({"leagues": {"nfl": model}}), encoding="utf-8"
    )

    predictor = Predictor(weights_dir=tmp_path)
    prob = predictor.predict_probability(
        "spread", {"ppg_diff": 10, "home_field": 1.0}, league="nfl"
    )

    assert predictor.has_weights("spread", league="nfl") is True
    assert 0.5 < prob < 1.0


def test_spread_models_are_selected_by_league(tmp_path):
    models = {
        "leagues": {
            "nfl": {"bias": 1.0, "weights": {"ppg_diff": 0.5}},
            "college-football": {"bias": -1.0, "weights": {"ppg_diff": -0.5}},
        }
    }
    (tmp_path / "spread.json").write_text(json.dumps(models), encoding="utf-8")
    predictor = Predictor(weights_dir=tmp_path)

    assert predictor.predict_probability(
        "spread", {"ppg_diff": 2}, league="nfl"
    ) == pytest.approx(sigmoid(2))
    assert predictor.predict_probability(
        "spread", {"ppg_diff": 2}, league="college-football"
    ) == pytest.approx(sigmoid(-2))
    assert predictor.predict_probability("spread", {}, league="unknown") is None
    assert predictor.predict_probability("spread", {}) is None
    assert not predictor.has_weights("spread", league="unknown")


def test_legacy_spread_model_requires_migration(tmp_path):
    (tmp_path / "spread.json").write_text(
        json.dumps({"bias": 1, "weights": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="migrate"):
        Predictor(weights_dir=tmp_path).predict_probability("spread", {}, league="nfl")


def test_offset_model_adds_the_offset_feature_with_a_fixed_coefficient(tmp_path):
    model = {
        "bias": 0.1,
        "offset": "market_logit",
        "weights": {"market_logit": 0.2, "stat_edge": 0.5},
    }
    (tmp_path / "player_prop.json").write_text(json.dumps(model), encoding="utf-8")
    predictor = Predictor(weights_dir=tmp_path)

    prob = predictor.predict_probability(
        "player_prop", {"market_logit": 1.0, "stat_edge": 0.4}
    )

    assert prob == pytest.approx(sigmoid(0.1 + 1.0 + 0.2 * 1.0 + 0.5 * 0.4))
    assert predictor.predict_probability("player_prop", {"stat_edge": 0.4}) is None


def test_uses_offset_reports_market_based_models_per_league(tmp_path):
    spread = {
        "leagues": {
            "nfl": {"bias": 0.0, "offset": "market_logit", "weights": {}},
            "college-football": {"bias": 0.0, "weights": {}},
        }
    }
    (tmp_path / "spread.json").write_text(json.dumps(spread), encoding="utf-8")
    predictor = Predictor(weights_dir=tmp_path)

    assert predictor.uses_offset("spread", league="nfl")
    assert not predictor.uses_offset("spread", league="college-football")
    assert not predictor.uses_offset("total")


def test_non_spread_model_remains_league_independent(tmp_path):
    (tmp_path / "moneyline.json").write_text(
        json.dumps({"bias": 1, "weights": {}}), encoding="utf-8"
    )
    predictor = Predictor(weights_dir=tmp_path)
    assert predictor.predict_probability("moneyline", {}) == pytest.approx(sigmoid(1))
