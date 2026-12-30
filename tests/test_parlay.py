from collections import Counter

import pytest

from sports_bet_analyzer.models import PredictionResult
from sports_bet_analyzer.parlay import (
    MAX_LEG_REUSE,
    american_to_decimal,
    build_parlays,
    decimal_to_american,
    leg_from_prop,
    leg_from_recommendation,
)


def rec(
    game_id,
    bet_type,
    selection,
    probability,
    odds,
    home="Kansas City Chiefs",
    away="Buffalo Bills",
):
    return PredictionResult(
        game_id=game_id,
        bet_type=bet_type,
        selection=selection,
        probability=probability,
        reasoning="",
        home_team_name=home,
        away_team_name=away,
        odds=odds,
    )


def prop(
    player_id,
    stat,
    side,
    probability,
    odds=-110,
    team="KANSAS_CITY_CHIEFS_NFL",
    opp="BUFFALO_BILLS_NFL",
):
    return {
        "event_id": "e1",
        "odd_id": f"{player_id}-{stat}-{side}",
        "player_id": player_id,
        "player_name": player_id.title(),
        "team_id": team,
        "opponent_team_id": opp,
        "stat_id": stat,
        "side_id": side,
        "line": 50.5,
        "odds": odds,
        "probability": probability,
    }


def test_odds_conversions_round_trip():
    assert american_to_decimal(100) == 2.0
    assert american_to_decimal(-200) == pytest.approx(1.5)
    assert decimal_to_american(2.5) == 150
    assert decimal_to_american(1.5) == -200


def test_leg_from_recommendation_requires_odds_and_identifies_teams():
    assert leg_from_recommendation(rec("g1", "total", "Over 47.5", 0.7, None)) is None
    leg = leg_from_recommendation(
        rec("g1", "spread", "Kansas City Chiefs -3.5", 0.7, -110)
    )
    assert leg.teams == {"kansascitychiefs", "buffalobills"}


def test_leg_from_prop_filters_low_probability_and_missing_odds():
    assert leg_from_prop(prop("mahomes", "passing_yards", "over", 0.55)) is None
    assert (
        leg_from_prop({**prop("mahomes", "passing_yards", "over", 0.7), "odds": None})
        is None
    )
    assert leg_from_prop(prop("mahomes", "passing_yards", "over", 0.7)) is not None


def test_build_parlays_multiplies_independent_games():
    legs = [
        leg_from_recommendation(
            rec("g1", "moneyline", "Kansas City Chiefs to win", 0.8, -200)
        ),
        leg_from_recommendation(
            rec(
                "g2",
                "total",
                "Over 44.5",
                0.7,
                100,
                home="Dallas Cowboys",
                away="New York Giants",
            )
        ),
    ]
    parlay = build_parlays(legs, leg_count=2)[0]
    assert parlay.probability == pytest.approx(0.56)
    assert parlay.decimal_odds == pytest.approx(3.0)
    assert parlay.american_odds == 200
    assert parlay.expected_value == pytest.approx(0.68)


def test_build_parlays_excludes_legs_from_the_same_game():
    legs = [
        leg_from_recommendation(rec("g1", "total", "Over 47.5", 0.7, -110)),
        leg_from_prop(prop("mahomes", "passing_yards", "over", 0.7)),
    ]
    assert build_parlays(legs, leg_count=2) == []


def test_teams_with_similar_names_are_different_games():
    iowa = leg_from_prop(
        prop("a", "rushing_yards", "over", 0.7, team="IOWA_NCAAF", opp="OHIO_NCAAF")
    )
    iowa_state = leg_from_prop(
        prop(
            "b",
            "rushing_yards",
            "over",
            0.7,
            team="IOWA_STATE_NCAAF",
            opp="BAYLOR_NCAAF",
        )
    )
    assert len(build_parlays([iowa, iowa_state], leg_count=2)) == 1


def test_build_parlays_skips_contradictory_legs_and_respects_size_and_limit():
    legs = [
        leg_from_recommendation(
            rec("g1", "spread", "Kansas City Chiefs -3.5", 0.7, -110)
        ),
        leg_from_recommendation(
            rec("g1", "moneyline", "Buffalo Bills to win", 0.7, 150)
        ),
    ]
    assert build_parlays(legs, leg_count=2) == []

    many = [
        leg_from_recommendation(
            rec(
                f"g{i}",
                "total",
                "Over 40.5",
                0.9 - i * 0.01,
                -110,
                home=f"Home Team {i}",
                away=f"Away Team {i}",
            )
        )
        for i in range(8)
    ]
    parlays = build_parlays(many, leg_count=3, limit=4)
    assert len(parlays) == 4
    assert all(len(p.legs) == 3 for p in parlays)
    assert parlays == sorted(parlays, key=lambda p: p.expected_value, reverse=True)


def test_build_parlays_limits_how_often_a_leg_repeats():
    many = [
        leg_from_recommendation(
            rec(
                f"g{i}",
                "total",
                "Over 40.5",
                0.9 - i * 0.01,
                -110,
                home=f"Home Team {i}",
                away=f"Away Team {i}",
            )
        )
        for i in range(8)
    ]
    parlays = build_parlays(many, leg_count=3, limit=5)
    uses = Counter(leg.leg_id for parlay in parlays for leg in parlay.legs)
    assert max(uses.values()) <= MAX_LEG_REUSE


def test_build_parlays_prefers_value_over_heavy_favorites():
    def total(game_id, probability, odds):
        return leg_from_recommendation(
            rec(
                game_id,
                "total",
                "Over 40.5",
                probability,
                odds,
                home=f"Home {game_id}",
                away=f"Away {game_id}",
            )
        )

    favorite = total("fav", 0.78, -400)
    legs = [favorite, total("v1", 0.62, 110), total("v2", 0.64, -105)]

    best = build_parlays(legs, leg_count=2, limit=1)[0]

    assert favorite not in best.legs


def test_leg_from_prop_labels_partial_game_periods():
    quarter = leg_from_prop(
        {**prop("kelce", "receiving_yards", "under", 0.7), "period_id": "1q"}
    )
    full_game = leg_from_prop(
        {**prop("kelce", "receiving_yards", "under", 0.7), "period_id": "game"}
    )

    assert quarter.description.endswith("(1Q)")
    assert "(" not in full_game.description


def test_build_parlays_rejects_invalid_leg_count():
    with pytest.raises(ValueError):
        build_parlays([], leg_count=5)
