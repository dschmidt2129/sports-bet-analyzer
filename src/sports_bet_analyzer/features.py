"""Feature engineering shared by offline training and mobile-safe inference.

Returns plain dicts (no numpy/pandas) so this module works unmodified on Android.
"""

import math

SPREAD_FEATURES = (
    "ppg_diff",
    "papg_diff",
    "ypp_diff",
    "yppa_diff",
    "turnover_margin_diff",
    "win_pct_diff",
    "fpi_diff",
    "home_field",
)

TOTAL_FEATURES = (
    "combined_ppg",
    "combined_papg",
    "combined_ypp",
    "over_under_line",
)

PLAYER_PROP_BET_TYPE = "player_prop"
# The prop model predicts P(over) as a correction to the market:
#   logit(p) = market_logit + bias + w . features
# so with all weights at zero it reproduces the market's no-vig price exactly.
PLAYER_PROP_OFFSET = "market_logit"
# Spread models trained on top of the market add the logit of its no-vig P(home covers).
SPREAD_OFFSET = "market_logit"
PLAYER_PROP_FEATURES = (
    "market_logit",
    "stat_edge",
    "trend",
    "opponent_factor",
    "derived_market",
)


def american_to_probability(odds):
    if odds is None or odds == 0:
        return None
    return 100.0 / (odds + 100.0) if odds > 0 else -odds / (-odds + 100.0)


def logit(probability):
    p = min(max(probability, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _clip(value, limit):
    return max(-limit, min(limit, value))


def player_prop_hit_features(row):
    """Features for P(over); None without a market price, a stat-model probability, or player averages.

    row needs market_over_probability (no-vig), stat_over_probability (player_stats.prop_inputs),
    season_avg, last3_avg and optionally opponent_factor and market_derived (True when the market
    price was derived from another line because only one side was quoted).
    """
    market, stat = row.get("market_over_probability"), row.get("stat_over_probability")
    season, last3 = row.get("season_avg"), row.get("last3_avg")
    if market is None or stat is None or season is None or last3 is None:
        return None
    market_logit = logit(market)
    return {
        "market_logit": market_logit,
        "stat_edge": _clip(logit(stat) - market_logit, 3.0),
        "trend": _clip((last3 - season) / (abs(season) + 1.0), 2.0),
        "opponent_factor": _clip(row.get("opponent_factor") or 0.0, 1.0),
        "derived_market": 1.0 if row.get("market_derived") else 0.0,
    }


def team_differential_features(home, away, neutral_site=False):
    """Home-minus-away feature vector used for spread/moneyline models.

    home_field is 0 at neutral sites so it varies across games; a constant would only
    duplicate the model's bias.
    """
    return {
        "ppg_diff": home.points_per_game - away.points_per_game,
        "papg_diff": away.points_allowed_per_game - home.points_allowed_per_game,
        "ypp_diff": home.yards_per_play - away.yards_per_play,
        "yppa_diff": away.yards_allowed_per_play - home.yards_allowed_per_play,
        "turnover_margin_diff": home.turnover_margin - away.turnover_margin,
        "win_pct_diff": home.win_pct - away.win_pct,
        "fpi_diff": (home.fpi or 0.0) - (away.fpi or 0.0),
        "home_field": 0.0 if neutral_site else 1.0,
    }


def total_features(home, away, over_under):
    return {
        "combined_ppg": home.points_per_game + away.points_per_game,
        "combined_papg": home.points_allowed_per_game + away.points_allowed_per_game,
        "combined_ypp": home.yards_per_play + away.yards_per_play,
        "over_under_line": over_under or 0.0,
    }


def prop_features(player_stat, opponent_defense_ypp_allowed):
    return {
        "season_avg": player_stat.season_avg,
        "last3_avg": player_stat.last3_avg,
        "trend": player_stat.last3_avg - player_stat.season_avg,
        "opponent_defense_ypp_allowed": opponent_defense_ypp_allowed,
    }
