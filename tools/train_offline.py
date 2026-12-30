"""Offline trainer (not part of the runtime API).

Builds a training set from the local SQLite history (see storage.py), fits a
simple logistic regression per bet type with plain gradient descent (numpy),
and exports the learned weights as JSON that predictor.py loads at inference
time. Requires requirements-dev.txt (numpy) - do not import numpy anywhere
under src/sports_bet_analyzer so the runtime API never needs it.

The spread model is trained on top of the market: logit(p) = logit(p_market) + b + w.x,
where p_market is the no-vig price of the closing spread (fetched from ESPN's core
odds once each game is final; 50% for games without prices). The weights learn only
a correction to the market, and the recommender uses the result as is.

It is fit on all but the most recent game days and judged on those held-out games
against what the app would use without it: the cold-start estimate (season stats and
FPI) blended with the market, as the recommender blends it. The weights are written
only if the model beats cold start on log loss and Brier score; otherwise the league's
entry is removed from spread.json and the app falls back to cold start. Games without
a cold-start estimate count as the market there, since the app makes no pick for them.

The fit is L2-regularized on standardized features, with the bias shrunk too, so a
strong penalty returns the market's own price. The strength is picked on the latest
days of the training games, never on the held-out games.
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sports_bet_analyzer import features as feat
from sports_bet_analyzer.espn_client import ESPNClient, parse_odds_from_core
from sports_bet_analyzer.models import TeamStats
from sports_bet_analyzer.player_stats import parse_time, season_start, sync_box_scores
from sports_bet_analyzer.recommender import (
    MARKET_WEIGHT,
    _cold_start_spread_probability,
    _paired_market_probability,
)
from sports_bet_analyzer.storage import HistoryStore

log = logging.getLogger(__name__)

WEIGHTS_DIR = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "sports_bet_analyzer"
    / "model_weights"
)


MIN_PRIOR_GAMES = 2
TEST_FRACTION = 0.25
MIN_TEST_SAMPLES = 30
# Used for games without stored spread prices: a spread is set to make covering a coin flip.
SPREAD_MARKET_PROBABILITY = 0.5


def build_team_histories(game_rows):
    """{team_id: [per-game results and box-score totals]} sorted by kickoff, from team_game_history rows."""
    histories = defaultdict(list)
    for game in game_rows:
        when = parse_time(game["date"])
        if when is None:
            continue
        for side, other in (("home", "away"), ("away", "home")):
            histories[game[f"{side}_team_id"]].append(
                {
                    "when": when,
                    "points_for": game[f"{side}_score"],
                    "points_against": game[f"{other}_score"],
                    "yards": game[f"{side}_yards"],
                    "plays": game[f"{side}_plays"],
                    "opponent_yards": game[f"{other}_yards"],
                    "opponent_plays": game[f"{other}_plays"],
                    "giveaways": game[f"{side}_turnovers"],
                    "takeaways": game[f"{other}_turnovers"],
                }
            )
    for games in histories.values():
        games.sort(key=lambda g: g["when"])
    return histories


def team_stats_as_of(history, team_id, before, fpi=None):
    """Season-to-date TeamStats from games strictly before `before`, defined like ESPN's season stats.

    The stored live snapshots cannot be used for this: they were captured with stat names ESPN
    does not return (zeros for points allowed, yards per play and win %), and their capture
    time does not line up with each game.
    """
    start = season_start(before)
    games = [g for g in history if start <= g["when"] < before]
    if len(games) < MIN_PRIOR_GAMES:
        return None
    count = len(games)
    boxed = [g for g in games if g["plays"] and g["opponent_plays"]]
    turnovers = [
        g for g in games if g["giveaways"] is not None and g["takeaways"] is not None
    ]
    wins = sum(
        1.0
        if g["points_for"] > g["points_against"]
        else 0.5
        if g["points_for"] == g["points_against"]
        else 0.0
        for g in games
    )
    return TeamStats(
        team_id=team_id,
        name="",
        points_per_game=sum(g["points_for"] for g in games) / count,
        points_allowed_per_game=sum(g["points_against"] for g in games) / count,
        yards_per_play=sum(g["yards"] for g in boxed) / sum(g["plays"] for g in boxed)
        if boxed
        else 0.0,
        yards_allowed_per_play=(
            sum(g["opponent_yards"] for g in boxed)
            / sum(g["opponent_plays"] for g in boxed)
            if boxed
            else 0.0
        ),
        turnover_margin=sum(g["takeaways"] - g["giveaways"] for g in turnovers),
        win_pct=wins / count,
        fpi=fpi,
    )


def _snapshot_fpi(store, league, team_id, kickoff):
    """The team's latest FPI captured this season before kickoff, so it never includes the game."""
    snapshot = store.team_stat_snapshot(
        league, team_id, season_start(kickoff), kickoff, source="live"
    )
    return snapshot["fpi"] if snapshot else None


def _cold_start(league, game, home, away):
    """The recommender's cold-start P(home covers) for a stored game, or None if it has no estimate."""
    matchup = SimpleNamespace(
        league=league,
        odds=SimpleNamespace(home_spread=game["home_spread"]),
        home_team=home,
        away_team=away,
        neutral_site=bool(game.get("neutral_site")),
    )
    return _cold_start_spread_probability(matchup)


def sync_closing_odds(espn, store, league):
    """Fetch the closing line and spread prices for completed games that have not been fetched yet."""
    pending = store.games_missing_closing_odds(league)
    if not pending:
        return 0
    log.info("Fetching closing odds for %d game(s) league=%s", len(pending), league)
    priced = 0
    for game_id in pending:
        try:
            raw = espn.odds(league, game_id)
            odds = parse_odds_from_core(raw)
        except Exception:
            log.warning(
                "Closing odds unavailable for game_id=%s; will retry",
                game_id,
                exc_info=True,
            )
            continue
        if "items" not in raw:  # ESPNClient returns {} when the request failed
            log.warning("Closing odds unavailable for game_id=%s; will retry", game_id)
            continue
        store.save_closing_odds(game_id, odds)
        if (
            odds is not None
            and odds.home_spread_odds is not None
            and odds.away_spread_odds is not None
        ):
            priced += 1
    log.info("Closing odds: %d of %d game(s) have spread prices", priced, len(pending))
    return priced


def market_cover_probability(game):
    """No-vig P(home covers) from the stored spread prices, or None without them."""
    return _paired_market_probability(
        game.get("home_spread_odds"), game.get("away_spread_odds")
    )


def with_default_market(market):
    """Market probabilities with games that have no prices filled in as a coin flip."""
    market = np.asarray(market, dtype=float)
    return np.where(np.isnan(market), SPREAD_MARKET_PROBABILITY, market)


class SpreadDataset(NamedTuple):
    X: np.ndarray
    y: np.ndarray  # 1 if the home team covered the closing spread
    kickoffs: list
    cold_start: (
        np.ndarray
    )  # the recommender's cold-start P(home covers); NaN where it has none
    market: (
        np.ndarray
    )  # the market's no-vig P(home covers); NaN where the game has no spread prices


def build_spread_dataset(store, league):
    """One row per completed game with a spread and at least MIN_PRIOR_GAMES for both teams."""
    rows, labels, kickoffs, cold_start, market = [], [], [], [], []
    games = store.team_game_history(league)
    histories = build_team_histories(games)
    log.info(
        "Building spread dataset from %d completed game(s) for league=%s",
        len(games),
        league,
    )
    for game in games:
        if game["home_spread"] is None:
            log.debug("Skipping game_id=%s: missing spread", game["game_id"])
            continue
        cover_margin = game["home_score"] - game["away_score"] + game["home_spread"]
        if cover_margin == 0:
            # A push refunds both sides; the no-vig price is a win-vs-loss probability, so it is left out.
            log.debug("Skipping game_id=%s: push", game["game_id"])
            continue
        kickoff = parse_time(game["date"])
        home_id, away_id = game["home_team_id"], game["away_team_id"]
        home = team_stats_as_of(
            histories[home_id],
            home_id,
            kickoff,
            _snapshot_fpi(store, league, home_id, kickoff),
        )
        away = team_stats_as_of(
            histories[away_id],
            away_id,
            kickoff,
            _snapshot_fpi(store, league, away_id, kickoff),
        )
        if home is None or away is None:
            log.debug(
                "Skipping game_id=%s: fewer than %d prior game(s)",
                game["game_id"],
                MIN_PRIOR_GAMES,
            )
            continue

        features = feat.team_differential_features(
            home, away, neutral_site=bool(game.get("neutral_site"))
        )
        covered = 1 if cover_margin > 0 else 0

        rows.append([features[name] for name in feat.SPREAD_FEATURES])
        labels.append(covered)
        kickoffs.append(kickoff)
        estimate = _cold_start(league, game, home, away)
        cold_start.append(np.nan if estimate is None else estimate)
        price = market_cover_probability(game)
        market.append(np.nan if price is None else price)

    log.info(
        "Built dataset with %d usable sample(s), %d with spread prices",
        len(labels),
        sum(1 for m in market if not np.isnan(m)),
    )
    return SpreadDataset(
        np.array(rows, dtype=float),
        np.array(labels, dtype=float),
        kickoffs,
        np.array(cold_start, dtype=float),
        np.array(market, dtype=float),
    )


def as_recommended(probabilities, market_probability):
    """What the recommender shows: the estimate blended with the market; no estimate means the market."""
    p = np.asarray(probabilities, dtype=float)
    market = np.broadcast_to(np.asarray(market_probability, dtype=float), p.shape)
    blended = MARKET_WEIGHT * market + (1 - MARKET_WEIGHT) * p
    return np.where(np.isnan(p), market, blended)


def time_split_indices(kickoffs, test_fraction=TEST_FRACTION):
    """(train, test) index arrays; the test set is the most recent ~test_fraction, split on game day."""
    order = sorted(range(len(kickoffs)), key=lambda i: kickoffs[i])
    days = sorted({kickoffs[i].date() for i in order})
    target = len(order) * (1 - test_fraction)
    seen = 0
    for day in days:
        count = sum(1 for i in order if kickoffs[i].date() == day)
        if seen and seen + count > target:
            return (
                np.array([i for i in order if kickoffs[i].date() < day], dtype=int),
                np.array([i for i in order if kickoffs[i].date() >= day], dtype=int),
            )
        seen += count
    return np.array(order, dtype=int), np.array([], dtype=int)


def market_logit(market):
    """logit of the market's probability, clipped like features.logit."""
    p = np.clip(np.asarray(market, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def predict(model, X, feature_names, offset=None):
    weights = np.array([model["weights"][name] for name in feature_names])
    base = np.zeros(len(X)) if offset is None else np.asarray(offset, dtype=float)
    return 1.0 / (1.0 + np.exp(-(base + X @ weights + model["bias"])))


def evaluate(probabilities, labels):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(labels, dtype=float)
    return {
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "brier": float(np.mean((p - y) ** 2)),
    }


def beats_market(model_metrics, baseline_metrics):
    """True if the model beats the baseline (the market, or whatever the app would use instead)."""
    return (
        model_metrics["log_loss"] < baseline_metrics["log_loss"]
        and model_metrics["brier"] <= baseline_metrics["brier"]
    )


def train_logistic_regression(
    X,
    y,
    feature_names,
    lr=0.05,
    epochs=2000,
    l2=0.001,
    offset=None,
    standardize=False,
    l2_bias=0.0,
):
    """Fit sigmoid(offset + X.w + b); offset is a fixed per-row term (e.g. the market's logit).

    With standardize=True the L2 penalty applies to z-scored features, so every feature is shrunk
    equally regardless of its units; the returned weights are converted back to raw feature scale.
    l2_bias also shrinks the bias, pulling an over-regularized model to the offset (the market).
    """
    n, d = X.shape
    log.info(
        "Training logistic regression on %d sample(s), %d feature(s), epochs=%d, l2=%g",
        n,
        d,
        epochs,
        l2,
    )
    mean, scale = np.zeros(d), np.ones(d)
    if standardize:
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale == 0] = 1.0
    Z = (X - mean) / scale
    weights = np.zeros(d)
    bias = 0.0
    base = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    # The penalty adds curvature l2; a fixed step would overshoot and diverge once lr * l2 nears 2.
    lr = lr / (1.0 + max(l2, l2_bias))

    for epoch in range(epochs):
        z = base + Z @ weights + bias
        preds = 1.0 / (1.0 + np.exp(-z))
        error = preds - y

        grad_w = (Z.T @ error) / n + l2 * weights
        grad_b = error.mean() + l2_bias * bias

        weights -= lr * grad_w
        bias -= lr * grad_b

        if epoch % 500 == 0:
            loss = -np.mean(
                y * np.log(preds + 1e-9) + (1 - y) * np.log(1 - preds + 1e-9)
            )
            log.debug("epoch=%d loss=%.4f", epoch, loss)

    raw_weights = weights / scale
    raw_bias = bias - float(raw_weights @ mean)
    log.info("Training complete: bias=%.4f", raw_bias)
    return {
        "bias": float(raw_bias),
        "weights": {name: float(w) for name, w in zip(feature_names, raw_weights)},
    }


# Strengths tried for the spread model, on z-scored features; the largest is effectively "the market".
SPREAD_L2_GRID = (0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def _market_or_coin_flip(market, n):
    return (
        np.full(n, SPREAD_MARKET_PROBABILITY)
        if market is None
        else with_default_market(market)
    )


def fit_spread(X, y, l2, market=None):
    """Spread fit on top of the market's logit: standardized features, weights and bias shrunk to the market."""
    model = train_logistic_regression(
        X,
        y,
        feat.SPREAD_FEATURES,
        l2=l2,
        standardize=True,
        l2_bias=l2,
        offset=market_logit(_market_or_coin_flip(market, len(y))),
    )
    model["offset"] = feat.SPREAD_OFFSET
    return model


def spread_probability(model, X, market):
    """The model's P(home covers) as the recommender uses it (an offset model is not blended again)."""
    market = _market_or_coin_flip(market, len(X))
    if model.get("offset"):
        return predict(model, X, feat.SPREAD_FEATURES, offset=market_logit(market))
    return as_recommended(predict(model, X, feat.SPREAD_FEATURES), market)


def select_spread_l2(X, y, kickoffs, market=None, grid=SPREAD_L2_GRID):
    """Pick the L2 strength with the lowest log loss on the latest days of the training games.

    Uses only the rows passed in (the training split), so the held-out games stay untouched.
    Returns (l2, {l2: validation log loss}).
    """
    fit_idx, val_idx = time_split_indices(kickoffs)
    if len(fit_idx) == 0 or len(val_idx) == 0:
        return grid[-1], {}
    market = _market_or_coin_flip(market, len(y))
    scores = {}
    for l2 in grid:
        model = fit_spread(X[fit_idx], y[fit_idx], l2, market[fit_idx])
        scores[l2] = evaluate(
            spread_probability(model, X[val_idx], market[val_idx]), y[val_idx]
        )["log_loss"]
    best = min(
        scores, key=lambda l2: (scores[l2], -l2)
    )  # ties go to the stronger penalty
    log.info(
        "L2 validation log loss on %d game(s): %s -> l2=%g",
        len(val_idx),
        ", ".join(f"{l2:g}={loss:.4f}" for l2, loss in scores.items()),
        best,
    )
    return best, scores


def held_out_metrics(model, X, y, cold_start, market):
    """Market, cold start and model scored on the same games, each as the recommender would show it."""
    return {
        "market": evaluate(market, y),
        "cold_start": evaluate(as_recommended(cold_start, market), y),
        "model": evaluate(spread_probability(model, X, market), y),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train offline betting models from local ESPN history."
    )
    parser.add_argument("--db", default="sports_bet_analyzer.db")
    parser.add_argument("--league", default="nfl", choices=["nfl", "college-football"])
    parser.add_argument("--min-samples", type=int, default=50)
    parser.add_argument("--min-test-samples", type=int, default=MIN_TEST_SAMPLES)
    parser.add_argument(
        "--l2",
        type=float,
        default=None,
        help="L2 strength on standardized features; by default chosen on a validation split of the training games",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Use stored box scores and closing odds without calling ESPN",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = WEIGHTS_DIR / "spread.json"
    models = _load_spread_models(
        out_path
    )  # Fails before training if the file needs migrating.

    store = HistoryStore(args.db)
    if not args.no_sync:
        # Team totals only; game rosters are fetched by the prop trainer when it needs them.
        espn = ESPNClient()
        sync_box_scores(espn, store, args.league, participation=False)
        sync_closing_odds(espn, store, args.league)
    X, y, kickoffs, cold_start, quoted = build_spread_dataset(store, args.league)
    market = with_default_market(quoted)

    if len(y) < args.min_samples:
        log.warning(
            "Only %d labeled game(s) available (need %d); skipping training.",
            len(y),
            args.min_samples,
        )
        log.warning(
            "Run the app for more weeks to accumulate history, or seed historical data manually."
        )
        return

    train, test = time_split_indices(kickoffs)
    if len(test) < args.min_test_samples:
        log.warning(
            "Only %d held-out game(s) (need %d); skipping training.",
            len(test),
            args.min_test_samples,
        )
        return

    if args.l2 is None:
        l2, _ = select_spread_l2(
            X[train], y[train], [kickoffs[i] for i in train], market[train]
        )
    else:
        l2 = args.l2
    held_out = fit_spread(X[train], y[train], l2, market[train])
    scores = held_out_metrics(
        held_out, X[test], y[test], cold_start[test], market[test]
    )
    market_metrics, cold_start_metrics, model_metrics = (
        scores["market"],
        scores["cold_start"],
        scores["model"],
    )
    log.info(
        "Held-out %d game(s) from %s (as the recommender would show them): "
        "market log_loss=%.4f brier=%.4f | cold start log_loss=%.4f brier=%.4f (%d with an estimate) | "
        "model log_loss=%.4f brier=%.4f",
        len(test),
        kickoffs[test[0]].date(),
        market_metrics["log_loss"],
        market_metrics["brier"],
        cold_start_metrics["log_loss"],
        cold_start_metrics["brier"],
        int(np.sum(~np.isnan(cold_start[test]))),
        model_metrics["log_loss"],
        model_metrics["brier"],
    )
    if not beats_market(model_metrics, market_metrics):
        log.info(
            "The model does not beat the market price it adjusts; it is compared with cold start, which "
            "the app would otherwise use."
        )

    if not beats_market(model_metrics, cold_start_metrics):
        log.warning(
            "Model does not beat cold start on held-out games; league=%s will use cold start.",
            args.league,
        )
        if models["leagues"].pop(args.league, None) is not None:
            out_path.write_text(json.dumps(models, indent=2), encoding="utf-8")
            log.warning(
                "Removed the previous league=%s model from %s.", args.league, out_path
            )
        return

    model = fit_spread(X, y, l2, market)
    model["metrics"] = {
        "l2": l2,
        "train_samples": len(train),
        "test_samples": len(test),
        "test_samples_with_prices": int(np.sum(~np.isnan(quoted[test]))),
        "test_from": kickoffs[test[0]].isoformat(),
        "market": market_metrics,
        "cold_start": cold_start_metrics,
        "model": model_metrics,
    }
    models["leagues"][args.league] = model
    out_path.write_text(json.dumps(models, indent=2), encoding="utf-8")
    log.info(
        "Wrote %s model for league=%s trained on %d game(s).",
        out_path,
        args.league,
        len(y),
    )


def _load_spread_models(path):
    if not path.exists():
        return {"leagues": {}}
    models = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(models, dict) or not isinstance(models.get("leagues"), dict):
        # A malformed weights file is bad data, not a caller passing the wrong type.
        raise ValueError(  # noqa: TRY004
            "Spread weights must contain a 'leagues' mapping; migrate the legacy model first."
        )
    return models


if __name__ == "__main__":
    main()
