"""Desktop-only offline trainer for the player-prop model (needs numpy; see requirements-dev.txt).

Pipeline:
1. Sync ESPN box scores for completed games (player_stats.sync_box_scores).
2. Build one example per (event, player, stat, line) from the last snapshot before kickoff,
   priced at the consensus no-vig P(over) across books quoting both sides of that line. A
   line quoted on one side only is priced from the player's nearest two-sided line of the
   same stat (flagged with the derived_market feature).
3. Grade each example from the final box score plus game rosters; players who did not play
   (void bets) and pushes are dropped, and players who played without a stat grade as zero.
4. Features come only from games before kickoff, so nothing from the graded game leaks in.
5. Fit logit(p) = logit(p_market) + b + w . features, so the model learns where the market
   is wrong rather than re-learning the price.
6. Hold out the most recent games, compare log loss and Brier score with the market, and
   only write model_weights/player_prop.json when the model beats the market on both.
"""

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_offline import WEIGHTS_DIR, beats_market, evaluate, train_logistic_regression

from sports_bet_analyzer import features as feat
from sports_bet_analyzer.espn_client import ESPNClient
from sports_bet_analyzer.parlay import normalize_team
from sports_bet_analyzer.player_prop_service import market_over_probabilities
from sports_bet_analyzer.player_stats import (
    STAT_SOURCES,
    PlayerStatsIndex,
    parse_time,
    prop_inputs,
    sync_box_scores,
)
from sports_bet_analyzer.storage import HistoryStore

log = logging.getLogger(__name__)

TEST_FRACTION = 0.25
MIN_SAMPLES = 1000
MIN_TEST_SAMPLES = 300
L2 = 0.01
MAX_KICKOFF_DRIFT_HOURS = 24


def build_examples(rows, index):
    """Graded training examples, one per (event, player, stat, line), sorted by kickoff."""
    by_event = defaultdict(list)
    for row in rows:
        by_event[row["event_id"]].append(row)

    examples, skipped = [], Counter()
    for event_id, event_rows in by_event.items():
        team_keys = frozenset(
            normalize_team(r["team_id"]) for r in event_rows if r.get("team_id")
        )
        first_capture = min(parse_time(r["captured_at"]) for r in event_rows)
        match = (
            index.game_for_event(team_keys, first_capture)
            if len(team_keys) == 2
            else None
        )
        if match is None:
            skipped["event_not_matched"] += 1
            continue
        game_id, kickoff = match
        listed_start = next(
            (parse_time(r["starts_at"]) for r in event_rows if r.get("starts_at")), None
        )
        if (
            listed_start
            and abs((listed_start - kickoff).total_seconds())
            > MAX_KICKOFF_DRIFT_HOURS * 3600
        ):
            skipped["event_kickoff_mismatch"] += 1
            continue

        markets, by_capture = defaultdict(list), defaultdict(list)
        for row in event_rows:
            captured = parse_time(row["captured_at"])
            if captured < kickoff:
                markets[(row["player_id"], row["stat_id"], row["line"])].append(
                    (captured, row)
                )
                by_capture[captured].append(row)
        # Prices per capture across the whole event, so a one-sided line can be priced from
        # the same player's two-sided line captured at the same moment.
        prices = {}

        for (player_id, stat_id, line), market_rows in markets.items():
            if stat_id not in STAT_SOURCES:
                skipped["unsupported_stat"] += 1
                continue
            last_capture = max(captured for captured, _ in market_rows)
            latest = [row for captured, row in market_rows if captured == last_capture]
            if last_capture not in prices:
                prices[last_capture] = market_over_probabilities(
                    by_capture[last_capture]
                )
            market, derived = prices[last_capture].get(
                (
                    event_id,
                    player_id,
                    stat_id,
                    latest[0].get("period_id") or "game",
                    line,
                ),
                (None, False),
            )
            if market is None:
                skipped["one_sided_market"] += 1
                continue

            player_name, team_id = latest[0]["player_name"], latest[0]["team_id"]
            actual = index.actual_value(game_id, player_name, stat_id, team_keys)
            if actual is None:
                skipped["not_in_box_score"] += 1
                continue
            if actual == line:
                skipped["push"] += 1
                continue
            own_team = normalize_team(team_id)
            opponent = next((k for k in team_keys if k != own_team), None)
            inputs = prop_inputs(
                index, player_name, team_id, opponent, stat_id, line, kickoff
            )
            if inputs is None:
                skipped["too_little_history"] += 1
                continue
            features = feat.player_prop_hit_features(
                {**inputs, "market_over_probability": market, "market_derived": derived}
            )
            examples.append(
                {
                    "event_id": event_id,
                    "kickoff": kickoff,
                    "stat_id": stat_id,
                    "features": features,
                    "market": market,
                    "derived": derived,
                    "label": int(actual > line),
                }
            )

    derived_count = sum(1 for e in examples if e["derived"])
    log.info(
        "Built %d example(s), %d priced from another line; skipped %s",
        len(examples),
        derived_count,
        dict(skipped),
    )
    return sorted(examples, key=lambda e: e["kickoff"])


def time_split(examples, test_fraction=TEST_FRACTION):
    """Split on game day so the test set is the most recent ~test_fraction of examples."""
    examples = sorted(examples, key=lambda e: e["kickoff"])
    per_day = Counter(e["kickoff"].date() for e in examples)
    target = len(examples) * (1 - test_fraction)
    seen = 0
    for day in sorted(per_day):
        if seen and seen + per_day[day] > target:
            return (
                [e for e in examples if e["kickoff"].date() < day],
                [e for e in examples if e["kickoff"].date() >= day],
            )
        seen += per_day[day]
    return examples, []


def _arrays(examples):
    X = np.array(
        [[e["features"][name] for name in feat.PLAYER_PROP_FEATURES] for e in examples],
        dtype=float,
    )
    offset = np.array(
        [e["features"][feat.PLAYER_PROP_OFFSET] for e in examples], dtype=float
    )
    y = np.array([e["label"] for e in examples], dtype=float)
    return X, offset, y


def fit(examples, l2=L2):
    X, offset, y = _arrays(examples)
    model = train_logistic_regression(
        X, y, feat.PLAYER_PROP_FEATURES, l2=l2, offset=offset
    )
    model["offset"] = feat.PLAYER_PROP_OFFSET
    return model


def predict(model, examples):
    X, offset, _ = _arrays(examples)
    weights = np.array([model["weights"][name] for name in feat.PLAYER_PROP_FEATURES])
    return 1.0 / (1.0 + np.exp(-(offset + X @ weights + model["bias"])))


def main():
    parser = argparse.ArgumentParser(
        description="Train the player-prop model from local history."
    )
    parser.add_argument("--db", default="sports_bet_analyzer.db")
    parser.add_argument("--league", default="nfl", choices=["nfl", "college-football"])
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    parser.add_argument("--min-test-samples", type=int, default=MIN_TEST_SAMPLES)
    parser.add_argument("--l2", type=float, default=L2)
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Use stored box scores without calling ESPN",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    store = HistoryStore(args.db)
    if not args.no_sync:
        sync_box_scores(ESPNClient(), store, args.league)
    index = PlayerStatsIndex.from_store(store, args.league)
    examples = build_examples(store.player_prop_training_rows(args.league), index)
    if len(examples) < args.min_samples:
        log.warning(
            "Only %d graded prop(s) available (need %d); skipping training.",
            len(examples),
            args.min_samples,
        )
        return

    train, test = time_split(examples)
    if len(test) < args.min_test_samples:
        log.warning(
            "Only %d held-out prop(s) (need %d); skipping training.",
            len(test),
            args.min_test_samples,
        )
        return

    held_out = fit(train, l2=args.l2)
    labels = [e["label"] for e in test]
    market_metrics = evaluate([e["market"] for e in test], labels)
    model_metrics = evaluate(predict(held_out, test), labels)
    log.info(
        "Held-out %d prop(s) from %s: market log_loss=%.4f brier=%.4f | model log_loss=%.4f brier=%.4f",
        len(test),
        test[0]["kickoff"].date(),
        market_metrics["log_loss"],
        market_metrics["brier"],
        model_metrics["log_loss"],
        model_metrics["brier"],
    )
    log.info("Held-out weights: bias=%.4f %s", held_out["bias"], held_out["weights"])

    out_path = WEIGHTS_DIR / f"{feat.PLAYER_PROP_BET_TYPE}.json"
    if not beats_market(model_metrics, market_metrics):
        log.warning(
            "Model does not beat the market on held-out games; not writing %s.",
            out_path,
        )
        if out_path.exists():
            log.warning(
                "An existing %s is still in use and was not re-validated by this run.",
                out_path,
            )
        return

    model = fit(examples, l2=args.l2)
    model["metrics"] = {
        "train_samples": len(train),
        "test_samples": len(test),
        "test_from": test[0]["kickoff"].isoformat(),
        "market": market_metrics,
        "model": model_metrics,
    }
    model["trained_through"] = examples[-1]["kickoff"].isoformat()
    model["trained_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    log.info("Wrote %s trained on %d prop(s).", out_path, len(examples))


if __name__ == "__main__":
    main()
