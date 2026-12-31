"""Coordinates player-prop odds collection, caching, and history persistence."""

import logging
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from sports_bet_analyzer import features as feat
from sports_bet_analyzer.parlay import american_to_decimal
from sports_bet_analyzer.player_stats import (
    ladder_over_probability,
    parse_time,
    prop_inputs,
)
from sports_bet_analyzer.predictor import Predictor
from sports_bet_analyzer.sports_game_odds_client import (
    SportsGameOddsClient,
    parse_player_prop_quotes,
)
from sports_bet_analyzer.storage import HistoryStore

log = logging.getLogger(__name__)

LEAGUE_IDS = {"nfl": "NFL", "college-football": "NCAAF"}
FULL_GAME_PERIODS = ("game",)
# A probability further than this from the book's own no-vig price is treated as bad data.
MAX_MARKET_GAP = 0.15
# Never suggested, but their prices still count toward the market consensus and training history.
EXCLUDED_BOOKMAKERS = {"bovada", "espnbet"}


def _market_key(quote, side_id):
    return (
        quote["event_id"],
        quote.get("player_id"),
        quote.get("stat_id"),
        quote.get("period_id") or "game",
        quote.get("bookmaker_id"),
        quote.get("line"),
        side_id,
    )


def _opposite_side_index(quotes):
    return {_market_key(quote, quote["side_id"]): quote.get("odds") for quote in quotes}


def no_vig_probability(quote, opposite_index):
    """The book's own two-way price for this side at this line; None when the other side is missing."""
    other_side = {"over": "under", "under": "over"}.get(quote.get("side_id"))
    this_prob = feat.american_to_probability(quote.get("odds"))
    other_prob = feat.american_to_probability(
        opposite_index.get(_market_key(quote, other_side))
    )
    if this_prob is None or other_prob is None:
        return None
    return this_prob / (this_prob + other_prob)


def _consensus_key(quote):
    return (
        quote["event_id"],
        quote.get("player_id"),
        quote.get("stat_id"),
        quote.get("period_id") or "game",
        quote.get("line"),
    )


def consensus_over_probabilities(quotes, opposite_index=None):
    """Mean no-vig P(over) across the books quoting both sides, keyed by market and line."""
    opposite_index = (
        opposite_index if opposite_index is not None else _opposite_side_index(quotes)
    )
    by_market = defaultdict(list)
    for quote in quotes:
        if quote.get("side_id") != "over":
            continue
        probability = no_vig_probability(quote, opposite_index)
        if probability is not None:
            by_market[_consensus_key(quote)].append(probability)
    return {key: sum(values) / len(values) for key, values in by_market.items()}


def _plausible_fair_over(quote):
    """SportsGameOdds' fair P(over) for this quote's line, if it is near the book's own price."""
    fair = _matching_fair_probability(quote)
    implied = feat.american_to_probability(quote.get("odds"))
    if fair is None or implied is None or abs(fair - implied) > MAX_MARKET_GAP:
        return None
    return fair if quote.get("side_id") == "over" else 1.0 - fair


def market_over_probabilities(quotes, opposite_index=None):
    """{market key: (P(over), derived)} for every quoted line.

    Two-sided lines use the consensus no-vig price (derived=False). A line quoted on one side
    only (books post "yes" only for touchdown props) uses, in order:
    - SportsGameOdds' fair price when it is for this exact line and within MAX_MARKET_GAP of
      the book's implied probability, or
    - a price derived from the nearest such line of the same player and stat through that
      stat's distribution.
    Both are flagged derived=True; lines with neither are left out.
    """
    consensus = consensus_over_probabilities(quotes, opposite_index)
    markets = {key: (probability, False) for key, probability in consensus.items()}
    for quote in quotes:
        key = _consensus_key(quote)
        if key not in markets:
            fair_over = _plausible_fair_over(quote)
            if fair_over is not None:
                markets[key] = (fair_over, True)

    references = defaultdict(list)
    for (event_id, player_id, stat_id, period_id, line), (
        probability,
        _derived,
    ) in markets.items():
        references[(event_id, player_id, stat_id, period_id)].append(
            (line, probability)
        )
    for quote in quotes:
        key = _consensus_key(quote)
        if key in markets or key[4] is None:
            continue
        candidates = references.get(key[:4])
        if not candidates:
            continue
        reference_line, reference_over = min(
            candidates, key=lambda c: abs(c[0] - key[4])
        )
        derived = ladder_over_probability(
            key[2], reference_line, reference_over, key[4]
        )
        if derived is not None:
            markets[key] = (derived, True)
    return markets


def _matching_fair_probability(quote):
    # SportsGameOdds prices fairOdds at its own consensus line, which can differ from this book's line.
    fair_line = quote.get("fair_line")
    if fair_line is None or fair_line != quote.get("line"):
        return None
    return feat.american_to_probability(quote.get("fair_odds"))


def current_week_window(now=None):
    """Wednesday 08:00 UTC to the next Wednesday, so US Tuesday-night games stay in their own week."""
    now = (now or datetime.now(timezone.utc)) - timedelta(hours=8)
    start = (now - timedelta(days=(now.weekday() - 2) % 7)).replace(
        hour=8, minute=0, second=0, microsecond=0
    )
    return start, start + timedelta(days=7)


def _starts_in_window(event, start, end):
    # The provider's date filters weren't enough on their own, so each event's start is checked here.
    status = event.get("status") if isinstance(event, dict) else None
    starts_at = status.get("startsAt") if isinstance(status, dict) else None
    if not isinstance(starts_at, str):
        return False
    try:
        starts = datetime.fromisoformat(starts_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    if starts.tzinfo is None:
        starts = starts.replace(tzinfo=timezone.utc)
    return (
        start <= starts < end
        and not status.get("finalized")
        and not status.get("cancelled")
    )


class PlayerPropService:
    def __init__(
        self,
        client=None,
        history=None,
        cache_ttl_seconds=600,
        predictor=None,
        stats_provider=None,
    ):
        self.client = client if client is not None else SportsGameOddsClient()
        self.history = history if history is not None else HistoryStore()
        self.predictor = predictor if predictor is not None else Predictor()
        # Supplies player box-score history (player_stats.PlayerStatsProvider); without it, or
        # without trained prop weights, probabilities come from the market alone.
        self.stats_provider = stats_provider
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache = {}
        self._lock = threading.Lock()
        self.refreshed_at = {}  # league -> when its props were last loaded

    def load_player_props(self, league="nfl"):
        """Fetch upcoming props for a league, retaining quote snapshots for training."""
        if league not in LEAGUE_IDS:
            raise ValueError(f"Unsupported player-prop league: {league}")

        with self._lock:  # overlapping requests wait for one load instead of repeating it
            now = time.monotonic()
            cached = self._cache.get(league)
            if cached and now - cached[0] < self.cache_ttl_seconds:
                return list(cached[1])

            log.info("Started player-prop load league=%s", league)
            week_start, week_end = current_week_window()
            events = self.client.events(
                league_id=LEAGUE_IDS[league],
                limit=100,
                finalized=False,
                starts_after=week_start,
                starts_before=week_end,
            )
            fetched = len(events)
            # Games already under way are left out: their live prices are not pre-game bets.
            earliest = datetime.now(timezone.utc)
            events = [
                event for event in events if _starts_in_window(event, earliest, week_end)
            ]
            log.info(
                "Kept %d of %d event(s) still to start this week league=%s",
                len(events),
                fetched,
                league,
            )
            captured_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            quotes = parse_player_prop_quotes(
                events, league=league, captured_at=captured_at
            )
            if not quotes:
                log.warning(
                    "No player-prop quotes league=%s (events=%d)", league, len(events)
                )
            # Quarter and half quotes are not used for training.
            self.history.save_player_prop_snapshots(
                [quote for quote in quotes if quote["period_id"] in FULL_GAME_PERIODS]
            )

            if fetched:  # no events at all may be a failed request, so try again next time
                self._cache[league] = (now, quotes)
            self.refreshed_at[league] = datetime.now(timezone.utc)
            log.info("Loaded %d player-prop quote(s) league=%s", len(quotes), league)
            return list(quotes)

    def ranked_player_props(
        self, league="nfl", bookmaker_id=None, periods=FULL_GAME_PERIODS
    ):
        """Return the best-value quote per market, ordered by probability of hitting, highest first.

        The market price is the book's own no-vig price; when the book quotes one side only, it is
        the other books' consensus at that line, or else a price derived from the player's nearest
        two-sided line (market_derived). Quotes with neither, and quotes whose estimate disagrees
        with the market price by more than MAX_MARKET_GAP, are dropped.
        """
        quotes = self.load_player_props(league)
        opposite_index = _opposite_side_index(quotes)
        markets = market_over_probabilities(quotes, opposite_index)
        model = self._model_context(league, markets)
        best = {}
        skipped = {"one_sided": 0, "market_gap": 0}
        for quote in quotes:
            if (quote.get("bookmaker_id") or "").lower() in EXCLUDED_BOOKMAKERS:
                continue
            if (
                bookmaker_id
                and (quote.get("bookmaker_id") or "").lower() != bookmaker_id.lower()
            ):
                continue
            if periods and (quote.get("period_id") or "game") not in periods:
                continue
            market_probability = no_vig_probability(quote, opposite_index)
            derived = False
            if market_probability is None:
                over, derived = markets.get(_consensus_key(quote), (None, False))
                if over is None:
                    skipped["one_sided"] += 1
                    continue
                market_probability = (
                    over if quote.get("side_id") == "over" else 1.0 - over
                )
            probability = self._hit_probability(quote, market_probability, model)
            if abs(probability - market_probability) > MAX_MARKET_GAP:
                skipped["market_gap"] += 1
                log.debug(
                    "Dropped prop odd_id=%s book=%s probability=%.3f market=%.3f",
                    quote["odd_id"],
                    quote.get("bookmaker_id"),
                    probability,
                    market_probability,
                )
                continue
            expected_value = probability * american_to_decimal(quote["odds"]) - 1
            key = (quote["event_id"], quote["odd_id"])
            current = best.get(key)
            if current is None or (expected_value, probability) > (
                current["expected_value"],
                current["probability"],
            ):
                best[key] = {
                    **quote,
                    "probability": probability,
                    "market_probability": market_probability,
                    "market_derived": derived,
                    "expected_value": expected_value,
                }
        ranked = sorted(best.values(), key=lambda q: q["probability"], reverse=True)
        log.info(
            "Ranked %d player prop(s) league=%s; dropped one_sided=%d market_gap=%d",
            len(ranked),
            league,
            skipped["one_sided"],
            skipped["market_gap"],
        )
        return ranked

    def _model_context(self, league, markets):
        """Inputs for the trained prop model, or None when it is off (no weights or no stats history)."""
        if self.stats_provider is None or not self.predictor.has_weights(
            feat.PLAYER_PROP_BET_TYPE
        ):
            return None
        return {
            "index": self.stats_provider.index(league),
            "markets": markets,
            "over_probabilities": {},
            "now": datetime.now(timezone.utc),
        }

    def _model_over_probability(self, quote, model):
        if (quote.get("period_id") or "game") != "game":
            return None  # The model and box-score history are full-game only.
        key = _consensus_key(quote)
        cache = model["over_probabilities"]
        if key not in cache:
            cache[key] = None
            market_over, derived = model["markets"].get(key, (None, False))
            # Only games completed before kickoff (or now, if kickoff is unknown) feed the features.
            before = min(
                parse_time(quote.get("starts_at")) or model["now"], model["now"]
            )
            inputs = market_over is not None and prop_inputs(
                model["index"],
                quote.get("player_name"),
                quote.get("team_id"),
                quote.get("opponent_team_id"),
                quote.get("stat_id"),
                quote.get("line"),
                before,
            )
            if inputs:
                features = feat.player_prop_hit_features(
                    {
                        **inputs,
                        "market_over_probability": market_over,
                        "market_derived": derived,
                    }
                )
                if features is not None:
                    cache[key] = self.predictor.predict_probability(
                        feat.PLAYER_PROP_BET_TYPE, features
                    )
        return cache[key]

    def _hit_probability(self, quote, market_probability, model=None):
        if model is not None:
            over = self._model_over_probability(quote, model)
            if over is not None:
                return over if quote.get("side_id") == "over" else 1.0 - over
        # No model, or not enough history for this player/stat: use consensus fair odds when
        # priced at this exact line and close to the market price, otherwise the market price.
        fair = _matching_fair_probability(quote)
        if fair is not None and abs(fair - market_probability) <= MAX_MARKET_GAP:
            return fair
        return market_probability
