"""Builds suggested parlays from game recommendations and player-prop quotes.

Legs always come from different games and are treated as independent.

Parlays are ranked by expected value rather than raw probability, so heavily juiced
or mispriced legs do not crowd out fairly priced ones, and no leg may appear in more
than MAX_LEG_REUSE of the returned parlays.
"""

import itertools
import math
import re
from dataclasses import dataclass, field

MIN_LEGS = 2
MAX_LEGS = 4
MAX_POOL = 10
MIN_PROP_PROBABILITY = 0.60
MAX_LEG_REUSE = 2


@dataclass
class ParlayLeg:
    leg_id: str
    source: str  # "game" | "prop"
    kind: str  # "spread" | "moneyline" | "total" | "prop"
    description: str
    matchup: str
    probability: float
    odds: int
    teams: frozenset
    stat_id: str | None = None


@dataclass
class Parlay:
    legs: list
    probability: float
    decimal_odds: float
    american_odds: int
    expected_value: float
    notes: list = field(default_factory=list)


def normalize_team(value):
    value = re.sub(r"_(NFL|NCAAF)$", "", value or "", flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _team_match(a, b):
    if not a or not b:
        return False
    if a == b:
        return True
    return min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a))


def american_to_decimal(odds):
    return 1 + (odds / 100 if odds > 0 else 100 / -odds)


def decimal_to_american(decimal_odds):
    if decimal_odds >= 2:
        return round((decimal_odds - 1) * 100)
    return round(-100 / (decimal_odds - 1))


def leg_from_recommendation(rec):
    """Convert a PredictionResult into a leg; None when it has no usable price."""
    if rec.odds is None or not 0 < rec.probability < 1:
        return None
    home, away = normalize_team(rec.home_team_name), normalize_team(rec.away_team_name)
    return ParlayLeg(
        leg_id=f"game:{rec.game_id}:{rec.bet_type}",
        source="game",
        kind=rec.bet_type,
        description=rec.selection,
        matchup=f"{rec.away_team_name} @ {rec.home_team_name}",
        probability=rec.probability,
        odds=int(rec.odds),
        teams=frozenset(t for t in (home, away) if t),
    )


def leg_from_prop(quote):
    """Convert a ranked player-prop quote into a leg; None when below the probability bar."""
    probability, odds = quote.get("probability"), quote.get("odds")
    if (
        odds is None
        or probability is None
        or probability < MIN_PROP_PROBABILITY
        or probability >= 1
    ):
        return None
    team = normalize_team(quote.get("team_id"))
    opponent = normalize_team(quote.get("opponent_team_id"))
    side = quote.get("side_id")
    stat = str(quote.get("stat_id", "")).replace("_", " ")
    period = quote.get("period_id") or "game"
    period_label = "" if period == "game" else f" ({period.upper()})"
    return ParlayLeg(
        leg_id=f"prop:{quote['event_id']}:{quote['odd_id']}",
        source="prop",
        kind="prop",
        description=f"{quote['player_name']} {str(side).title()} {quote['line']} {stat}{period_label}",
        matchup=f"{quote.get('team_id') or ''} vs {quote.get('opponent_team_id') or ''}".strip(),
        probability=probability,
        odds=int(odds),
        teams=frozenset(t for t in (team, opponent) if t),
        stat_id=quote.get("stat_id"),
    )


def same_game(a, b):
    if a.source == b.source:  # one provider's names compare exactly (Iowa, Iowa State)
        return bool(a.teams & b.teams)
    return any(_team_match(x, y) for x in a.teams for y in b.teams)


def _allowed(legs):
    return not any(same_game(a, b) for a, b in itertools.combinations(legs, 2))


def leg_expected_value(leg):
    return leg.probability * american_to_decimal(leg.odds) - 1


def _limit_leg_reuse(parlays, limit, max_reuse):
    chosen, uses = [], {}
    for parlay in parlays:
        if len(chosen) == limit:
            break
        if any(uses.get(leg.leg_id, 0) >= max_reuse for leg in parlay.legs):
            continue
        chosen.append(parlay)
        for leg in parlay.legs:
            uses[leg.leg_id] = uses.get(leg.leg_id, 0) + 1
    return chosen


def build_parlays(legs, leg_count=3, limit=5, max_leg_reuse=MAX_LEG_REUSE):
    """Return the highest expected-value valid parlays of exactly leg_count legs."""
    if not MIN_LEGS <= leg_count <= MAX_LEGS:
        raise ValueError(f"leg_count must be between {MIN_LEGS} and {MAX_LEGS}")
    unique = {leg.leg_id: leg for leg in legs}
    pool = sorted(
        unique.values(),
        key=lambda leg: (leg_expected_value(leg), leg.probability),
        reverse=True,
    )[:MAX_POOL]

    parlays = []
    for combo in itertools.combinations(pool, leg_count):
        if not _allowed(combo):
            continue
        probability = math.prod(leg.probability for leg in combo)
        decimal_odds = math.prod(american_to_decimal(leg.odds) for leg in combo)
        notes = [
            "DraftKings line availability and parlay eligibility are not verified; confirm in the sportsbook."
        ]
        parlays.append(
            Parlay(
                legs=list(combo),
                probability=probability,
                decimal_odds=decimal_odds,
                american_odds=decimal_to_american(decimal_odds),
                expected_value=probability * decimal_odds - 1,
                notes=notes,
            )
        )
    parlays.sort(key=lambda p: (p.expected_value, p.probability), reverse=True)
    return _limit_leg_reuse(parlays, limit, max_leg_reuse)
