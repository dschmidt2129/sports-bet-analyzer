"""Player box-score history from ESPN: grades prop outcomes and builds as-of-date prop features.

Each SportsGameOdds stat is mapped to ESPN box-score keys, games are indexed per player,
and every lookup takes a `before` time so features never include the game being predicted
or anything after it. P(stat > line) comes from a per-stat distribution: Poisson for
counts, Gamma for yardage-like stats.
"""

import logging
import math
import re
import time
import unicodedata
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from sports_bet_analyzer.parlay import _team_match, normalize_team

log = logging.getLogger(__name__)

MIN_GAMES = 3
RECENT_GAMES = 3
RECENT_WEIGHT = 0.25
MAX_EVENT_LOOKAHEAD = timedelta(days=9)
CV_PRIOR_GAMES = 6

# SportsGameOdds stat_id -> [(ESPN box-score category, key, sign)], summed.
STAT_SOURCES = {
    "receiving_receptions": [("receiving", "receptions", 1)],
    "receiving_yards": [("receiving", "receivingYards", 1)],
    "receiving_longestReception": [("receiving", "longReception", 1)],
    "rushing_yards": [("rushing", "rushingYards", 1)],
    "rushing_attempts": [("rushing", "rushingAttempts", 1)],
    "rushing_longestRush": [("rushing", "longRushing", 1)],
    "passing_yards": [("passing", "passingYards", 1)],
    "passing_touchdowns": [("passing", "passingTouchdowns", 1)],
    "passing_completions": [("passing", "completions", 1)],
    "passing_attempts": [("passing", "passingAttempts", 1)],
    "passing_interceptions": [("passing", "interceptions", 1)],
    "rushing+receiving_yards": [
        ("rushing", "rushingYards", 1),
        ("receiving", "receivingYards", 1),
    ],
    "passing+rushing_yards": [
        ("passing", "passingYards", 1),
        ("rushing", "rushingYards", 1),
    ],
    # Passing touchdowns are not the player's own touchdowns for anytime-TD props.
    "touchdowns": [
        ("rushing", "rushingTouchdowns", 1),
        ("receiving", "receivingTouchdowns", 1),
        ("kickReturns", "kickReturnTouchdowns", 1),
        ("puntReturns", "puntReturnTouchdowns", 1),
        ("defensive", "defensiveTouchdowns", 1),
    ],
    "defense_sacks": [("defensive", "sacks", 1)],
    "defense_combinedTackles": [("defensive", "totalTackles", 1)],
    "defense_soloTackles": [("defensive", "soloTackles", 1)],
    "defense_assistedTackles": [
        ("defensive", "totalTackles", 1),
        ("defensive", "soloTackles", -1),
    ],
    "defense_interceptions": [("interceptions", "interceptions", 1)],
    "kicking_totalPoints": [("kicking", "totalKickingPoints", 1)],
    "fieldGoals_made": [("kicking", "fieldGoalsMade", 1)],
    "extraPoints_kicksMade": [("kicking", "extraPointsMade", 1)],
}

# Continuous, right-skewed stats use a Gamma with this default coefficient of variation;
# everything else in STAT_SOURCES is a count modelled as Poisson.
GAMMA_DEFAULT_CV = {
    "receiving_yards": 0.75,
    "rushing_yards": 0.7,
    "passing_yards": 0.35,
    "rushing+receiving_yards": 0.6,
    "passing+rushing_yards": 0.35,
    "receiving_longestReception": 0.6,
    "rushing_longestRush": 0.6,
    "kicking_totalPoints": 0.5,
}

_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_name(name):
    text = (
        unicodedata.normalize("NFKD", name or "")
        .encode("ascii", "ignore")
        .decode()
        .lower()
    )
    tokens = re.findall(r"[a-z0-9]+", text.replace("'", "").replace("’", ""))
    if len(tokens) > 2:
        tokens = [t for t in tokens if t not in _NAME_SUFFIXES]
    return "".join(tokens)


def parse_time(value):
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def season_start(moment):
    year = moment.year if moment.month >= 8 else moment.year - 1
    return datetime(year, 8, 1, tzinfo=timezone.utc)


# --- Box scores -------------------------------------------------------------------------


def _box_values(keys, values):
    """{key: number}; compound keys like 'completions/passingAttempts' split into parts."""
    parsed = {}
    for key, raw in zip(keys or (), values or ()):
        for separator in ("/", "-"):
            if separator in key:
                parts = str(raw).split(separator)
                for sub_key, sub_value in zip(key.split(separator), parts):
                    parsed[sub_key] = _number(sub_value)
                break
        else:
            parsed[key] = _number(raw)
    return {k: v for k, v in parsed.items() if v is not None}


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def stat_values(categories):
    """SportsGameOdds stat values for one athlete's {category: {key: value}} box-score lines."""
    values = {}
    for stat_id, sources in STAT_SOURCES.items():
        total, found = 0.0, False
        for category, key, sign in sources:
            value = categories.get(category, {}).get(key)
            if value is not None:
                total += sign * value
                found = True
        if found:
            values[stat_id] = total
    return values


def parse_box_score(summary):
    """Appearances and stat rows from an ESPN game summary; None unless the game is final."""
    if not isinstance(summary, dict):
        return None
    try:
        competition = summary["header"]["competitions"][0]
        teams = summary["boxscore"]["players"]
    except (KeyError, IndexError, TypeError):
        return None
    if not competition.get("status", {}).get("type", {}).get("completed") or not teams:
        return None
    game_date = competition.get("date")
    if parse_time(game_date) is None:
        return None
    team_keys = [
        normalize_team((t.get("team") or {}).get("displayName")) for t in teams
    ]
    team_rows = _team_rows(competition, summary["boxscore"].get("teams") or [])

    athletes = {}
    for team_entry, team_key in zip(teams, team_keys):
        opponent_key = next((k for k in team_keys if k != team_key), "")
        for category in team_entry.get("statistics") or []:
            for line in category.get("athletes") or []:
                athlete = line.get("athlete") or {}
                athlete_id = athlete.get("id")
                if not athlete_id:
                    continue
                entry = athletes.setdefault(
                    str(athlete_id),
                    {
                        "player_name": athlete.get("displayName") or "",
                        "team_key": team_key,
                        "opponent_key": opponent_key,
                        "categories": {},
                    },
                )
                entry["categories"][category.get("name")] = _box_values(
                    category.get("keys"), line.get("stats")
                )

    appearances, stats = [], []
    for athlete_id, entry in athletes.items():
        appearances.append(
            {
                "athlete_id": athlete_id,
                "player_name": entry["player_name"],
                "team_key": entry["team_key"],
                "opponent_key": entry["opponent_key"],
            }
        )
        for stat_id, value in stat_values(entry["categories"]).items():
            stats.append({"athlete_id": athlete_id, "stat_id": stat_id, "value": value})
    return {
        "game_date": game_date,
        "neutral_site": bool(competition.get("neutralSite", False)),
        "teams": team_rows,
        "appearances": appearances,
        "stats": stats,
    }


def _team_rows(competition, box_teams):
    """Per-team score and offensive totals for one game."""
    competitors = {
        str((c.get("team") or {}).get("id") or c.get("id")): c
        for c in competition.get("competitors") or []
    }
    rows = []
    for entry in box_teams:
        team = entry.get("team") or {}
        team_id = str(team.get("id") or "")
        if not team_id:
            continue
        stats = {
            s.get("name"): s.get("displayValue") for s in entry.get("statistics") or []
        }
        competitor = competitors.get(team_id, {})
        rows.append(
            {
                "team_id": team_id,
                "team_key": normalize_team(team.get("displayName")),
                "home_away": competitor.get("homeAway") or entry.get("homeAway"),
                "points": _number(competitor.get("score")),
                "total_yards": _number(stats.get("totalYards")),
                "plays": _number(stats.get("totalOffensivePlays"))
                or _estimated_plays(stats),
                "turnovers": _number(stats.get("turnovers")),
            }
        )
    for row in rows:
        row["opponent_key"] = next(
            (other["team_key"] for other in rows if other is not row), ""
        )
    return rows


def _estimated_plays(stats):
    """Rushes plus pass attempts, for box scores (college) that omit totalOffensivePlays.

    College football counts sacks as rushes, so this matches its official play count.
    """
    rushes = _number(stats.get("rushingAttempts"))
    attempts = re.split(r"[/-]", str(stats.get("completionAttempts") or ""))
    passes = _number(attempts[1]) if len(attempts) == 2 else None
    return rushes + passes if rushes is not None and passes is not None else None


class _RosterNames:
    """Full names for athlete ids: team rosters first (one call per team), then single-athlete lookups."""

    def __init__(self, espn_client, league):
        self.espn_client = espn_client
        self.league = league
        self._teams = set()
        self._names = {}

    def lookup(self, team_id, athlete_id):
        if athlete_id not in self._names and team_id not in self._teams:
            self._teams.add(team_id)
            raw = self.espn_client.team_roster(self.league, team_id)
            groups = raw.get("athletes") if isinstance(raw, dict) else None
            for group in groups if isinstance(groups, list) else []:
                items = (
                    group.get("items")
                    if isinstance(group, dict) and "items" in group
                    else [group]
                )
                for item in items:
                    if isinstance(item, dict) and item.get("id"):
                        self._names[str(item["id"])] = item.get("fullName") or item.get(
                            "displayName"
                        )
        if athlete_id not in self._names:
            raw = self.espn_client.athlete(self.league, athlete_id)
            self._names[athlete_id] = (
                (raw.get("fullName") or raw.get("displayName"))
                if isinstance(raw, dict)
                else None
            )
        return self._names[athlete_id]


def add_participation(espn_client, league, game_id, box_score, names):
    """Add players who played without recording a stat, so their props grade as zero, not void.

    Returns False when a roster could not be read, so the game is retried on a later sync.
    """
    known = {a["athlete_id"] for a in box_score["appearances"]}
    for team in box_score["teams"]:
        roster = espn_client.game_roster(league, game_id, team["team_id"])
        entries = roster.get("entries") if isinstance(roster, dict) else None
        if not isinstance(entries, list):
            return False
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or entry.get("didNotPlay")
                or entry.get("playerId") is None
            ):
                continue
            athlete_id = str(entry["playerId"])
            if athlete_id in known:
                continue
            name = names.lookup(team["team_id"], athlete_id)
            if not name:
                log.debug(
                    "No name for athlete_id=%s game_id=%s; leaving them out",
                    athlete_id,
                    game_id,
                )
                continue
            box_score["appearances"].append(
                {
                    "athlete_id": athlete_id,
                    "player_name": name,
                    "team_key": team["team_key"],
                    "opponent_key": team["opponent_key"],
                }
            )
            known.add(athlete_id)
    return True


# A game this long past kickoff should be final even if the live refresh never saw it end.
FINAL_AFTER = timedelta(hours=5)


def sync_box_scores(espn_client, store, league, participation=True, now=None):
    """Fetch box scores (and, with participation, game rosters) not yet stored; returns games added."""
    now = now or datetime.now(timezone.utc)
    synced = store.synced_box_score_game_ids(league, with_participation=participation)
    pending = [
        g
        for g in store.games_for_box_scores(league, now - FINAL_AFTER)
        if g["game_id"] not in synced
    ]
    names = _RosterNames(espn_client, league)
    added = 0
    for game in pending:
        game_id = game["game_id"]
        box_score = parse_box_score(espn_client.summary(league, game_id))
        if box_score is None:
            log.log(
                logging.WARNING if game.get("completed") else logging.DEBUG,
                "No final box score for league=%s game_id=%s; will retry next sync",
                league,
                game_id,
            )
            continue
        with_rosters = participation and add_participation(
            espn_client, league, game_id, box_score, names
        )
        store.save_box_score(league, game_id, box_score, participation=with_rosters)
        added += 1
    log.info(
        "Synced %d of %d pending box score(s) league=%s", added, len(pending), league
    )
    return added


# --- Distributions ----------------------------------------------------------------------


def _regularized_lower_gamma(a, x):
    """P(a, x), the regularized lower incomplete gamma function."""
    if x <= 0:
        return 0.0
    log_prefix = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        denominator = a
        for _ in range(1000):
            denominator += 1
            term *= x / denominator
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        return min(1.0, total * math.exp(log_prefix))
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return max(0.0, 1.0 - math.exp(log_prefix) * h)


def over_probability(stat_id, mean, cv, line):
    """P(stat > line) under the stat's distribution, clipped away from 0 and 1."""
    if mean is None or line is None:
        return None
    if mean <= 0:
        probability = 0.0
    elif stat_id in GAMMA_DEFAULT_CV:
        if line <= 0:
            probability = 1.0
        else:
            shape = 1.0 / max(cv, 0.05) ** 2
            probability = 1.0 - _regularized_lower_gamma(shape, line * shape / mean)
    else:
        # Poisson: P(X > line) = P(X >= floor(line) + 1) = P(k, mean).
        k = math.floor(line) + 1
        probability = 1.0 if k <= 0 else _regularized_lower_gamma(k, mean)
    return min(max(probability, 0.001), 0.999)


def implied_mean(stat_id, line, over, cv=None):
    """The mean at which the stat's distribution gives P(stat > line) == over (bisection)."""
    if stat_id not in STAT_SOURCES or line is None or over is None:
        return None
    cv = cv if cv is not None else GAMMA_DEFAULT_CV.get(stat_id)
    target = min(max(over, 0.002), 0.998)
    low, high = 1e-6, max(abs(line), 1.0) * 100
    for _ in range(200):
        middle = (low + high) / 2
        if over_probability(stat_id, middle, cv, line) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def ladder_over_probability(stat_id, reference_line, reference_over, line):
    """Price a line from the market's no-vig price at another line of the same player and stat.

    Used for one-sided markets (e.g. 2+ touchdowns, quoted "yes" only), where the vig cannot
    be removed directly: the reference line fixes the distribution's mean.
    """
    mean = implied_mean(stat_id, reference_line, reference_over)
    if mean is None:
        return None
    return over_probability(stat_id, mean, GAMMA_DEFAULT_CV.get(stat_id), line)


# --- As-of-date index -------------------------------------------------------------------


class _Series:
    """Values sorted by time with prefix sums, for averages over [start, end)."""

    def __init__(self, points):
        points = sorted(points)
        self.times = [t for t, _ in points]
        self.prefix = [0.0]
        for _, value in points:
            self.prefix.append(self.prefix[-1] + value)

    def mean(self, start, end):
        lo, hi = bisect_left(self.times, start), bisect_left(self.times, end)
        return (
            ((self.prefix[hi] - self.prefix[lo]) / (hi - lo), hi - lo)
            if hi > lo
            else (None, 0)
        )


class PlayerStatsIndex:
    def __init__(self, appearances, stats):
        self._values = defaultdict(dict)
        for row in stats:
            self._values[(row["game_id"], str(row["athlete_id"]))][row["stat_id"]] = (
                float(row["value"])
            )

        self._by_name = defaultdict(list)
        self._games = {}
        team_totals = defaultdict(float)
        game_teams = defaultdict(set)
        for row in appearances:
            when = parse_time(row["game_date"])
            if when is None:
                continue
            athlete_id = str(row["athlete_id"])
            app = (
                when,
                row["game_id"],
                athlete_id,
                row["team_key"],
                row["opponent_key"],
            )
            self._by_name[normalize_name(row["player_name"])].append(app)
            game_teams[row["game_id"]].update(
                k for k in (row["team_key"], row["opponent_key"]) if k
            )
            self._games[row["game_id"]] = when
            for stat_id, value in self._values.get(
                (row["game_id"], athlete_id), {}
            ).items():
                team_totals[
                    (row["game_id"], row["team_key"], row["opponent_key"], stat_id)
                ] += value
        for apps in self._by_name.values():
            apps.sort()
        self._game_teams = {
            game_id: frozenset(keys) for game_id, keys in game_teams.items()
        }

        allowed, everyone = defaultdict(list), defaultdict(list)
        for (game_id, _team, opponent, stat_id), total in team_totals.items():
            when = self._games[game_id]
            allowed[(opponent, stat_id)].append((when, total))
            everyone[stat_id].append((when, total))
        self._allowed = {key: _Series(points) for key, points in allowed.items()}
        self._league = {key: _Series(points) for key, points in everyone.items()}

    @classmethod
    def from_store(cls, store, league):
        appearances, stats = store.player_game_history(league)
        return cls(appearances, stats)

    def game_for_event(self, team_keys, after):
        """(game_id, kickoff) of the first game between these teams within the lookahead window."""
        candidates = [
            (when, game_id)
            for game_id, when in self._games.items()
            if after < when <= after + MAX_EVENT_LOOKAHEAD
            and _same_teams(self._game_teams[game_id], team_keys)
        ]
        if not candidates:
            return None
        when, game_id = min(candidates)
        return game_id, when

    def actual_value(self, game_id, player_name, stat_id, team_keys=None):
        """The player's stat in that game; None when they did not appear (books void those bets)."""
        if stat_id not in STAT_SOURCES:
            return None
        for _when, app_game, athlete_id, team_key, _opp in self._by_name.get(
            normalize_name(player_name), ()
        ):
            if app_game == game_id and (
                not team_keys or any(_team_match(team_key, k) for k in team_keys)
            ):
                return self._values.get((game_id, athlete_id), {}).get(stat_id, 0.0)
        return None

    def profile(self, player_name, stat_id, before, team_key=None, opponent_key=None):
        """Season/recent form for one stat from games strictly before `before`; None if too few games."""
        if stat_id not in STAT_SOURCES:
            return None
        start = season_start(before)
        apps = [
            a
            for a in self._by_name.get(normalize_name(player_name), ())
            if start <= a[0] < before
        ]
        athletes = {a[2] for a in apps}
        if len(athletes) > 1 and team_key:
            athletes = {a[2] for a in apps if _team_match(a[3], team_key)}
            apps = [a for a in apps if a[2] in athletes]
        if len(athletes) != 1 or len(apps) < MIN_GAMES:
            return None

        values = [self._values.get((a[1], a[2]), {}).get(stat_id, 0.0) for a in apps]
        season_avg = sum(values) / len(values)
        last3_avg = sum(values[-RECENT_GAMES:]) / len(values[-RECENT_GAMES:])
        return {
            "games": len(values),
            "season_avg": season_avg,
            "last3_avg": last3_avg,
            "cv": self._cv(stat_id, values, season_avg),
            "opponent_factor": self._opponent_factor(
                stat_id, opponent_key, start, before
            ),
        }

    def _cv(self, stat_id, values, mean):
        default = GAMMA_DEFAULT_CV.get(stat_id)
        if default is None or mean <= 0 or len(values) < 2:
            return default
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        player_cv = math.sqrt(variance) / mean
        n = len(values)
        return (n * player_cv + CV_PRIOR_GAMES * default) / (n + CV_PRIOR_GAMES)

    def _opponent_factor(self, stat_id, opponent_key, start, before):
        """How much more (positive) or less of this stat the opponent allows than an average team."""
        if not opponent_key:
            return 0.0
        series = self._allowed.get((opponent_key, stat_id))
        if series is None:
            matches = [
                s
                for (team, sid), s in self._allowed.items()
                if sid == stat_id and _team_match(team, opponent_key)
            ]
            # "iowa" fits both Iowa and Iowa State; stay neutral rather than guess.
            series = matches[0] if len(matches) == 1 else None
        league = self._league.get(stat_id)
        if series is None or league is None:
            return 0.0
        allowed, games = series.mean(start, before)
        average, _ = league.mean(start, before)
        if allowed is None or games < 2 or not average:
            return 0.0
        return allowed / average - 1.0


def _same_teams(game_teams, event_teams):
    return len(event_teams) == 2 and all(
        any(_team_match(g, e) for g in game_teams) for e in event_teams
    )


def prop_inputs(index, player_name, team_id, opponent_team_id, stat_id, line, before):
    """Stat-model inputs for P(over) on one prop as of `before`; None when unsupported or too little history."""
    profile = index.profile(
        player_name,
        stat_id,
        before,
        team_key=normalize_team(team_id) or None,
        opponent_key=normalize_team(opponent_team_id) or None,
    )
    if profile is None:
        return None
    projection = (1 - RECENT_WEIGHT) * profile["season_avg"] + RECENT_WEIGHT * profile[
        "last3_avg"
    ]
    return {
        "season_avg": profile["season_avg"],
        "last3_avg": profile["last3_avg"],
        "opponent_factor": profile["opponent_factor"],
        "stat_over_probability": over_probability(
            stat_id, projection, profile["cv"], line
        ),
    }


class PlayerStatsProvider:
    """Keeps box scores synced from ESPN and serves a fresh index, at most once per refresh window."""

    def __init__(self, espn_client, store, refresh_seconds=6 * 3600):
        self.espn_client = espn_client
        self.store = store
        self.refresh_seconds = refresh_seconds
        self._cache = {}

    def index(self, league):
        cached = self._cache.get(league)
        now = time.monotonic()
        if cached and now - cached[0] < self.refresh_seconds:
            return cached[1]
        try:
            sync_box_scores(self.espn_client, self.store, league)
        except (
            Exception
        ):  # A failed sync should not stop props from loading on stored history.
            log.warning(
                "Box-score sync failed league=%s; using stored history",
                league,
                exc_info=True,
            )
        index = PlayerStatsIndex.from_store(self.store, league)
        self._cache[league] = (now, index)
        return index
