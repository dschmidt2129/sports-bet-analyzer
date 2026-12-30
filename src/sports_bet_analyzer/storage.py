"""Local SQLite history store so the model can accumulate its own season data."""

import logging
import sqlite3
from contextlib import closing

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    league TEXT NOT NULL,
    week INTEGER,
    date TEXT,
    home_team_id TEXT,
    away_team_id TEXT,
    home_score INTEGER,
    away_score INTEGER,
    home_spread REAL,
    over_under REAL,
    completed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS team_stat_snapshots (
    league TEXT NOT NULL,
    team_id TEXT NOT NULL,
    as_of_week INTEGER NOT NULL,
    points_per_game REAL,
    points_allowed_per_game REAL,
    yards_per_play REAL,
    yards_allowed_per_play REAL,
    turnover_margin REAL,
    win_pct REAL,
    fpi REAL,
    source TEXT NOT NULL DEFAULT 'legacy',
    captured_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (league, team_id, as_of_week)
);

CREATE TABLE IF NOT EXISTS player_prop_snapshots (
    event_id TEXT NOT NULL,
    league TEXT NOT NULL,
    odd_id TEXT NOT NULL,
    player_id TEXT NOT NULL,
    player_name TEXT NOT NULL,
    team_id TEXT,
    stat_id TEXT NOT NULL,
    period_id TEXT NOT NULL,
    side_id TEXT NOT NULL,
    bookmaker_id TEXT NOT NULL,
    line REAL,
    odds INTEGER,
    fair_odds INTEGER,
    season_avg REAL,
    last3_avg REAL,
    opponent_defense_ypp_allowed REAL,
    actual_value REAL,
    over_hit INTEGER,
    source TEXT NOT NULL DEFAULT 'sportsgameodds',
    captured_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, odd_id, bookmaker_id, captured_at)
);
CREATE INDEX IF NOT EXISTS idx_player_prop_training
    ON player_prop_snapshots (league, stat_id, over_hit);

-- ESPN box scores: who appeared in each completed game, and their prop-relevant stats.
-- A player who appeared but has no row for a stat recorded zero of it.
CREATE TABLE IF NOT EXISTS player_game_appearances (
    league TEXT NOT NULL,
    game_id TEXT NOT NULL,
    game_date TEXT NOT NULL,
    athlete_id TEXT NOT NULL,
    player_name TEXT NOT NULL,
    team_key TEXT NOT NULL,
    opponent_key TEXT NOT NULL,
    PRIMARY KEY (game_id, athlete_id)
);
CREATE TABLE IF NOT EXISTS player_game_stats (
    game_id TEXT NOT NULL,
    athlete_id TEXT NOT NULL,
    stat_id TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (game_id, athlete_id, stat_id)
);
CREATE TABLE IF NOT EXISTS box_score_syncs (
    game_id TEXT PRIMARY KEY,
    league TEXT NOT NULL,
    synced_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    participation INTEGER NOT NULL DEFAULT 0
);
-- Per-game team totals from box scores, used to rebuild as-of-week team stats for training.
CREATE TABLE IF NOT EXISTS team_game_stats (
    game_id TEXT NOT NULL,
    team_id TEXT NOT NULL,
    total_yards REAL,
    plays REAL,
    turnovers REAL,
    PRIMARY KEY (game_id, team_id)
);
"""

# Columns added after the first release; missing ones are added on open.
_ADDED_COLUMNS = {
    # Spread prices are stored with the line they were quoted at; closing_odds_synced marks games
    # whose closing line and prices were fetched from ESPN's core odds after the game finished.
    "games": {
        "neutral_site": "INTEGER",
        "home_spread_odds": "INTEGER",
        "away_spread_odds": "INTEGER",
        "closing_odds_synced": "INTEGER NOT NULL DEFAULT 0",
    },
    "player_prop_snapshots": {
        "starts_at": "TEXT",
        "opponent_team_id": "TEXT",
        "fair_line": "REAL",
    },
    "box_score_syncs": {"participation": "INTEGER NOT NULL DEFAULT 0"},
}


class HistoryStore:
    def __init__(self, db_path="sports_bet_analyzer.db"):
        self.db_path = db_path
        log.info("Opening history store at %s", db_path)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript(SCHEMA)
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(team_stat_snapshots)")
            }
            if "source" not in columns:
                conn.execute(
                    "ALTER TABLE team_stat_snapshots ADD COLUMN source TEXT NOT NULL DEFAULT 'legacy'"
                )
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(team_stat_snapshots)")
            }
            if "captured_at" not in columns:
                conn.execute(
                    "ALTER TABLE team_stat_snapshots ADD COLUMN captured_at TEXT"
                )
                conn.execute(
                    """
                    UPDATE team_stat_snapshots
                    SET captured_at = CASE
                        WHEN source = 'live' THEN CURRENT_TIMESTAMP
                        ELSE '1970-01-01 00:00:00'
                    END
                    WHERE captured_at IS NULL
                    """
                )
            for table, added in _ADDED_COLUMNS.items():
                existing = {
                    row[1] for row in conn.execute(f"PRAGMA table_info({table})")
                }
                for column, column_type in added.items():
                    if column not in existing:
                        conn.execute(
                            f"ALTER TABLE {table} ADD COLUMN {column} {column_type}"
                        )
            conn.commit()

    def save_game_result(self, game):
        log.debug(
            "Saving game result game_id=%s completed=%s", game.game_id, game.completed
        )
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO games (
                    game_id, league, week, date, home_team_id, away_team_id,
                    home_score, away_score, home_spread, over_under, completed, neutral_site,
                    home_spread_odds, away_spread_odds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    home_score=excluded.home_score,
                    away_score=excluded.away_score,
                    home_spread=CASE WHEN games.closing_odds_synced = 1 THEN games.home_spread
                        ELSE COALESCE(excluded.home_spread, games.home_spread) END,
                    -- Prices follow the line they came with, so a new line never keeps stale prices.
                    home_spread_odds=CASE
                        WHEN games.closing_odds_synced = 1 OR excluded.home_spread IS NULL THEN games.home_spread_odds
                        ELSE excluded.home_spread_odds END,
                    away_spread_odds=CASE
                        WHEN games.closing_odds_synced = 1 OR excluded.home_spread IS NULL THEN games.away_spread_odds
                        ELSE excluded.away_spread_odds END,
                    over_under=COALESCE(excluded.over_under, games.over_under),
                    completed=excluded.completed,
                    neutral_site=excluded.neutral_site
                """,
                (
                    game.game_id,
                    game.league,
                    game.week,
                    game.date,
                    game.home_team.team_id,
                    game.away_team.team_id,
                    game.home_score,
                    game.away_score,
                    game.odds.home_spread if game.odds else None,
                    game.odds.over_under if game.odds else None,
                    int(game.completed),
                    int(game.neutral_site),
                    game.odds.home_spread_odds if game.odds else None,
                    game.odds.away_spread_odds if game.odds else None,
                ),
            )
            conn.commit()

    def save_team_stat_snapshot(
        self, league, team_stats, as_of_week, source="unverified"
    ):
        log.debug(
            "Saving team stat snapshot league=%s team_id=%s week=%s",
            league,
            team_stats.team_id,
            as_of_week,
        )
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO team_stat_snapshots (
                    league, team_id, as_of_week, points_per_game, points_allowed_per_game,
                    yards_per_play, yards_allowed_per_play, turnover_margin, win_pct, fpi,
                    source, captured_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(league, team_id, as_of_week) DO UPDATE SET
                    points_per_game=excluded.points_per_game,
                    points_allowed_per_game=excluded.points_allowed_per_game,
                    yards_per_play=excluded.yards_per_play,
                    yards_allowed_per_play=excluded.yards_allowed_per_play,
                    turnover_margin=excluded.turnover_margin,
                    win_pct=excluded.win_pct,
                    fpi=excluded.fpi,
                    source=excluded.source,
                    captured_at=excluded.captured_at
                WHERE datetime(team_stat_snapshots.captured_at) <= datetime('now', '-3 days')
                """,
                (
                    league,
                    team_stats.team_id,
                    as_of_week,
                    team_stats.points_per_game,
                    team_stats.points_allowed_per_game,
                    team_stats.yards_per_play,
                    team_stats.yards_allowed_per_play,
                    team_stats.turnover_margin,
                    team_stats.win_pct,
                    team_stats.fpi,
                    source,
                ),
            )
            conn.commit()

    def completed_games(self, league):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM games WHERE league = ? AND completed = 1", (league,)
            ).fetchall()
            log.debug("Loaded %d completed game(s) for league=%s", len(rows), league)
            return [dict(row) for row in rows]

    def team_stat_snapshot(self, league, team_id, after, before, source=None):
        """The newest snapshot captured in [after, before), both UTC datetimes.

        Week numbers are not used: ESPN restarts them at 1 for the postseason.
        """
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            query = """
                SELECT * FROM team_stat_snapshots
                WHERE league = ? AND team_id = ?
                    AND datetime(captured_at) >= datetime(?) AND datetime(captured_at) < datetime(?)
            """
            params = [
                league,
                team_id,
                after.strftime("%Y-%m-%d %H:%M:%S"),
                before.strftime("%Y-%m-%d %H:%M:%S"),
            ]
            if source is not None:
                query += " AND source = ?"
                params.append(source)
            query += " ORDER BY captured_at DESC LIMIT 1"
            row = conn.execute(query, params).fetchone()
            if row is None:
                log.debug(
                    "No stat snapshot found league=%s team_id=%s before=%s",
                    league,
                    team_id,
                    before,
                )
            return dict(row) if row else None

    def save_player_prop_snapshot(self, prop):
        """Save one bookmaker quote and its available model features/outcome."""
        actual_value = prop.get("actual_value")
        line = prop.get("line")
        side_id = prop["side_id"]
        over_hit = None
        if actual_value is not None and line is not None and actual_value != line:
            if side_id == "over":
                over_hit = int(actual_value > line)
            elif side_id == "under":
                over_hit = int(actual_value < line)

        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO player_prop_snapshots (
                    event_id, league, odd_id, player_id, player_name, team_id, opponent_team_id,
                    stat_id, period_id, side_id, bookmaker_id, line, odds, fair_odds, fair_line,
                    season_avg, last3_avg, opponent_defense_ypp_allowed,
                    actual_value, over_hit, source, starts_at, captured_at
                ) VALUES (
                    :event_id, :league, :odd_id, :player_id, :player_name, :team_id, :opponent_team_id,
                    :stat_id, :period_id, :side_id, :bookmaker_id, :line, :odds, :fair_odds, :fair_line,
                    :season_avg, :last3_avg, :opponent_defense_ypp_allowed,
                    :actual_value, :over_hit, :source, :starts_at, COALESCE(:captured_at, CURRENT_TIMESTAMP)
                )
                ON CONFLICT(event_id, odd_id, bookmaker_id, captured_at) DO UPDATE SET
                    line=excluded.line,
                    odds=excluded.odds,
                    fair_odds=excluded.fair_odds,
                    fair_line=excluded.fair_line,
                    opponent_team_id=COALESCE(excluded.opponent_team_id, player_prop_snapshots.opponent_team_id),
                    starts_at=COALESCE(excluded.starts_at, player_prop_snapshots.starts_at),
                    season_avg=COALESCE(excluded.season_avg, player_prop_snapshots.season_avg),
                    last3_avg=COALESCE(excluded.last3_avg, player_prop_snapshots.last3_avg),
                    opponent_defense_ypp_allowed=COALESCE(
                        excluded.opponent_defense_ypp_allowed,
                        player_prop_snapshots.opponent_defense_ypp_allowed
                    ),
                    actual_value=COALESCE(excluded.actual_value, player_prop_snapshots.actual_value),
                    over_hit=COALESCE(excluded.over_hit, player_prop_snapshots.over_hit)
                """,
                {
                    "opponent_team_id": None,
                    "fair_line": None,
                    "starts_at": None,
                    "season_avg": None,
                    "last3_avg": None,
                    "opponent_defense_ypp_allowed": None,
                    "actual_value": None,
                    **prop,
                    "over_hit": over_hit,
                    "source": prop.get("source", "sportsgameodds"),
                    "captured_at": prop.get("captured_at"),
                },
            )
            conn.commit()

    def player_prop_training_rows(self, league):
        """Full-game prop quotes for training; outcomes are graded from box scores, not stored here."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT event_id, player_id, player_name, team_id, opponent_team_id, stat_id,
                    period_id, side_id, bookmaker_id, line, odds, starts_at, captured_at
                FROM player_prop_snapshots
                WHERE league = ? AND period_id = 'game' AND line IS NOT NULL AND odds IS NOT NULL
                ORDER BY captured_at
                """,
                (league,),
            ).fetchall()
            return [dict(row) for row in rows]

    def last_prop_capture(self, league):
        """The newest captured_at among saved prop snapshots for the league, as stored (or None)."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT MAX(captured_at) FROM player_prop_snapshots WHERE league = ?",
                (league,),
            ).fetchone()
            return row[0] if row else None

    def synced_box_score_game_ids(self, league, with_participation=False):
        """Games whose box score is stored; with_participation limits it to those with roster data."""
        query = "SELECT game_id FROM box_score_syncs WHERE league = ?"
        if with_participation:
            query += " AND participation = 1"
        with closing(sqlite3.connect(self.db_path)) as conn:
            return {row[0] for row in conn.execute(query, (league,))}

    def games_for_box_scores(self, league, started_before):
        """Completed games, plus games that kicked off before `started_before` but were never marked final."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM games WHERE league = ?
                    AND (completed = 1 OR (date IS NOT NULL AND datetime(date) <= datetime(?)))
                ORDER BY date
                """,
                (league, started_before.strftime("%Y-%m-%d %H:%M:%S")),
            ).fetchall()
            return [dict(row) for row in rows]

    def save_box_score(self, league, game_id, box_score, participation=False):
        """Store one game's appearances and stats (see player_stats.parse_box_score) and mark it synced.

        A final box score also marks the game completed with its score, which repairs games the
        live refresh last saw in progress.
        """
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO player_game_appearances (
                    league, game_id, game_date, athlete_id, player_name, team_key, opponent_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        league,
                        game_id,
                        box_score["game_date"],
                        a["athlete_id"],
                        a["player_name"],
                        a["team_key"],
                        a["opponent_key"],
                    )
                    for a in box_score["appearances"]
                ],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO player_game_stats (game_id, athlete_id, stat_id, value) VALUES (?, ?, ?, ?)",
                [
                    (game_id, s["athlete_id"], s["stat_id"], s["value"])
                    for s in box_score["stats"]
                ],
            )
            teams = box_score.get("teams") or []
            conn.executemany(
                """
                INSERT OR REPLACE INTO team_game_stats (game_id, team_id, total_yards, plays, turnovers)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        game_id,
                        t["team_id"],
                        t.get("total_yards"),
                        t.get("plays"),
                        t.get("turnovers"),
                    )
                    for t in teams
                ],
            )
            scores = {t.get("home_away"): t.get("points") for t in teams}
            conn.execute(
                """
                UPDATE games SET neutral_site = ?, completed = 1,
                    home_score = COALESCE(?, home_score), away_score = COALESCE(?, away_score)
                WHERE game_id = ?
                """,
                (
                    int(bool(box_score.get("neutral_site"))),
                    scores.get("home"),
                    scores.get("away"),
                    game_id,
                ),
            )
            conn.execute(
                "INSERT OR REPLACE INTO box_score_syncs (game_id, league, participation) VALUES (?, ?, ?)",
                (game_id, league, int(participation)),
            )
            conn.commit()

    def games_missing_closing_odds(self, league):
        """Completed games whose closing line and spread prices have not been fetched yet."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return [
                row[0]
                for row in conn.execute(
                    "SELECT game_id FROM games WHERE league = ? AND completed = 1 AND closing_odds_synced = 0 "
                    "ORDER BY date",
                    (league,),
                )
            ]

    def save_closing_odds(self, game_id, odds):
        """Store a finished game's closing line and spread prices (odds may be None) and mark it fetched.

        The line and both prices are replaced together; without a closing line the stored line is kept.
        """
        with closing(sqlite3.connect(self.db_path)) as conn:
            if odds is not None and odds.home_spread is not None:
                conn.execute(
                    """
                    UPDATE games SET home_spread = ?, home_spread_odds = ?, away_spread_odds = ?,
                        over_under = COALESCE(?, over_under)
                    WHERE game_id = ?
                    """,
                    (
                        odds.home_spread,
                        odds.home_spread_odds,
                        odds.away_spread_odds,
                        odds.over_under,
                        game_id,
                    ),
                )
            conn.execute(
                "UPDATE games SET closing_odds_synced = 1 WHERE game_id = ?", (game_id,)
            )
            conn.commit()

    def team_game_history(self, league):
        """Completed games with per-team box-score totals where synced (None where not)."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT g.game_id, g.date, g.week, g.home_team_id, g.away_team_id, g.home_score, g.away_score,
                    g.home_spread, g.home_spread_odds, g.away_spread_odds, g.neutral_site,
                    h.total_yards AS home_yards, h.plays AS home_plays, h.turnovers AS home_turnovers,
                    a.total_yards AS away_yards, a.plays AS away_plays, a.turnovers AS away_turnovers
                FROM games g
                LEFT JOIN team_game_stats h ON h.game_id = g.game_id AND h.team_id = g.home_team_id
                LEFT JOIN team_game_stats a ON a.game_id = g.game_id AND a.team_id = g.away_team_id
                WHERE g.league = ? AND g.completed = 1 AND g.home_score IS NOT NULL AND g.away_score IS NOT NULL
                ORDER BY g.date
                """,
                (league,),
            ).fetchall()
            return [dict(row) for row in rows]

    def player_game_history(self, league):
        """Return (appearances, stats) rows for every synced game in the league."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            appearances = conn.execute(
                "SELECT * FROM player_game_appearances WHERE league = ?", (league,)
            ).fetchall()
            stats = conn.execute(
                """
                SELECT s.game_id, s.athlete_id, s.stat_id, s.value FROM player_game_stats s
                JOIN player_game_appearances a ON a.game_id = s.game_id AND a.athlete_id = s.athlete_id
                WHERE a.league = ?
                """,
                (league,),
            ).fetchall()
            return [dict(row) for row in appearances], [dict(row) for row in stats]
