"""Capture player-prop snapshots shortly before kickoff; meant to run every 30 minutes.

The prop trainer uses the last snapshot before each kickoff, but snapshots are only saved
when props are loaded. Each run checks ESPN's schedule (free) and calls SportsGameOdds
only when:
- a game kicks off within --lead-minutes and nothing was captured in the last
  --min-gap-minutes (one capture per kickoff slot, close to the closing line), or
- a game is left in the current week (to Wednesday 08:00 UTC) and nothing was captured for --daily-gap-hours
  (a daily baseline).

    python tools/capture_props.py             # decide and capture
    python tools/capture_props.py --dry-run   # only report what it would do

Windows Task Scheduler (every 30 minutes, while you are logged on):

    schtasks /Create /TN "SportsBetAnalyzer Prop Capture" /SC MINUTE /MO 30 /F ^
      /TR "\"<repo>\\.venv\\Scripts\\pythonw.exe\" \"<repo>\\tools\\capture_props.py\""
    schtasks /Delete /TN "SportsBetAnalyzer Prop Capture" /F
"""

import argparse
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sports_bet_analyzer.espn_client import (
    ESPNClient,
    parse_games_from_scoreboard,
)
from sports_bet_analyzer.player_prop_service import (
    LEAGUE_IDS,
    PlayerPropService,
    current_week_window,
)
from sports_bet_analyzer.player_stats import parse_time
from sports_bet_analyzer.storage import HistoryStore

log = logging.getLogger("capture_props")

LEAD_MINUTES = 45
MIN_GAP_MINUTES = 25
DAILY_GAP_HOURS = 20


def capture_reason(
    kickoffs,
    last_capture,
    now,
    lead_minutes=LEAD_MINUTES,
    min_gap_minutes=MIN_GAP_MINUTES,
    daily_gap_hours=DAILY_GAP_HOURS,
):
    """Why to capture now ("kickoff ..." or "daily baseline"), or None to skip."""
    # Props are only loaded up to the end of this week, so later games cannot be captured yet.
    _, week_end = current_week_window(now)
    upcoming = sorted(k for k in kickoffs if now < k < week_end)
    if not upcoming:
        return None
    soon = [k for k in upcoming if k <= now + timedelta(minutes=lead_minutes)]
    if soon and (
        last_capture is None or last_capture <= now - timedelta(minutes=min_gap_minutes)
    ):
        return f"kickoff at {soon[0].isoformat()}"
    if last_capture is None or last_capture <= now - timedelta(hours=daily_gap_hours):
        return "daily baseline"
    return None


def upcoming_kickoffs(espn_client, store, league):
    """Kickoff times from ESPN's current scoreboard; the games are saved to keep history current."""
    raw = espn_client.scoreboard(league)
    if raw is None:
        return []
    games = parse_games_from_scoreboard(raw, league)
    for game in games:
        store.save_game_result(game)
    return [
        kickoff
        for game in games
        if not game.completed and (kickoff := parse_time(game.date))
    ]


def run(
    leagues, store, espn_client, prop_service, now=None, dry_run=False, **thresholds
):
    """Capture each league whose schedule calls for it; returns {league: reason or None}."""
    now = now or datetime.now(timezone.utc)
    decisions = {}
    for league in leagues:
        kickoffs = upcoming_kickoffs(espn_client, store, league)
        last = store.last_prop_capture(league)
        reason = capture_reason(
            kickoffs, parse_time(last) if last else None, now, **thresholds
        )
        decisions[league] = reason
        if reason is None:
            log.info(
                "Skipping league=%s: no kickoff within the window and captured at %s",
                league,
                last,
            )
            continue
        if dry_run:
            log.info("Would capture league=%s (%s)", league, reason)
            continue
        quotes = prop_service.load_player_props(league)
        log.info("Captured %d quote(s) league=%s (%s)", len(quotes), league, reason)
    return decisions


def main():
    parser = argparse.ArgumentParser(
        description="Capture player-prop snapshots before kickoff."
    )
    parser.add_argument("--db", default=str(ROOT / "sports_bet_analyzer.db"))
    parser.add_argument(
        "--leagues", nargs="+", default=list(LEAGUE_IDS), choices=list(LEAGUE_IDS)
    )
    parser.add_argument("--lead-minutes", type=int, default=LEAD_MINUTES)
    parser.add_argument("--min-gap-minutes", type=int, default=MIN_GAP_MINUTES)
    parser.add_argument("--daily-gap-hours", type=int, default=DAILY_GAP_HOURS)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report decisions without calling SportsGameOdds",
    )
    parser.add_argument("--log-file", default=str(ROOT / "logs" / "capture_props.log"))
    args = parser.parse_args()

    os.chdir(
        ROOT
    )  # Task Scheduler starts elsewhere; .env and relative paths live here.
    handlers = (
        [logging.StreamHandler()] if sys.stderr is not None else []
    )  # pythonw has no console
    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                args.log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
            )
        )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )

    store = HistoryStore(args.db)
    run(
        args.leagues,
        store,
        ESPNClient(),
        PlayerPropService(history=store),
        dry_run=args.dry_run,
        lead_minutes=args.lead_minutes,
        min_gap_minutes=args.min_gap_minutes,
        daily_gap_hours=args.daily_gap_hours,
    )


if __name__ == "__main__":
    main()
