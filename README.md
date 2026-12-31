# Sports Bet Analyzer

A React web interface for high-confidence NFL and college football bet
recommendations. A Python FastAPI backend retains the existing ESPN integration,
SQLite history, and prediction logic.

> **Informational use only.** This tool does not place bets, guarantee
> outcomes, or constitute financial advice. Sports betting involves risk;
> bet only what you can afford to lose, and check your local laws and age
> requirements before wagering.

## Architecture

- `frontend/` contains the React + TypeScript + Vite UI.
- `src/sports_bet_analyzer/api.py` exposes recommendations at
  `/api/recommendations?league=all|nfl|college-football`.
- `player_prop_service.py` fetches and caches sportsbook player-prop quotes from
  SportsGameOdds at `/api/player-props?league=nfl`.
- `parlay.py` builds suggested 2–4 leg parlays from game picks and player props
  at `/api/parlays?league=all|nfl|college-football`. See
  [Suggested parlays](#suggested-parlays).
- `storage.py` records timestamped player-prop quotes and eventual outcomes in
  `player_prop_snapshots` for future model training.
- `recommendation_service.py` coordinates the existing ESPN client, predictor,
  recommender, and SQLite history store.
- `espn_client.py` fetches ESPN scores, team stats, odds, and FPI ratings.
- `tools/train_offline.py` trains model weights from the locally cached game
  history. Training dependencies stay out of the runtime API.

## Run the backend

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m uvicorn sports_bet_analyzer.api:app --app-dir src --reload
```

The API is available at `http://127.0.0.1:8000`; its interactive docs are at
`http://127.0.0.1:8000/docs`. Do not expose an unencrypted API
port directly to the public internet. For a separately hosted web UI, set
`ALLOWED_ORIGINS` to a comma-separated list of its exact origins.

To enable player props, put your SportsGameOdds API key in the project-root
`.env` file. It is ignored by Git and loaded automatically when the backend
starts. The key is optional; without it, `/api/player-props` returns an empty
list and the rest of the API continues to work. To recreate the local file from
the template in PowerShell:

```powershell
Copy-Item .env.example .env
```

Then replace the blank `SPORTSGAMEODDS_API_KEY` value in `.env`. An environment
variable already set by the shell takes precedence over the file.

Player-prop responses are cached for ten minutes to match the free tier's update
cadence and reduce API usage. Full-game quotes are saved with capture timestamps
for training; quarter and half quotes are not stored.

Choose **Most likely (65%+)** in the NFL player props tab to see only props with at
least a 65% chance to hit. It has no edge requirement, so each prop also shows its
expected gain or loss per bet at the listed odds; likely props often lose money.

### Expected gain or loss

The average result per bet, as a percentage of the stake, if the same bet were made
many times and the estimated hit probability were right:

`hit probability × decimal odds − 1`

For example, a $100 bet at -250 with a 68% chance to hit wins $40 68% of the time
(+$27.20 on average) and loses $100 32% of the time (−$32.00), so it shows
**Exp. loss 4.8%**. At -250 a bet must hit about 71.4% of the time to break even.

- **Exp. loss**: the odds pay too little for the estimated chance, even if the bet
  is likely to win. This is common because sportsbooks build their cut into the odds.
- **Exp. gain**: the odds pay more than the estimated chance requires. The figure is
  only as good as the probability estimate, so treat a small gain as break-even.
- Parlay cards show the same figure as "Expected loss per bet" or "Expected gain per
  bet". Losses tend to be larger there because the book's cut compounds with each leg.

## Suggested parlays

`/api/parlays` combines priced game picks and player props (props need a
SportsGameOdds key) into the highest expected-value parlays for each size from 2
to 4 legs, returned together in `parlays_by_legs` so the UI can switch sizes
without another request. Game recommendations and player props are each cached
for ten minutes, so repeated parlay requests do not re-call ESPN or SportsGameOdds.

Player-prop probabilities are checked against the market before use:

- A prop needs both the over and the under at the same book and line; its
  market probability is that book's no-vig price. One-sided markets are dropped.
- SportsGameOdds `fairOdds` are used only when priced at the quote's own line
  (`fairOverUnder`); otherwise the book's no-vig price is used.
- A model estimate more than 15 points from the book's no-vig price is dropped
  as bad data.
- Bovada and ESPN BET props are never suggested; their prices still count toward the market
  consensus.
- Only full-game props are ranked by default; quarter and half props are
  labelled with their period when included.
- No leg appears in more than two of the returned parlays.
- Parlays with a negative expected value are still listed; the UI shows the
  expected gain or loss on each card.

- Suggested parlays only combine legs from different games to avoid same-game
  combinations DraftKings may reject; combined odds are the product of the legs'
  decimal odds.
- DraftKings line availability and parlay eligibility are not verified. Confirm
  the current lines and accepted combination in the sportsbook before wagering.
- Game picks and props come from different providers, so they are matched to the
  same game by normalized team names.
- Parlay prop legs require a currently available DraftKings quote. SportsGameOdds
  does not report DraftKings Same Game Parlay eligibility, so a suggested prop
  combination may still be rejected by the sportsbook.

## Run the web UI

```bash
cd frontend
npm install
npm run dev
```

For local browser development, Vite proxies `/api` requests to
`http://127.0.0.1:8000`. Set `VITE_API_BASE_URL` only when the backend is at a
different address.

## Backfilling history

The backend persists snapshots as it refreshes current games. To catch the
history up on earlier weeks, run:

```bash
python tools/backfill_history.py --league nfl --start-week 1 --end-week 3
```

Repeat with `--league college-football` for NCAA Football. The default range is
regular-season week 1 through the league's typical max week.
Backfilling stores completed game results only; ESPN does not provide the
historical weekly team stats needed to create reliable training snapshots.

## Training the model

Requires completed games in the SQLite history database:

```bash
python tools/train_offline.py --league nfl
```

This updates the specified league's bias and feature weights in
`src/sports_bet_analyzer/model_weights/spread.json`, which `predictor.py` loads.
Restart a running service after training so its cached weights are refreshed.
Run the command separately for each league; training one does not overwrite the
other. Leagues without a trained spread model use the cold-start estimate.

The spread model is trained on top of the market: it predicts
`logit(p) = logit(p_market) + bias + weights · features`, where `p_market` is the
no-vig price of the spread, so the weights learn only a correction to the market.
Its model entry has `"offset": "market_logit"`; the recommender passes the live
market's logit and uses the result as is rather than blending it with the market
again. Without spread prices for a game it makes no spread pick.

Training is gated on held-out games: the latest 25% of game days are held out,
and the model trained on the earlier games must beat what the app would use
without it, the cold-start estimate (season stats and FPI), on log loss and
Brier score. Both are scored as the recommender shows them: the model as is,
cold start blended 60/40 with the market's cover probability; games with no
cold-start estimate count as the market, since the app makes no spread pick for
them. If the model wins, the league
is refit on every game and written with its held-out `metrics` (`market`,
`cold_start` and `model`); if not, the league's entry is removed so the service
falls back to cold start. With fewer
than `--min-test-samples` (default 30) held-out games nothing is changed.

The market's cover probability is the no-vig price of each game's closing
spread. Games store both sides' spread prices with the line they were quoted at,
and on each run (unless `--no-sync`) the trainer fetches the closing line and
prices from ESPN's core odds for completed games it has not fetched before;
games still without prices count as 50%. Pushes are left out of training and
scoring, since a push refunds both sides.

The spread fit is L2-regularized on standardized features (weights are saved on
the raw feature scale), and the bias is shrunk too, so a strong penalty returns
the market's own price. The strength is chosen from a grid (0.001 to 100) by log
loss on the latest days of the training games, never the held-out games, and is
saved as `metrics.l2`; pass `--l2` to fix it instead. A model shrunk to the
market never shows the 4% edge a pick needs, which is the intended result when
the stats carry no edge over the line.
Existing spread files in the old `bias`/`weights` format
must be migrated by placing the model under `{"leagues": {"nfl": ...}}` (or
`"college-football"` as appropriate) before training or inference.
Training uses snapshots collected by the live service; legacy
snapshots without verified provenance are ignored.
Team snapshots record their capture time and are not overwritten by refreshes
for three days, preserving the first snapshot in that window.

The `home_field` feature is 1 for home games and 0 at neutral sites (international
games, bowls). Neutral-site flags come from ESPN and are filled in for older games
when box scores are synced or `backfill_history.py` is re-run; retrain afterwards
so `home_field` is learned separately from the bias.

Training rebuilds each team's season-to-date stats as of every game from stored
scores and ESPN box-score totals (points, yards per play, turnovers, record), so
no stat includes the game being predicted. It first syncs missing box scores
(`--no-sync` to skip). Live recommendations read the same stats from ESPN's
team-statistics endpoint. Yards per play and allowed stats are computed from its
season totals and opponent block, because ESPN does not report them directly.

### Player-prop model

```bash
python tools/train_player_props.py --league nfl
```

1. Syncs ESPN box scores and game rosters for finished games into
   `player_game_appearances` / `player_game_stats` (pass `--no-sync` to skip
   network calls). Games more than five hours past kickoff are fetched even if
   the live refresh never saw them finish, and a final box score marks them
   completed.
2. Builds one example per (event, player, stat, line) from the last snapshot
   before kickoff, priced at the consensus no-vig P(over) across books quoting
   both sides of that line. A line quoted on one side only (e.g. 2+ touchdowns)
   is priced from the same player's nearest two-sided line through the stat's
   distribution, and flagged with the `derived_market` feature.
3. Grades each example from the final box score. Game rosters add players who
   played without recording a stat, so they grade as zero. Players marked "did
   not play" (void bets) and pushes are dropped. SportsGameOdds `score` is not used.
4. Builds features only from games before kickoff: a Poisson (counts) or Gamma
   (yardage) projection of P(over) from season and last-3 averages, recent trend,
   and how much of the stat the opponent allows.
5. Fits `logit(p) = logit(p_market) + b + w·features`, so the model learns only
   where the market is wrong.
6. Holds out the most recent game days and writes
   `model_weights/player_prop.json` only if the model beats the market's log loss
   and Brier score there (defaults: 1,000 examples, 300 held out).

Without that file the app prices props from the market. With it, the API syncs
box scores at most every six hours and applies the model to full-game props.

### Capturing prop prices before kickoff

Training only sees snapshots that were saved, and the useful one is the last
before kickoff. `tools/capture_props.py` checks ESPN's schedule, which is free.
It calls SportsGameOdds only when a game kicks off within 45 minutes (once per
kickoff slot), or once a day while games remain in the current week. Run it every 30
minutes, for example with Windows Task Scheduler:

```powershell
schtasks /Create /TN "SportsBetAnalyzer Prop Capture" /SC MINUTE /MO 30 /F `
  /TR '"<repo>\.venv\Scripts\pythonw.exe" "<repo>\tools\capture_props.py"'
schtasks /Delete /TN "SportsBetAnalyzer Prop Capture" /F   # to remove it
```

It logs to `logs/capture_props.log`; `--dry-run` reports decisions without
calling SportsGameOdds. Rerun `tools/train_player_props.py` weekly.

When trained weights are unavailable, recommendations use current scoring
stats and FPI blended with de-vigged market prices. This cold-start estimate is
a conservative heuristic, not a calibrated model; its weights and scoring
scales should be evaluated with walk-forward historical data before relying on
its probabilities.

## Data source limitations

ESPN's API is public but unofficial and undocumented; endpoints and query
parameters may change without notice. The client logs request failures and
returns empty results so an unavailable endpoint does not crash the service.
