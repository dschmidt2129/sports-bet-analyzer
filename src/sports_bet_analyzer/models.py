"""Plain data structures shared across the ESPN client, feature engineering, and predictor."""

from dataclasses import dataclass, field


@dataclass
class TeamStats:
    team_id: str
    name: str
    points_per_game: float = 0.0
    points_allowed_per_game: float = 0.0
    yards_per_play: float = 0.0
    yards_allowed_per_play: float = 0.0
    turnover_margin: float = 0.0
    win_pct: float = 0.0
    fpi: float | None = None


@dataclass
class OddsLine:
    provider: str
    home_spread: float | None = None
    over_under: float | None = None
    home_moneyline: int | None = None
    away_moneyline: int | None = None
    home_spread_odds: int | None = None
    away_spread_odds: int | None = None
    over_odds: int | None = None
    under_odds: int | None = None


@dataclass
class PlayerPropStat:
    player_id: str
    name: str
    team_id: str
    stat_name: str
    season_avg: float = 0.0
    last3_avg: float = 0.0


@dataclass
class Game:
    game_id: str
    league: str
    date: str
    home_team: TeamStats
    away_team: TeamStats
    week: int | None = None
    odds: OddsLine | None = None
    completed: bool = False
    home_score: int | None = None
    away_score: int | None = None
    props: list = field(default_factory=list)
    neutral_site: bool = False


@dataclass
class PredictionResult:
    game_id: str
    bet_type: str  # "spread" | "moneyline" | "total" | "prop"
    selection: str
    probability: float
    reasoning: str
    home_team_name: str = ""
    away_team_name: str = ""
    odds: int | None = None
