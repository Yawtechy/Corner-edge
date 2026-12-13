"""Settings for the home-favourite first-half corner model."""
import datetime as dt
import os

# Leagues on Football-Data.co.uk that carry corner counts (HC, AC).
LEAGUES = {
    "E0": "England Premier League", "E1": "England Championship", "E2": "England League One",
    "E3": "England League Two", "SC0": "Scotland Premiership",
    "D1": "Germany Bundesliga", "D2": "Germany 2. Bundesliga",
    "SP1": "Spain La Liga", "SP2": "Spain Segunda",
    "I1": "Italy Serie A", "I2": "Italy Serie B",
    "F1": "France Ligue 1", "F2": "France Ligue 2",
    "N1": "Netherlands Eredivisie", "B1": "Belgium Pro League",
    "P1": "Portugal Liga", "T1": "Turkey Super Lig", "G1": "Greece Super League",
}

FIRST_SEASON = 2016                      # 2016/17 onwards
FD_SEASON_URL = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"
FD_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

TOTALCORNER_URL = "https://api.totalcorner.com/v1/match/schedule"
TOTALCORNER_TOKEN = os.environ.get("TOTALCORNER_TOKEN", "").strip()
TOTALCORNER_DAYS_BACK = 3                # requests per run = days looked back

# Model and selection rules
TRAIN_MAX_ODDS = 1.75                    # matches used to train
PICK_MAX_ODDS = 1.40                     # your rule: home favourite 1.01-1.40
NEAR_MISS_MAX_ODDS = 1.50                # shown greyed out for reference
MIN_HISTORY = 5                          # previous home/away games needed
EWM_SPAN = 12                            # weighting of recent form
TIERS = [(0.88, "A"), (0.85, "B"), (0.80, "C")]
DEFAULT_FH_FACTOR = 0.84                 # first-half prob = full-time prob x factor
FH_PRIOR_WEIGHT = 200                    # how slowly real 1H data overrides the default
DAYS_AHEAD = 4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
FIRSTHALF_CSV = os.path.join(ROOT, "data", "firsthalf.csv")
ALIASES_JSON = os.path.join(ROOT, "data", "aliases.json")
OUT_DIR = os.path.join(ROOT, "docs", "data")


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    return today.year if today.month >= 7 else today.year - 1
