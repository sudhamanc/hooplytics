"""
Minimal client for ESPN's public NBA JSON endpoints.

Replaces nba_api: stats.nba.com and cdn.nba.com block requests from cloud
providers (including AWS Lambda), while ESPN's endpoints answer normally.

These endpoints are unofficial and undocumented, so every response is parsed
defensively and cached briefly to keep request volume low.
"""

import os
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import httpx

SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
STANDINGS = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
WEB = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
SEARCH = "https://site.web.api.espn.com/apis/search/v2"

# ESPN labels a season by the year it ends: 2026 means 2025-26.
# Classification uses the last complete season by default, because games played
# is a model feature and a partial season would push every player down a tier.
STATS_SEASON = int(os.getenv("NBA_STATS_SEASON", "2026"))

_client = httpx.Client(
    timeout=15,
    follow_redirects=True,
    headers={"User-Agent": "Mozilla/5.0 (compatible; hooplytics/1.0)"},
)
_cache: Dict[str, Tuple[float, Any]] = {}


def _get(url: str, params: Optional[dict] = None, ttl: int = 60) -> Any:
    """GET a JSON document, caching it for `ttl` seconds."""
    key = url + "?" + "&".join(f"{k}={v}" for k, v in sorted((params or {}).items()))
    hit = _cache.get(key)
    if hit and hit[0] > time.time():
        return hit[1]
    response = _client.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    _cache[key] = (time.time() + ttl, data)
    return data


def normalize_name(name: str) -> str:
    """Lowercase, strip diacritics (Jokić -> jokic) and periods for name matching."""
    nfd = unicodedata.normalize("NFD", name)
    stripped = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return " ".join(stripped.replace(".", "").lower().split())


def season_label(espn_year: int) -> str:
    """2026 -> '2025-26'."""
    return f"{espn_year - 1}-{str(espn_year)[-2:]}"


def current_season_label() -> str:
    """Season in progress today (NBA seasons start in October)."""
    now = datetime.now()
    end_year = now.year + 1 if now.month >= 10 else now.year
    return season_label(end_year)


STATS_SEASON_LABEL = season_label(STATS_SEASON)


# --------------------------------------------------------------------------- teams

def get_teams() -> List[dict]:
    data = _get(f"{SITE}/teams", ttl=86400)
    teams = []
    for entry in data["sports"][0]["leagues"][0]["teams"]:
        t = entry["team"]
        teams.append({
            "id": t["id"],
            "full_name": t["displayName"],
            "abbreviation": t["abbreviation"],
            "nickname": t.get("name", ""),
            "location": t.get("location", ""),
        })
    return teams


def find_team(name: str) -> Optional[dict]:
    """Match a team by abbreviation, full name, nickname, then partial name."""
    query = name.strip().lower()
    teams = get_teams()
    for key in ("abbreviation", "full_name", "nickname"):
        for t in teams:
            if t[key].lower() == query:
                return t
    for t in teams:
        if query in t["full_name"].lower() or t["nickname"].lower() in query:
            return t
    return None


def get_roster(team_id: str) -> List[str]:
    data = _get(f"{SITE}/teams/{team_id}/roster", ttl=3600)
    return [a["displayName"] for a in data.get("athletes", []) if a.get("displayName")]


# --------------------------------------------------------------------- scoreboard

def get_scoreboard() -> List[dict]:
    """Today's games: ids, team names, scores and status text."""
    data = _get(f"{SITE}/scoreboard", ttl=30)
    games = []
    for event in data.get("events", []):
        comp = event["competitions"][0]
        sides = {}
        for c in comp["competitors"]:
            sides[c["homeAway"]] = {
                "id": c["team"]["id"],
                "teamName": c["team"].get("name", ""),
                "fullName": c["team"]["displayName"],
                "teamTricode": c["team"].get("abbreviation", ""),
                "score": int(c.get("score") or 0),
            }
        status = event.get("status", {}).get("type", {})
        games.append({
            "gameId": event["id"],
            "homeTeam": sides.get("home", {}),
            "awayTeam": sides.get("away", {}),
            "gameStatusText": status.get("shortDetail") or status.get("description", ""),
            "state": status.get("state", ""),
        })
    return games


# ---------------------------------------------------------------------- standings

def get_standings() -> List[dict]:
    data = _get(STANDINGS, ttl=300)
    rows = []
    for conf in data.get("children", []):
        conference = "East" if "East" in conf["name"] else "West"
        for entry in conf["standings"]["entries"]:
            stats = {s["name"]: s for s in entry["stats"]}
            def val(k, default=0.0):
                return stats.get(k, {}).get("value", default)
            rows.append({
                "TeamName": entry["team"]["displayName"],
                "Abbreviation": entry["team"].get("abbreviation", ""),
                "Conference": conference,
                "WINS": int(val("wins")),
                "LOSSES": int(val("losses")),
                "WinPCT": round(float(val("winPercent")), 3),
                "GamesBehind": stats.get("gamesBehind", {}).get("displayValue", "-"),
                "PlayoffSeed": int(val("playoffSeed", 99)),
                "Streak": stats.get("streak", {}).get("displayValue", ""),
            })
    rows.sort(key=lambda r: (r["Conference"], r["PlayoffSeed"]))
    return rows


# -------------------------------------------------------------- player statistics

# Model feature -> ESPN byathlete stat name
_FEATURE_MAP = {
    "GP": "gamesPlayed",
    "MIN": "avgMinutes",
    "PTS": "avgPoints",
    "FG_PCT": "fieldGoalPct",
    "FG3_PCT": "threePointFieldGoalPct",
    "FT_PCT": "freeThrowPct",
    "REB": "avgRebounds",
    "AST": "avgAssists",
    "STL": "avgSteals",
    "BLK": "avgBlocks",
    "TOV": "avgTurnovers",
    "PF": "avgFouls",
}
_PCT_FEATURES = {"FG_PCT", "FG3_PCT", "FT_PCT"}


def get_season_player_stats(season: int = STATS_SEASON) -> Dict[str, dict]:
    """
    Per-game averages for every player in a regular season, keyed by
    normalized name. Values use nba_api's feature names and scales
    (percentages as 0-1 fractions) so the classifier sees the same inputs it
    was trained on. PLUS_MINUS is added separately (see add_plus_minus).
    """
    players: Dict[str, dict] = {}
    page, pages = 1, 1
    while page <= pages:
        data = _get(f"{WEB}/statistics/byathlete", params={
            "region": "us", "lang": "en", "contentorigin": "espn",
            "isqualified": "false", "limit": 1000, "page": page,
            "season": season, "seasontype": 2,
        }, ttl=3600)
        pages = data.get("pagination", {}).get("pages", 1)
        names_by_cat = {c["name"]: c["names"] for c in data.get("categories", [])}
        for a in data.get("athletes", []):
            raw = {}
            for cat in a.get("categories", []):
                for stat_name, value in zip(names_by_cat.get(cat["name"], []), cat.get("values", [])):
                    raw[stat_name] = value
            row = {}
            for feature, espn_name in _FEATURE_MAP.items():
                value = float(raw.get(espn_name) or 0.0)
                row[feature] = value / 100 if feature in _PCT_FEATURES else value
            athlete = a["athlete"]
            row.update({
                "id": athlete["id"],
                "PLAYER_NAME": athlete["displayName"],
                "TEAM_ABBREVIATION": athlete.get("teamShortName", "N/A"),
            })
            players[normalize_name(athlete["displayName"])] = row
        page += 1
    return players


def _plus_minus_per_game(athlete_id: str, games_played: float, season: int) -> float:
    if not games_played:
        return 0.0
    data = _get(f"{CORE}/seasons/{season}/types/2/athletes/{athlete_id}/statistics", ttl=3600)
    for cat in data.get("splits", {}).get("categories", []):
        for stat in cat.get("stats", []):
            if stat.get("name") == "plusMinus":
                return float(stat.get("value") or 0.0) / games_played
    return 0.0


def add_plus_minus(rows: List[dict], season: int = STATS_SEASON) -> None:
    """Fill PLUS_MINUS (per game) on each row. ESPN only exposes it per player."""
    def fill(row):
        try:
            row["PLUS_MINUS"] = _plus_minus_per_game(row["id"], row["GP"], season)
        except Exception:
            row["PLUS_MINUS"] = 0.0
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fill, rows))


def find_player_row(name: str, players: Dict[str, dict]) -> Optional[dict]:
    """Exact normalized match first, then partial match."""
    key = normalize_name(name)
    if key in players:
        return players[key]
    for player_key, row in players.items():
        if key in player_key or player_key in key:
            return row
    return None


# ------------------------------------------------------------------ career stats

def search_player(name: str) -> Optional[Tuple[str, str]]:
    """Return (athlete_id, display_name) for the best NBA match, past or present."""
    data = _get(SEARCH, params={"limit": 10, "query": name}, ttl=86400)
    for group in data.get("results", []):
        if group.get("type") != "player":
            continue
        for item in group.get("contents", []):
            uid = item.get("uid", "")
            if "l:46" in uid:  # ESPN league id 46 = NBA
                return uid.split("a:")[-1], item.get("displayName", name)
    return None


def get_career_averages(athlete_id: str) -> Optional[dict]:
    data = _get(f"{WEB}/athletes/{athlete_id}/stats", ttl=3600)
    for cat in data.get("categories", []):
        if cat.get("name") == "averages" and cat.get("totals"):
            career = dict(zip(cat["names"], cat["totals"]))
            seasons = cat.get("statistics", [])
            return {
                "seasons": len(seasons),
                "first_season": seasons[0]["season"]["displayName"] if seasons else None,
                "last_season": seasons[-1]["season"]["displayName"] if seasons else None,
                **career,
            }
    return None
