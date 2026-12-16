#!/usr/bin/env python3
"""
Canopy NBA — Multi-Season Historical Box Score Scraper (Zero Odds Required)
===========================================================================
Scrapes 4 prior NBA seasons (2022-23 through 2025-26: ESPN seasons 2023, 2024,
2025, 2026) of game-by-game player box scores from ESPN's public Roster and
Athlete Gamelog APIs into `historical_boxscores.json.gz`.

Used by `canopy_nba_engine.py` to train Ridge Regression minutes & per-stat
projection models on 40,000+ real NBA player-games instead of current-season
games alone.
"""

import argparse
import concurrent.futures
import gzip
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

ET_ZONE = ZoneInfo("America/New_York")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_PATH = os.path.join(BASE_DIR, "historical_boxscores.json.gz")

ALL_NBA_SLUGS = [
    "atl", "bos", "bkn", "cha", "chi", "cle", "dal", "den", "det", "gs",
    "hou", "ind", "lac", "lal", "mem", "mia", "mil", "min", "no", "ny",
    "okc", "orl", "phi", "phx", "por", "sa", "sac", "tor", "utah", "wsh",
]

CANONICAL_TEAM_MAP = {
    "GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA",
    "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX", "BRK": "BKN", "CHO": "CHA"
}


def normalize_team_abbr(abbr: str) -> str:
    clean = str(abbr or "").upper().strip()
    return CANONICAL_TEAM_MAP.get(clean, clean)


def http_get_json(url: str, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
    }
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def fetch_all_nba_rosters() -> List[Dict[str, str]]:
    espn_base = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
    seen_ids = set()
    players: List[Dict[str, str]] = []

    def _get_roster(slug: str) -> List[Dict[str, str]]:
        data = http_get_json(f"{espn_base}/teams/{slug}/roster")
        if not data or not isinstance(data.get("athletes"), list):
            return []
        team_abbr = normalize_team_abbr((data.get("team") or {}).get("abbreviation") or slug.upper())
        out = []
        for ath in data["athletes"]:
            aid = str(ath.get("id", "")).strip()
            name = (ath.get("displayName") or ath.get("fullName") or "").strip()
            pos = ((ath.get("position") or {}).get("abbreviation") or "G/F").strip()
            if aid and name:
                out.append({"athlete_id": aid, "name": name, "pos": pos, "team": team_abbr})
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for r_list in ex.map(_get_roster, ALL_NBA_SLUGS):
            for p in r_list:
                if p["athlete_id"] not in seen_ids:
                    seen_ids.add(p["athlete_id"])
                    players.append(p)
    return players


def fetch_player_season_gamelog(athlete_id: str, season: int) -> Optional[List[Dict[str, Any]]]:
    url = f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{athlete_id}/gamelog?season={season}"
    data = http_get_json(url, timeout=10.0)
    if not data:
        return None

    labels = data.get("labels", [])
    if not labels or "PTS" not in labels:
        return None

    idx_min = labels.index("MIN") if "MIN" in labels else 0
    idx_fg = labels.index("FG") if "FG" in labels else 1
    idx_3pt = labels.index("3PT") if "3PT" in labels else 3
    idx_ft = labels.index("FT") if "FT" in labels else 5
    idx_reb = labels.index("REB") if "REB" in labels else 7
    idx_ast = labels.index("AST") if "AST" in labels else 8
    idx_to = labels.index("TO") if "TO" in labels else 12
    idx_pts = labels.index("PTS") if "PTS" in labels else 13

    events_meta = data.get("events") or {}
    reg_events = []
    for st in data.get("seasonTypes", []):
        if "Regular Season" in str(st.get("displayName", "")):
            for cat in st.get("categories", []):
                for ev in cat.get("events", []):
                    if isinstance(ev, dict) and isinstance(ev.get("stats"), list):
                        ev_id = str(ev.get("eventId", ""))
                        reg_events.append((ev_id, ev["stats"]))

    if len(reg_events) < 6:
        return None

    reg_events.reverse()  # Oldest -> newest

    games_parsed: List[Dict[str, Any]] = []
    prev_et_date: Optional[datetime] = None

    for ev_id, row in reg_events:
        try:
            min_v = float(str(row[idx_min]).split(":")[0])
            if min_v <= 0:
                continue
            pts_v = int(float(row[idx_pts]))
            reb_v = int(float(row[idx_reb]))
            ast_v = int(float(row[idx_ast]))

            fg_parts = str(row[idx_fg]).split("-")
            fga_v = float(fg_parts[1]) if len(fg_parts) > 1 else 0.0

            tp_parts = str(row[idx_3pt]).split("-")
            tpm_v = int(float(tp_parts[0]))
            tpa_v = float(tp_parts[1]) if len(tp_parts) > 1 else 0.0

            ft_parts = str(row[idx_ft]).split("-")
            fta_v = float(ft_parts[1]) if len(ft_parts) > 1 else 0.0

            to_v = float(row[idx_to])
            est_usg = round(min(42.0, max(10.0, 100.0 * (fga_v + 0.44 * fta_v + to_v) / (2.05 * max(8.0, min_v)))), 1)

            meta = events_meta.get(ev_id, {}) if isinstance(events_meta, dict) else {}
            g_date_raw = meta.get("gameDate", "")
            et_date_str = ""
            rest_days = 2
            is_b2b = 0.0
            if g_date_raw:
                try:
                    dt = datetime.fromisoformat(str(g_date_raw).replace("Z", "+00:00")).astimezone(ET_ZONE)
                    et_date_str = dt.strftime("%Y-%m-%d")
                    dt_day = datetime(dt.year, dt.month, dt.day)
                    if prev_et_date is not None:
                        rest_days = max(1, (dt_day - prev_et_date).days)
                        is_b2b = 1.0 if rest_days == 1 else 0.0
                    prev_et_date = dt_day
                except Exception:
                    pass

            is_home = 1.0 if str(meta.get("atVs", "vs")).lower().strip() == "vs" else 0.0
            opp_abbr = normalize_team_abbr(((meta.get("opponent") or {}).get("abbreviation")) or "")

            games_parsed.append({
                "et_date": et_date_str,
                "is_home": is_home,
                "is_b2b": is_b2b,
                "rest_days": rest_days,
                "opp_abbr": opp_abbr,
                "opp_def_mult": 1.0,
                "min": min_v,
                "pts": pts_v,
                "reb": reb_v,
                "ast": ast_v,
                "tpm": tpm_v,
                "tpa": tpa_v,
                "pra": pts_v + reb_v + ast_v,
                "pr": pts_v + reb_v,
                "pa": pts_v + ast_v,
                "ra": reb_v + ast_v,
                "usg": est_usg,
            })
        except Exception:
            continue

    return games_parsed if len(games_parsed) >= 6 else None


def scrape_seasons(seasons: List[int], out_path: str = DEFAULT_OUT_PATH, resume: bool = True) -> Dict[str, Any]:
    existing_entries: Dict[str, Dict[str, Any]] = {}
    if resume and os.path.isfile(out_path):
        try:
            with gzip.open(out_path, "rt", encoding="utf-8") as f:
                raw = json.loads(f.read())
                for item in raw.get("player_seasons", []):
                    key = f"{item.get('athlete_id')}::{item.get('season')}"
                    existing_entries[key] = item
        except Exception:
            existing_entries = {}

    players = fetch_all_nba_rosters()
    current_season = max(seasons) if seasons else 2026
    tasks: List[Tuple[Dict[str, str], int]] = []
    for p in players:
        for s in seasons:
            key = f"espn_{p['athlete_id']}::{s}"
            alt_key = f"{p['athlete_id']}::{s}"
            if s == current_season or (key not in existing_entries and alt_key not in existing_entries):
                tasks.append((p, s))

    print(f"[Historical Scraper] {len(players)} active NBA players found; {len(tasks)} player-season pairs to fetch across seasons {seasons}...")

    def _worker(task: Tuple[Dict[str, str], int]) -> Optional[Dict[str, Any]]:
        p, s = task
        games = fetch_player_season_gamelog(p["athlete_id"], s)
        if not games:
            return None
        return {
            "athlete_id": f"espn_{p['athlete_id']}",
            "name": p["name"],
            "pos": p["pos"],
            "team": p["team"],
            "season": s,
            "games_played": len(games),
            "all_games": games,
        }

    new_count = 0
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for res in ex.map(_worker, tasks):
                if res:
                    key = f"{res['athlete_id'].replace('espn_', '')}::{res['season']}"
                    existing_entries[key] = res
                    new_count += 1

    entries_list = sorted(existing_entries.values(), key=lambda x: (x.get("season", 0), x.get("name", "")))
    total_games = sum(len(e.get("all_games", [])) for e in entries_list)
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seasons": sorted(list({e.get("season") for e in entries_list})),
        "player_seasons_count": len(entries_list),
        "total_player_games": total_games,
        "player_seasons": entries_list,
    }

    tmp_path = f"{out_path}.tmp"
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(payload, separators=(",", ":")))
    os.replace(tmp_path, out_path)

    print(
        f"[Historical Scraper] Saved {len(entries_list)} player-seasons "
        f"({total_games:,} total NBA player-games, +{new_count} newly fetched) -> {out_path}"
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape multi-season NBA box scores from ESPN")
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=[2023, 2024, 2025, 2026],
        help="ESPN season end-years to scrape (default: 2023 2024 2025 2026 = 4 NBA seasons)",
    )
    parser.add_argument("--output", default=DEFAULT_OUT_PATH, help="Output .json.gz path")
    parser.add_argument("--no-resume", action="store_true", help="Re-scrape all seasons from scratch")
    args = parser.parse_args()

    scrape_seasons(args.seasons, out_path=args.output, resume=not args.no_resume)
