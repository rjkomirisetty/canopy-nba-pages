#!/usr/bin/env python3
"""
Canopy NBA — Live NBA.com Second Spectrum Player Tracking Scraper (Stdlib Only)
================================================================================
Fetches current-season (2026-27, with 2025-26 fallback) Second Spectrum tracking
metrics from `stats.nba.com/stats/leaguedashptstats` across 7 measure types:
  - Possessions (touches, time of possession, paint/elbow/post touches)
  - Passing (potential assists, secondary assists, passes made, ast pts created)
  - Rebounding (rebound chances, contested/uncontested rebounds, avg reb distance)
  - Drives (drives, drive FGA/FG%, drive FTA, drive passes/assists)
  - CatchShoot (catch-and-shoot FGA/FG3A/PTS)
  - PullUpShot (pull-up FGA/FG3A/PTS)
  - SpeedDistance (distance miles off/def, avg speed)

Outputs compact `tracking_stats.json.gz` keyed by normalized player name so
`canopy_nba_engine.py` can join it directly to live ESPN & PrizePicks slates.
"""

import argparse
import gzip
import json
import os
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_PATH = os.path.join(BASE_DIR, "tracking_stats.json.gz")

MEASURE_TYPES = [
    "Possessions",
    "Passing",
    "Rebounding",
    "Drives",
    "CatchShoot",
    "PullUpShot",
    "SpeedDistance",
]

CANONICAL_TEAM_MAP = {
    "GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA",
    "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX", "BRK": "BKN", "CHO": "CHA",
}


def normalize_team_abbr(abbr: str) -> str:
    clean = str(abbr or "").upper().strip()
    return CANONICAL_TEAM_MAP.get(clean, clean)


def normalize_player_key(name: str) -> str:
    s = unicodedata.normalize("NFD", str(name or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    cleaned = s.lower().strip()
    for suffix in (" jr.", " sr.", " iii", " ii", " iv"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned


def fetch_pt_measure(season: str, measure_type: str, timeout: float = 15.0) -> Optional[List[Dict[str, Any]]]:
    params = urllib.parse.urlencode({
        "College": "",
        "Conference": "",
        "Country": "",
        "DateFrom": "",
        "DateTo": "",
        "Division": "",
        "DraftPick": "",
        "DraftYear": "",
        "GameScope": "",
        "Height": "",
        "LastNGames": "0",
        "LeagueID": "00",
        "Location": "",
        "Month": "0",
        "OpponentTeamID": "0",
        "Outcome": "",
        "PORound": "0",
        "PerMode": "PerGame",
        "PlayerExperience": "",
        "PlayerOrTeam": "Player",
        "PlayerPosition": "",
        "PtMeasureType": measure_type,
        "Season": season,
        "SeasonSegment": "",
        "SeasonType": "Regular Season",
        "StarterBench": "",
        "TeamID": "0",
        "VsConference": "",
        "VsDivision": "",
        "Weight": "",
    })
    url = f"https://stats.nba.com/stats/leaguedashptstats?{params}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate",
        "Referer": "https://www.nba.com/",
        "Origin": "https://www.nba.com",
        "x-nba-stats-origin": "stats",
        "x-nba-stats-token": "true",
    }

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if (resp.headers.get("Content-Encoding") or "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                data = json.loads(raw.decode("utf-8", errors="replace"))
                rs = (data.get("resultSets") or [None])[0]
                if not rs:
                    return None
                cols = rs.get("headers") or []
                rows = rs.get("rowSet") or []
                return [dict(zip(cols, row)) for row in rows]
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return None


def _f(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    val = row.get(key)
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def scrape_tracking(
    season: str = "2026-27",
    fallback_season: str = "2025-26",
    out_path: str = DEFAULT_OUT_PATH,
) -> Dict[str, Any]:
    players: Dict[str, Dict[str, Any]] = {}
    used_season = season
    measures_ok = 0

    for mt in MEASURE_TYPES:
        rows = fetch_pt_measure(season, mt)
        active_s = season
        if not rows and fallback_season:
            rows = fetch_pt_measure(fallback_season, mt)
            active_s = fallback_season
        if not rows:
            print(f"[NBA Tracking] {mt}: failed/empty")
            continue

        measures_ok += 1
        if active_s != season:
            used_season = active_s

        for r in rows:
            name = str(r.get("PLAYER_NAME") or "").strip()
            if not name:
                continue
            pk = normalize_player_key(name)
            entry = players.setdefault(pk, {
                "name": name,
                "nba_player_id": r.get("PLAYER_ID"),
                "team": normalize_team_abbr(r.get("TEAM_ABBREVIATION", "")),
                "gp": int(_f(r, "GP", 0)),
                "min": round(_f(r, "MIN", 0.0), 1),
                "season": active_s,
            })

            if mt == "Possessions":
                entry.update({
                    "touches": round(_f(r, "TOUCHES"), 1),
                    "time_of_poss": round(_f(r, "TIME_OF_POSS"), 2),
                    "avg_sec_per_touch": round(_f(r, "AVG_SEC_PER_TOUCH"), 2),
                    "avg_drib_per_touch": round(_f(r, "AVG_DRIB_PER_TOUCH"), 2),
                    "pts_per_touch": round(_f(r, "PTS_PER_TOUCH"), 3),
                    "paint_touches": round(_f(r, "PAINT_TOUCHES"), 1),
                    "post_touches": round(_f(r, "POST_TOUCHES"), 1),
                    "elbow_touches": round(_f(r, "ELBOW_TOUCHES"), 1),
                })
            elif mt == "Passing":
                entry.update({
                    "passes_made": round(_f(r, "PASSES_MADE"), 1),
                    "passes_received": round(_f(r, "PASSES_RECEIVED"), 1),
                    "potential_ast": round(_f(r, "POTENTIAL_AST"), 1),
                    "secondary_ast": round(_f(r, "SECONDARY_AST"), 1),
                    "ast_pts_created": round(_f(r, "AST_PTS_CREATED"), 1),
                    "ast_adj": round(_f(r, "AST_ADJ"), 1),
                    "ast_to_pass_pct": round(_f(r, "AST_TO_PASS_PCT"), 3),
                })
            elif mt == "Rebounding":
                entry.update({
                    "reb_chances": round(_f(r, "REB_CHANCES"), 1),
                    "reb_chance_pct": round(_f(r, "REB_CHANCE_PCT"), 3),
                    "reb_contest": round(_f(r, "REB_CONTEST"), 1),
                    "reb_uncontest": round(_f(r, "REB_UNCONTEST"), 1),
                    "reb_chance_defer": round(_f(r, "REB_CHANCE_DEFER"), 1),
                    "avg_reb_dist": round(_f(r, "AVG_REB_DIST"), 1),
                })
            elif mt == "Drives":
                entry.update({
                    "drives": round(_f(r, "DRIVES"), 1),
                    "drive_fga": round(_f(r, "DRIVE_FGA"), 1),
                    "drive_fg_pct": round(_f(r, "DRIVE_FG_PCT"), 3),
                    "drive_fta": round(_f(r, "DRIVE_FTA"), 1),
                    "drive_pts": round(_f(r, "DRIVE_PTS"), 1),
                    "drive_passes": round(_f(r, "DRIVE_PASSES"), 1),
                    "drive_ast": round(_f(r, "DRIVE_AST"), 1),
                })
            elif mt == "CatchShoot":
                entry.update({
                    "cs_fga": round(_f(r, "CATCH_SHOOT_FGA"), 1),
                    "cs_fg3a": round(_f(r, "CATCH_SHOOT_FG3A"), 1),
                    "cs_fg3m": round(_f(r, "CATCH_SHOOT_FG3M"), 1),
                    "cs_pts": round(_f(r, "CATCH_SHOOT_PTS"), 1),
                })
            elif mt == "PullUpShot":
                entry.update({
                    "pu_fga": round(_f(r, "PULL_UP_FGA"), 1),
                    "pu_fg3a": round(_f(r, "PULL_UP_FG3A"), 1),
                    "pu_fg3m": round(_f(r, "PULL_UP_FG3M"), 1),
                    "pu_pts": round(_f(r, "PULL_UP_PTS"), 1),
                })
            elif mt == "SpeedDistance":
                entry.update({
                    "dist_miles": round(_f(r, "DIST_MILES"), 2),
                    "dist_miles_off": round(_f(r, "DIST_MILES_OFF"), 2),
                    "dist_miles_def": round(_f(r, "DIST_MILES_DEF"), 2),
                    "avg_speed": round(_f(r, "AVG_SPEED"), 2),
                    "avg_speed_off": round(_f(r, "AVG_SPEED_OFF"), 2),
                })
        time.sleep(0.45)

    if not players:
        print("[NBA Tracking] No tracking rows retrieved; preserving existing file if present.")
        return {"players_count": 0, "measures_ok": 0}

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": used_season,
        "measures_ok": measures_ok,
        "players_count": len(players),
        "players": players,
    }
    tmp_path = f"{out_path}.tmp"
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(payload, separators=(",", ":")))
    os.replace(tmp_path, out_path)
    print(f"[NBA Tracking] Saved {len(players)} players ({measures_ok}/{len(MEASURE_TYPES)} measures, season={used_season}) -> {out_path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape live NBA.com Second Spectrum player tracking stats")
    parser.add_argument("--season", default="2026-27", help="NBA season string (e.g. 2026-27)")
    parser.add_argument("--fallback-season", default="2025-26", help="Fallback NBA season if current season is empty")
    parser.add_argument("--output", default=DEFAULT_OUT_PATH, help="Output .json.gz path")
    args = parser.parse_args()
    scrape_tracking(season=args.season, fallback_season=args.fallback_season, out_path=args.output)
