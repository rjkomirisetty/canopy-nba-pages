"""
Scout Agent — Live ESPN Schedules, Standings, Injuries, Rosters, Gamelogs &
Teammate Injury Redistribution.
"""

import concurrent.futures
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents.common import (
    ET_ZONE,
    get_et_today_str,
    http_get_json,
    normalize_player_key,
    normalize_team_abbr,
    pos_group,
    to_espn_slug,
)


def fetch_team_standings_stats() -> Dict[str, Dict[str, float]]:
    """
    Fetches live 30-team Points For / Points Against from ESPN v2 standings to
    compute an opponent defensive matchup multiplier (`def_mult`).
    """
    url = "/".join(["https:", "", "site.api.espn.com", "apis/v2/sports/basketball/nba/standings"])
    data, _ = http_get_json(url, timeout=8.0)
    if not data:
        return {}

    raw_teams: Dict[str, Dict[str, float]] = {}
    for conf in data.get("children", []):
        for entry in (conf.get("standings") or {}).get("entries", []):
            abbr = normalize_team_abbr((entry.get("team") or {}).get("abbreviation", ""))
            if not abbr:
                continue
            stats_map = {
                s.get("name"): float(s.get("value", 0.0))
                for s in entry.get("stats", [])
                if s.get("value") is not None
            }
            avg_pa = stats_map.get("avgPointsAgainst")
            avg_pf = stats_map.get("avgPointsFor")
            if avg_pa and avg_pa > 80.0:
                raw_teams[abbr] = {"avg_pa": avg_pa, "avg_pf": avg_pf or avg_pa}

    if not raw_teams:
        return {}
    league_avg_pa = sum(v["avg_pa"] for v in raw_teams.values()) / len(raw_teams)
    league_avg_total = sum(v["avg_pf"] + v["avg_pa"] for v in raw_teams.values()) / len(raw_teams)
    for _, v in raw_teams.items():
        ratio = v["avg_pa"] / max(90.0, league_avg_pa)
        v["def_mult"] = round(max(0.90, min(1.10, 1.0 + 0.90 * (ratio - 1.0))), 4)
        v["avg_total"] = round(v["avg_pf"] + v["avg_pa"], 2)
        v["league_avg_total"] = round(league_avg_total, 2)
    return raw_teams


def fetch_espn_schedule_live(date_str: str) -> Tuple[List[Dict[str, Any]], bool]:
    clean_date = date_str.replace("-", "").strip()
    url = "/".join(["https:", "", "site.api.espn.com", f"apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"])
    data, _ = http_get_json(url, timeout=8.0)
    if not data or "events" not in data:
        return [], False

    games: List[Dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc)
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        status_obj = ev.get("status", {}).get("type", {})
        state = status_obj.get("state", "pre")
        short_detail = status_obj.get("shortDetail") or status_obj.get("description", "Scheduled")
        start_iso = ev.get("date", "")
        is_future = state == "pre"
        if start_iso:
            try:
                start_dt = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
                is_future = start_dt > now_utc or state == "pre"
            except Exception:
                pass

        competitors = comp.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), {})
        away = next((c for c in competitors if c.get("homeAway") == "away"), {})
        home_abbr = normalize_team_abbr(home.get("team", {}).get("abbreviation", "HOME"))
        away_abbr = normalize_team_abbr(away.get("team", {}).get("abbreviation", "AWAY"))

        odds_list = comp.get("odds", [])
        spread_str = "Not Posted Yet"
        over_under: Optional[float] = None
        odds_posted = False
        if odds_list and isinstance(odds_list[0], dict):
            dk = odds_list[0]
            if dk.get("details"):
                spread_str = dk["details"]
                odds_posted = True
            if dk.get("overUnder"):
                over_under = float(dk["overUnder"])
                odds_posted = True

        away_rec = ((away.get("records") or [{}])[0]).get("summary", "")
        home_rec = ((home.get("records") or [{}])[0]).get("summary", "")
        venue = (comp.get("venue") or {}).get("fullName", "")

        games.append({
            "id": str(ev.get("id", "")),
            "matchup": f"{away_abbr} @ {home_abbr}",
            "away": away_abbr,
            "home": home_abbr,
            "away_name": away.get("team", {}).get("displayName", away_abbr),
            "home_name": home.get("team", {}).get("displayName", home_abbr),
            "away_record": away_rec,
            "home_record": home_rec,
            "venue": venue,
            "start": start_iso,
            "status_state": state,
            "status_detail": short_detail,
            "is_pregame": is_future,
            "spread": spread_str,
            "ou": over_under,
            "odds_posted": odds_posted,
        })
    return games, True


def fetch_live_injuries_and_rosters(
    teams: List[str],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], bool]:
    espn_base = "/".join(["https:", "", "site.api.espn.com", "apis/site/v2/sports/basketball/nba"])
    injuries_map: Dict[str, Dict[str, Any]] = {}
    rosters_by_team: Dict[str, List[Dict[str, Any]]] = {}
    any_live = False

    inj_data, _ = http_get_json(f"{espn_base}/injuries", timeout=8.0)
    if inj_data and isinstance(inj_data.get("injuries"), list):
        any_live = True
        for t_block in inj_data["injuries"]:
            t_abbr = normalize_team_abbr(t_block.get("team", {}).get("abbreviation", ""))
            for item in t_block.get("injuries", []):
                ath = item.get("athlete", {})
                a_name = ath.get("displayName")
                if not a_name:
                    continue
                pos = (ath.get("position") or {}).get("abbreviation", "G/F")
                raw_st = str(item.get("status", "Out")).upper()
                norm_st = "OUT"
                if "QUESTIONABLE" in raw_st or "DAY-TO-DAY" in raw_st or "GTD" in raw_st:
                    norm_st = "QUESTIONABLE"
                elif "PROBABLE" in raw_st:
                    norm_st = "PROBABLE"
                elif "DOUBTFUL" in raw_st:
                    norm_st = "DOUBTFUL"
                injuries_map[normalize_player_key(a_name)] = {
                    "name": a_name,
                    "team": t_abbr,
                    "pos": pos,
                    "status": norm_st,
                    "detail": (item.get("details", {}) or {}).get("type", "Injury"),
                    "comment": item.get("shortComment") or norm_st,
                }

    def _fetch_one_roster(t_code: str) -> Tuple[str, List[Dict[str, Any]]]:
        slug = to_espn_slug(t_code)
        r_data, _ = http_get_json(f"{espn_base}/teams/{slug}/roster", timeout=8.0)
        if not r_data or not isinstance(r_data.get("athletes"), list):
            return t_code, []
        out_list = []
        for ath in r_data["athletes"]:
            a_id = str(ath.get("id", ""))
            a_name = ath.get("displayName") or ath.get("fullName") or ""
            if not a_id or not a_name:
                continue
            pos = (ath.get("position", {}) or {}).get("abbreviation", "G/F")
            ath_injs = ath.get("injuries") or []
            if ath_injs:
                raw_st = str(ath_injs[0].get("status", "Out")).upper()
                norm_st = "OUT"
                if "QUESTIONABLE" in raw_st or "DAY-TO-DAY" in raw_st or "GTD" in raw_st:
                    norm_st = "QUESTIONABLE"
                elif "PROBABLE" in raw_st:
                    norm_st = "PROBABLE"
                elif "DOUBTFUL" in raw_st:
                    norm_st = "DOUBTFUL"
                injuries_map[normalize_player_key(a_name)] = {
                    "name": a_name,
                    "team": t_code,
                    "pos": pos,
                    "status": norm_st,
                    "detail": "Roster Injury Designation",
                    "comment": ath_injs[0].get("shortComment") or norm_st,
                }
            out_list.append({"athlete_id": a_id, "name": a_name, "pos": pos, "team": t_code})
        return t_code, out_list

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for t_code, r_list in ex.map(_fetch_one_roster, teams):
            if r_list:
                any_live = True
                rosters_by_team[t_code] = r_list

    return rosters_by_team, injuries_map, any_live


def fetch_player_gamelog_live(
    athlete_id: str,
    team_standings: Optional[Dict[str, Dict[str, float]]] = None,
) -> Optional[Dict[str, Any]]:
    url = "/".join(["https:", "", "site.web.api.espn.com", f"apis/common/v3/sports/basketball/nba/athletes/{athlete_id}/gamelog"])
    data, _ = http_get_json(url, timeout=7.0)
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

    if len(reg_events) < 3:
        return None

    reg_events.reverse()  # Oldest -> newest

    games_parsed = []
    games_by_date: Dict[str, Dict[str, float]] = {}
    prev_et_date: Optional[datetime] = None

    for ev_id, row in reg_events:
        try:
            min_v = float(str(row[idx_min]).split(":")[0])
            if min_v <= 0:
                continue
            pts_v = int(float(row[idx_pts]))
            reb_v = int(float(row[idx_reb]))
            ast_v = int(float(row[idx_ast]))
            pra_v = pts_v + reb_v + ast_v
            pr_v = pts_v + reb_v
            pa_v = pts_v + ast_v
            ra_v = reb_v + ast_v

            fg_parts = str(row[idx_fg]).split("-")
            fga_v = float(fg_parts[1]) if len(fg_parts) > 1 else 0.0

            tp_parts = str(row[idx_3pt]).split("-")
            tpm_v = int(float(tp_parts[0]))
            tpa_v = float(tp_parts[1]) if len(tp_parts) > 1 else 0.0

            ft_parts = str(row[idx_ft]).split("-")
            fta_v = float(ft_parts[1]) if len(ft_parts) > 1 else 0.0

            to_v = float(row[idx_to])
            est_usg = min(42.0, max(10.0, 100.0 * (fga_v + 0.44 * fta_v + to_v) / (2.05 * max(8.0, min_v))))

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
            opp_def_mult = 1.0
            if team_standings and opp_abbr in team_standings:
                opp_def_mult = float(team_standings[opp_abbr].get("def_mult", 1.0))

            g_obj = {
                "et_date": et_date_str,
                "is_home": is_home,
                "is_b2b": is_b2b,
                "rest_days": rest_days,
                "opp_abbr": opp_abbr,
                "opp_def_mult": opp_def_mult,
                "min": min_v,
                "pts": pts_v,
                "reb": reb_v,
                "ast": ast_v,
                "tpm": tpm_v,
                "tpa": tpa_v,
                "pra": pra_v,
                "pr": pr_v,
                "pa": pa_v,
                "ra": ra_v,
                "usg": est_usg,
            }
            games_parsed.append(g_obj)
            if et_date_str:
                games_by_date[et_date_str] = g_obj
        except Exception:
            continue

    if len(games_parsed) < 3:
        return None

    n = len(games_parsed)
    l10 = games_parsed[-10:]
    l5 = games_parsed[-5:]
    last_date_str = games_parsed[-1].get("et_date", "")

    return {
        "games_played": n,
        "all_games": games_parsed,
        "games_by_date": games_by_date,
        "last_game_et_date": last_date_str,
        "season_min": round(sum(g["min"] for g in games_parsed) / n, 1),
        "l5_min": round(sum(g["min"] for g in l5) / len(l5), 1),
        "usg": round(sum(g["usg"] for g in games_parsed) / n, 1),
        "tpm_att": round(sum(g["tpa"] for g in games_parsed) / n, 1),
        "ppg": round(sum(g["pts"] for g in games_parsed) / n, 1),
        "rpg": round(sum(g["reb"] for g in games_parsed) / n, 1),
        "apg": round(sum(g["ast"] for g in games_parsed) / n, 1),
        "tpm": round(sum(g["tpm"] for g in games_parsed) / n, 1),
        "pra": round(sum(g["pra"] for g in games_parsed) / n, 1),
        "pr": round(sum(g["pr"] for g in games_parsed) / n, 1),
        "pa": round(sum(g["pa"] for g in games_parsed) / n, 1),
        "ra": round(sum(g["ra"] for g in games_parsed) / n, 1),
        "l10_pts": [g["pts"] for g in l10],
        "l10_reb": [g["reb"] for g in l10],
        "l10_ast": [g["ast"] for g in l10],
        "l10_tpm": [g["tpm"] for g in l10],
        "l10_pra": [g["pra"] for g in l10],
        "l10_pr": [g["pr"] for g in l10],
        "l10_pa": [g["pa"] for g in l10],
        "l10_ra": [g["ra"] for g in l10],
    }


def compute_injury_redistribution(
    player_key: str,
    player_info: Dict[str, Any],
    team: str,
    injuries_map: Dict[str, Dict[str, Any]],
    logs_by_player_key: Dict[str, Dict[str, Any]],
    team_game_dates: Dict[str, List[str]],
) -> Tuple[float, float, List[str], List[str]]:
    """
    Computes (vacated_min_boost, vacated_usg_boost, fresh_out_names, ongoing_out_names)
    for a player given their team's OUT/DOUBTFUL teammates.
    """
    p_grp = pos_group(player_info.get("pos", "G/F"))
    team_out_entries = [
        v for v in injuries_map.values()
        if v.get("team") == team
        and v.get("status") in ("OUT", "DOUBTFUL")
        and normalize_player_key(v.get("name", "")) != player_key
    ]
    vacated_min_boost = 0.0
    fresh_out_names: List[str] = []
    ongoing_out_names: List[str] = []
    t_dates = team_game_dates.get(team, [])
    for v in team_out_entries:
        v_key = normalize_player_key(v.get("name", ""))
        v_info = logs_by_player_key.get(v_key)
        v_last_date = v_info.get("last_game_et_date", "") if v_info else ""
        v_season_min = float(v_info.get("season_min", 0.0)) if v_info else 0.0

        if not v_info or not v_last_date or v_season_min < 20.0:
            freshness_w = 0.0
        else:
            games_missed = sum(1 for d in t_dates if d > v_last_date)
            if games_missed <= 1:
                freshness_w = 1.0
            elif games_missed == 2:
                freshness_w = 0.40
            else:
                freshness_w = 0.0

        if freshness_w > 0.0:
            fresh_out_names.append(v["name"])
            if float(player_info.get("season_min", 0.0)) >= 16.0:
                v_grp = pos_group(v.get("pos", "G/F"))
                base_bump = 0.55 if v_grp == p_grp else 0.20
                vacated_min_boost += base_bump * freshness_w
        else:
            ongoing_out_names.append(v["name"])

    vacated_min_boost = min(2.0, round(vacated_min_boost, 2))
    vacated_usg_boost = 0.0
    for v in team_out_entries:
        v_key = normalize_player_key(v.get("name", ""))
        v_info = logs_by_player_key.get(v_key)
        if (
            v_info
            and v_info.get("season_min", 0.0) >= 24.0
            and v_info.get("usg", 0.0) >= 23.0
            and v["name"] in fresh_out_names
        ):
            if float(player_info.get("usg", 0.0)) >= 19.0 and float(player_info.get("season_min", 0.0)) >= 20.0:
                vacated_usg_boost += 0.12 * (float(v_info["usg"]) - 18.0) / 10.0
    vacated_usg_boost = min(0.25, vacated_usg_boost)
    return vacated_min_boost, vacated_usg_boost, fresh_out_names, ongoing_out_names


def fetch_espn_context(
    date_str: str,
    load_hist_fn: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    train_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    backtest_fn: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    from agents import quant

    team_standings = fetch_team_standings_stats()
    games, schedule_is_live = fetch_espn_schedule_live(date_str)
    slate_teams = sorted({g["away"] for g in games} | {g["home"] for g in games})
    rosters_by_team, injuries_map, roster_is_live = (
        fetch_live_injuries_and_rosters(slate_teams) if slate_teams else ({}, {}, False)
    )

    all_candidates = [p for t_code in slate_teams for p in rosters_by_team.get(t_code, [])]
    live_player_logs: List[Dict[str, Any]] = []
    logs_by_player_key: Dict[str, Dict[str, Any]] = {}

    def _fetch_cand_log(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        gl = fetch_player_gamelog_live(cand["athlete_id"], team_standings=team_standings)
        if not gl:
            return None
        gl["athlete_id"] = f"espn_{cand['athlete_id']}"
        gl["name"] = cand["name"]
        gl["pos"] = cand["pos"]
        gl["team"] = cand["team"]
        gl["is_live"] = True
        return gl

    if all_candidates:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_fetch_cand_log, all_candidates):
                if res:
                    live_player_logs.append(res)
                    logs_by_player_key[normalize_player_key(res["name"])] = res

    hist_loader = load_hist_fn or quant.load_historical_boxscores
    trainer = train_fn or quant.train_minutes_and_stat_models
    backtester = backtest_fn or quant.run_walk_forward_backtest

    historical_logs = hist_loader()
    ml_models = trainer(live_player_logs, historical_logs=historical_logs)
    backtest_report = backtester(live_player_logs)

    return {
        "date": date_str,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "team_standings": team_standings,
        "games": games,
        "schedule_is_live": schedule_is_live,
        "roster_is_live": roster_is_live,
        "injuries_map": injuries_map,
        "live_player_logs": live_player_logs,
        "logs_by_player_key": logs_by_player_key,
        "ml_models": ml_models,
        "backtest_report": backtest_report,
    }


def _tool_scout_slate(date_str: Optional[str] = None) -> Dict[str, Any]:
    target = date_str or get_et_today_str()
    games, live = fetch_espn_schedule_live(target)
    teams = sorted({g["away"] for g in games} | {g["home"] for g in games})
    _, injuries_map, _ = fetch_live_injuries_and_rosters(teams) if teams else ({}, {}, False)
    key_out = [
        {"name": v["name"], "team": v["team"], "status": v["status"], "detail": v["detail"]}
        for v in sorted(injuries_map.values(), key=lambda x: (x["team"], x["name"]))
        if v["status"] in ("OUT", "DOUBTFUL", "QUESTIONABLE")
    ]
    return {
        "date": target,
        "is_live": live,
        "games_count": len(games),
        "games": [
            {
                "matchup": g["matchup"],
                "status": g["status_detail"],
                "spread": g["spread"],
                "ou": g["ou"],
            }
            for g in games
        ],
        "injuries_count": len(key_out),
        "key_injuries": key_out[:40],
    }


def _tool_scout_injuries(team: Optional[str] = None) -> Dict[str, Any]:
    _, injuries_map, live = fetch_live_injuries_and_rosters([])
    norm_t = normalize_team_abbr(team) if team else None
    items = [
        v for v in injuries_map.values()
        if not norm_t or v.get("team") == norm_t
    ]
    items.sort(key=lambda x: (x["team"], x["name"]))
    return {"is_live": live, "team_filter": norm_t, "count": len(items), "injuries": items[:50]}


AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "scout_slate",
        "description": "Fetch live NBA schedule, spreads, totals, and slate injuries from ESPN for a given YYYY-MM-DD date.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "date_str": {
                    "type": "STRING",
                    "description": "Target NBA date in YYYY-MM-DD format (ET). Defaults to today ET if omitted.",
                }
            },
        },
        "fn": _tool_scout_slate,
    },
    {
        "name": "scout_injuries",
        "description": "Fetch live NBA league-wide or team-specific injury designations from ESPN.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "team": {
                    "type": "STRING",
                    "description": "Optional NBA team abbreviation (e.g., LAL, BOS, DAL).",
                }
            },
        },
        "fn": _tool_scout_injuries,
    },
]
