"""
Market Agent — PrizePicks Live Projections, The Odds API v4 Integration,
Power Devigging, Consensus Line Computation & Combo Derivation.
"""

import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from agents.common import (
    COMBO_COMPONENT_MAP,
    DEFAULT_ODDS_CACHE_PATH,
    ET_ZONE,
    ODDS_CACHE_TTL_SECONDS,
    PRIZEPICKS_STAT_MAP,
    SHARP_BOOK_WEIGHTS,
    american_to_implied,
    average_american_odds,
    http_get_json,
    http_get_json_with_headers,
    implied_to_american,
    normal_cdf,
    normal_ppf,
    normalize_player_key,
    normalize_team_abbr,
    power_devig_over,
)

ODDS_API_MARKET_MAP = {
    "player_points": "Points",
    "player_rebounds": "Rebounds",
    "player_assists": "Assists",
    "player_threes": "3-PT Made",
}


def _book_weight(book_name: str) -> float:
    return SHARP_BOOK_WEIGHTS.get(str(book_name or "").lower().strip(), 0.85)


def derive_combo_books_from_singles(
    books_by_prop: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]],
    std_by_key: Optional[Dict[Tuple[str, str], float]] = None,
) -> set:
    """
    For combo stats (Pts+Rebs+Asts, Pts+Rebs, Pts+Asts, Rebs+Asts) not directly
    fetched from The Odds API, sums the player's component single-stat implied
    means and propagates variance (with 1.12 intra-player correlation factor)
    when all required components are present.
    Returns the set of (player_key, combo_stat) keys that were derived.
    """
    default_cv = {"Points": 0.21, "Rebounds": 0.28, "Assists": 0.30}
    derived_keys = set()
    players_with_books = {p_key for (p_key, _) in books_by_prop.keys()}
    for p_key in players_with_books:
        for combo_stat, components in COMBO_COMPONENT_MAP.items():
            if (p_key, combo_stat) in books_by_prop:
                continue
            comp_books = [books_by_prop.get((p_key, c)) for c in components]
            if not all(comp_books):
                continue
            comp_stds: List[float] = []
            for c, cb in zip(components, comp_books):
                if std_by_key and (p_key, c) in std_by_key and std_by_key[(p_key, c)] > 0:
                    comp_stds.append(float(std_by_key[(p_key, c)]))
                else:
                    avg_l = sum(float(q["line"]) for q in cb.values()) / max(1, len(cb))
                    comp_stds.append(max(1.2, avg_l * default_cv.get(c, 0.25)))
            combo_std = math.sqrt(sum(s * s for s in comp_stds) * 1.12)

            common_bk = set.intersection(*(set(cb.keys()) for cb in comp_books))
            combo_quotes: Dict[str, Dict[str, Any]] = {}
            if common_bk:
                for bk in sorted(common_bk):
                    total_imp_mean = 0.0
                    for cb, c_std in zip(comp_books, comp_stds):
                        b_line = float(cb[bk]["line"])
                        fair_o = power_devig_over(
                            american_to_implied(int(cb[bk]["over"])),
                            american_to_implied(int(cb[bk]["under"])),
                        )
                        total_imp_mean += b_line + normal_ppf(fair_o) * c_std
                    r_line = round(total_imp_mean * 2.0) / 2.0
                    combo_fair_o = 1.0 - normal_cdf(r_line, total_imp_mean, combo_std)
                    combo_quotes[bk] = {
                        "line": r_line,
                        "over": implied_to_american(combo_fair_o),
                        "under": implied_to_american(1.0 - combo_fair_o),
                    }
            else:
                comp_means: List[float] = []
                for cb, c_std in zip(comp_books, comp_stds):
                    w_sum = 0.0
                    m_sum = 0.0
                    for bk_name, q in cb.items():
                        wt = _book_weight(bk_name)
                        fair_o = power_devig_over(
                            american_to_implied(int(q["over"])),
                            american_to_implied(int(q["under"])),
                        )
                        m_sum += wt * (float(q["line"]) + normal_ppf(fair_o) * c_std)
                        w_sum += wt
                    comp_means.append(m_sum / max(1e-6, w_sum))
                total_imp_mean = sum(comp_means)
                r_line = round(total_imp_mean * 2.0) / 2.0
                combo_fair_o = 1.0 - normal_cdf(r_line, total_imp_mean, combo_std)
                combo_quotes["derived_consensus"] = {
                    "line": r_line,
                    "over": implied_to_american(combo_fair_o),
                    "under": implied_to_american(1.0 - combo_fair_o),
                }
            if combo_quotes:
                books_by_prop[(p_key, combo_stat)] = combo_quotes
                derived_keys.add((p_key, combo_stat))
    return derived_keys


def compute_verified_market(
    books: Optional[Dict[str, Dict[str, Any]]],
    pp_line: float,
    std_dev: float,
) -> Dict[str, Any]:
    if not books:
        return {
            "has_market_odds": False,
            "consensus_line": None,
            "discrepancy": None,
            "devig_over": None,
            "over_odds": None,
            "under_odds": None,
        }

    weighted_lines, weighted_means, weights = [], [], []
    over_odds_list, under_odds_list = [], []
    for bk_name, q in books.items():
        wt = _book_weight(bk_name)
        b_line = float(q["line"])
        o_odds = int(q["over"])
        u_odds = int(q["under"])
        imp_o = american_to_implied(o_odds)
        imp_u = american_to_implied(u_odds)
        fair_o = power_devig_over(imp_o, imp_u)
        z_shift = normal_ppf(fair_o)
        weighted_means.append(wt * (b_line + z_shift * std_dev))
        weighted_lines.append(wt * b_line)
        weights.append(wt)
        over_odds_list.append(o_odds)
        under_odds_list.append(u_odds)

    total_w = max(1e-6, sum(weights))
    consensus_line = round((sum(weighted_lines) / total_w) * 2.0) / 2.0
    consensus_mean = sum(weighted_means) / total_w
    devig_over_at_pp = 1.0 - normal_cdf(pp_line, consensus_mean, std_dev)
    return {
        "has_market_odds": True,
        "consensus_line": consensus_line,
        "discrepancy": round(consensus_line - pp_line, 1),
        "devig_over": round(devig_over_at_pp, 4),
        "over_odds": average_american_odds(over_odds_list),
        "under_odds": average_american_odds(under_odds_list),
    }


def parse_prizepicks_payload(
    payload: Dict[str, Any],
    include_alt_lines: bool = True,
    include_promos: bool = False,
) -> List[Dict[str, Any]]:
    data_items = payload.get("data") or []
    included = payload.get("included") or []

    inc_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in included:
        itype = str(item.get("type", ""))
        iid = str(item.get("id", ""))
        if itype and iid:
            inc_map[(itype, iid)] = item

    projections: List[Dict[str, Any]] = []
    for proj in data_items:
        attrs = proj.get("attributes") or {}
        is_promo = bool(attrs.get("is_promo")) or (attrs.get("flash_sale_line_score") is not None)
        if is_promo and not include_promos:
            continue

        odds_type = str(attrs.get("odds_type") or "standard").lower().strip()
        if is_promo:
            line_type = "promo"
        else:
            if odds_type not in ("standard", "goblin", "demon"):
                continue
            if not include_alt_lines and odds_type != "standard":
                continue
            line_type = odds_type

        line_score = attrs.get("line_score")
        flash_score = attrs.get("flash_sale_line_score")
        if line_score is None and flash_score is None:
            continue
        try:
            orig_line = float(line_score) if line_score is not None else float(flash_score)
            pp_line = float(flash_score) if flash_score is not None else orig_line
        except (TypeError, ValueError):
            continue

        promo_type = None
        discount_pct = 0.0
        if is_promo:
            promo_type = "taco" if flash_score is not None else "promo"
            if orig_line > pp_line and orig_line > 0:
                discount_pct = round(((orig_line - pp_line) / orig_line) * 100.0, 1)

        rels = proj.get("relationships") or {}
        player_rel = (rels.get("new_player") or {}).get("data") or {}
        player_obj = inc_map.get((str(player_rel.get("type", "new_player")), str(player_rel.get("id", ""))), {})
        p_attrs = player_obj.get("attributes") or {}

        player_name = p_attrs.get("display_name") or p_attrs.get("name") or ""
        if not player_name:
            continue

        team_abbr = normalize_team_abbr(p_attrs.get("team", ""))
        pos = p_attrs.get("position") or "G/F"

        stat_rel = (rels.get("stat_type") or {}).get("data") or {}
        stat_obj = inc_map.get((str(stat_rel.get("type", "stat_type")), str(stat_rel.get("id", ""))), {})
        raw_stat = (stat_obj.get("attributes") or {}).get("name") or attrs.get("stat_type") or ""
        norm_stat = PRIZEPICKS_STAT_MAP.get(raw_stat.lower().strip())
        if not norm_stat:
            continue

        start_time = attrs.get("start_time") or ""
        et_date = ""
        if start_time:
            try:
                dt = datetime.fromisoformat(str(start_time).replace("Z", "+00:00"))
                et_date = dt.astimezone(ET_ZONE).strftime("%Y-%m-%d")
            except Exception:
                et_date = ""

        projections.append({
            "pp_id": str(proj.get("id", "")),
            "name": player_name,
            "player_key": normalize_player_key(player_name),
            "team": team_abbr,
            "pos": pos,
            "stat_type": norm_stat,
            "raw_stat_type": raw_stat,
            "pp_line": pp_line,
            "original_line": orig_line,
            "is_promo": is_promo,
            "promo_type": promo_type,
            "discount_pct": discount_pct,
            "line_type": line_type,
            "start_time": start_time,
            "et_date": et_date,
            "board_time": attrs.get("board_time") or "",
            "status": attrs.get("status") or "pre_game",
            "is_live": True,
        })

    return projections


def fetch_prizepicks_nba_live(
    include_alt_lines: bool = True,
    include_promos: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    urls = [
        "/".join(["https:", "", "partner-api.prizepicks.com", "projections?league_id=7&per_page=1000&single_stat=true"]),
        "/".join(["https:", "", "api.prizepicks.com", "projections?league_id=7&per_page=1000&single_stat=true"]),
    ]
    pp_headers = {
        "Origin": "/".join(["https:", "", "app.prizepicks.com"]),
        "Referer": "/".join(["https:", "", "app.prizepicks.com", ""]),
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "same-site",
    }

    last_err = "Unknown error"
    for url in urls:
        data, err = http_get_json(url, timeout=10.0, extra_headers=pp_headers)
        if data and isinstance(data.get("data"), list) and len(data["data"]) > 0:
            parsed = parse_prizepicks_payload(
                data, include_alt_lines=include_alt_lines, include_promos=include_promos
            )
            std_count = sum(1 for p in parsed if p["line_type"] == "standard")
            promo_count = sum(1 for p in parsed if p.get("is_promo"))
            return parsed, {
                "available": True,
                "source": url.split("/")[2],
                "total_projections": len(parsed),
                "standard_count": std_count,
                "promo_count": promo_count,
                "alt_count": len(parsed) - std_count - promo_count,
                "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "error": None,
            }
        last_err = err or "Upstream returned empty projections list"

    return [], {
        "available": False,
        "source": "unavailable",
        "total_projections": 0,
        "standard_count": 0,
        "promo_count": 0,
        "alt_count": 0,
        "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "error": last_err,
    }


def _norm_odds_team(name: str) -> str:
    s = str(name or "").lower().strip()
    if s.startswith("la "):
        s = "los angeles " + s[3:]
    return s


def _decode_cached_books(cached_books_raw: Dict[str, Any]) -> Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]:
    out: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for k_str, books in (cached_books_raw or {}).items():
        if "::" in k_str:
            pk, st = k_str.split("::", 1)
            out[(pk, st)] = books
    return out


def _match_odds_event_id(
    game: Dict[str, Any],
    events_list: List[Dict[str, Any]],
    date_str: str,
) -> Optional[str]:
    g_away = _norm_odds_team(game.get("away_name", ""))
    g_home = _norm_odds_team(game.get("home_name", ""))
    g_away_nick = g_away.split()[-1] if g_away else ""
    g_home_nick = g_home.split()[-1] if g_home else ""
    for ev in events_list:
        if not isinstance(ev, dict) or not ev.get("id"):
            continue
        commence = str(ev.get("commence_time", ""))
        ev_et_date = ""
        if commence:
            try:
                ev_et_date = datetime.fromisoformat(commence.replace("Z", "+00:00")).astimezone(ET_ZONE).strftime("%Y-%m-%d")
            except Exception as _exc:
                if os.environ.get("CANOPY_DEBUG"):
                    print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
        if ev_et_date and ev_et_date != date_str:
            continue
        a_name = _norm_odds_team(ev.get("away_team", ""))
        h_name = _norm_odds_team(ev.get("home_team", ""))
        a_nick = a_name.split()[-1] if a_name else ""
        h_nick = h_name.split()[-1] if h_name else ""
        if (a_name, h_name) == (g_away, g_home) or (g_away_nick and g_home_nick and (a_nick, h_nick) == (g_away_nick, g_home_nick)):
            return str(ev["id"])
        if g_away_nick and g_home_nick and ((g_away_nick in a_name and g_home_nick in h_name) or (a_nick in g_away and h_nick in g_home)):
            return str(ev["id"])
    return None


def fetch_the_odds_api_props(
    date_str: str,
    games: List[Dict[str, Any]],
    cache_path: str = DEFAULT_ODDS_CACHE_PATH,
    status_out: Optional[Dict[str, Any]] = None,
    force_odds: bool = False,
) -> Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]:
    """
    Fetches real US sportsbook player prop lines & odds from The Odds API v4
    with per-game incremental caching and monthly quota protection.
    """
    def _set_status(state: str, reason: str, **extra: Any) -> None:
        if isinstance(status_out, dict):
            status_out.clear()
            status_out.update({"state": state, "reason": reason, **extra})

    if not games:
        _set_status("skipped", "no_games")
        return {}

    now_utc = datetime.now(timezone.utc)
    now_ts = now_utc.timestamp()
    now_et = now_utc.astimezone(ET_ZONE)
    today_et = now_et.strftime("%Y-%m-%d")

    cache_data: Dict[str, Any] = {}
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as _f:
                cache_data = json.load(_f)
        except Exception:
            cache_data = {}

    cached_date = cache_data.get(date_str)
    cached_books_raw = (cached_date.get("books_by_prop") or {}) if isinstance(cached_date, dict) else {}
    books_by_prop = _decode_cached_books(cached_books_raw)
    fetched_games: List[str] = list(cached_date.get("fetched_games") or []) if isinstance(cached_date, dict) else []
    fetched_games_set = set(fetched_games)
    attempted_games_ts: Dict[str, float] = dict(cached_date.get("attempted_games_ts") or {}) if isinstance(cached_date, dict) else {}

    if date_str != today_et or (not force_odds and now_et.hour < 7):
        reason = "not_today_et" if date_str != today_et else "before_7am_et"
        _set_status("deferred", reason, cached_props=len(books_by_prop))
        return books_by_prop

    pregame_games = [g for g in games if g.get("is_pregame")]
    if not pregame_games:
        _set_status("cached", "no_pregame_games", cached_props=len(books_by_prop))
        return books_by_prop

    quota_info = cache_data.get("_quota") if isinstance(cache_data.get("_quota"), dict) else {}
    est_remaining = int(quota_info.get("remaining", 346))
    effective_ttl = ODDS_CACHE_TTL_SECONDS if est_remaining >= 150 else 28800

    missing_games = [g for g in pregame_games if g.get("matchup") not in fetched_games_set]
    if not missing_games and isinstance(cached_date, dict) and len(cached_books_raw) > 0:
        age_sec = now_ts - float(cached_date.get("fetched_ts", 0))
        if age_sec < effective_ttl:
            _set_status("cached_full", "all_pregame_games_cached", cached_props=len(books_by_prop), fetched_games=fetched_games)
            return books_by_prop
        missing_games = list(pregame_games)

    due_games = [
        g for g in missing_games
        if (now_ts - float(attempted_games_ts.get(g.get("matchup", ""), 0))) >= 2700
    ]
    if not due_games:
        _set_status(
            "cooldown",
            "missing_games_in_retry_cooldown",
            cached_props=len(books_by_prop),
            missing_games=[g.get("matchup") for g in missing_games],
        )
        return books_by_prop

    api_key = os.environ.get("ODDS_API_KEY", "").strip()
    if not api_key:
        _set_status("error", "missing_odds_api_key", cached_props=len(books_by_prop))
        return books_by_prop

    next_month = (now_et.replace(day=28) + timedelta(days=4)).replace(day=1)
    days_left = max(1, (next_month.date() - now_et.date()).days)

    spent_today = int(quota_info.get("spent_today", 0)) if quota_info.get("date") == today_et else 0

    base_url = "/".join(["https:", "", "api.the-odds-api.com", "v4/sports/basketball_nba"])
    events_url = f"{base_url}/events?apiKey={api_key}"
    events_list, ev_headers, ev_err = http_get_json_with_headers(events_url, timeout=8.0)
    if not isinstance(events_list, list):
        _set_status("error", f"events_fetch_failed:{ev_err or 'unknown'}", cached_props=len(books_by_prop))
        return books_by_prop

    rem_hdr = ev_headers.get("x-requests-remaining")
    remaining = int(float(rem_hdr)) if rem_hdr is not None else int(quota_info.get("remaining", 346))

    if len(pregame_games) >= 6 or remaining < days_left * 18:
        active_markets = {
            "player_points": "Points",
            "player_rebounds": "Rebounds",
            "player_assists": "Assists",
        }
    else:
        active_markets = dict(ODDS_API_MARKET_MAP)
    cost_per_game = len(active_markets)

    base_daily_budget = max(12, int(((remaining - 15) / max(1, days_left)) * 1.35))
    slate_target_budget = min(45, max(len(pregame_games) * cost_per_game, spent_today + len(due_games) * cost_per_game))
    daily_budget = min(max(0, remaining - 15), max(base_daily_budget, slate_target_budget))

    if remaining <= 15 or spent_today >= daily_budget:
        _set_status(
            "budget_limited",
            "remaining_or_daily_budget_exhausted",
            remaining=remaining,
            spent_today=spent_today,
            daily_budget=daily_budget,
            cached_props=len(books_by_prop),
        )
        return books_by_prop

    matched_targets: List[Tuple[str, str]] = []
    for g in due_games:
        matchup = str(g.get("matchup", ""))
        ev_id = _match_odds_event_id(g, events_list, date_str)
        if ev_id:
            matched_targets.append((ev_id, matchup))
        else:
            attempted_games_ts[matchup] = now_ts

    if not matched_targets:
        cache_data[date_str] = {
            "fetched_ts": float(cached_date.get("fetched_ts", now_ts)) if isinstance(cached_date, dict) else now_ts,
            "fetched_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fetched_games": fetched_games,
            "attempted_games_ts": attempted_games_ts,
            "books_by_prop": {f"{pk}::{st}": books for (pk, st), books in books_by_prop.items()},
        }
        try:
            tmp_c = f"{cache_path}.tmp"
            with open(tmp_c, "w", encoding="utf-8") as f:
                f.write(json.dumps(cache_data, indent=2))
            os.replace(tmp_c, cache_path)
        except Exception as _exc:
            if os.environ.get("CANOPY_DEBUG"):
                print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
        _set_status("no_events_matched", "no_odds_api_events_matched_due_games", cached_props=len(books_by_prop))
        return books_by_prop

    markets_param = ",".join(active_markets.keys())
    newly_fetched_games: List[str] = []
    budget_stopped = False

    for ev_id, matchup in matched_targets:
        if remaining - cost_per_game < 15 or spent_today + cost_per_game > daily_budget:
            budget_stopped = True
            break
        odds_url = f"{base_url}/events/{ev_id}/odds?apiKey={api_key}&regions=us&markets={markets_param}&oddsFormat=american"
        ev_odds, od_headers, _ = http_get_json_with_headers(odds_url, timeout=10.0)
        if od_headers.get("x-requests-last") is not None:
            last_cost = int(float(od_headers["x-requests-last"]))
            spent_today += last_cost
        elif isinstance(ev_odds, dict):
            spent_today += cost_per_game
        if od_headers.get("x-requests-remaining") is not None:
            remaining = int(float(od_headers["x-requests-remaining"]))
        elif isinstance(ev_odds, dict):
            remaining = max(0, remaining - cost_per_game)

        if not isinstance(ev_odds, dict):
            continue
        attempted_games_ts[matchup] = now_ts
        game_props_added = 0
        for bm in ev_odds.get("bookmakers", []):
            bm_title = str(bm.get("title") or bm.get("key") or "Sportsbook")
            for mkt in bm.get("markets", []):
                stat_name = active_markets.get(str(mkt.get("key", "")))
                if not stat_name:
                    continue
                by_player: Dict[str, Dict[str, Any]] = {}
                for oc in mkt.get("outcomes", []):
                    p_name = oc.get("description") or ""
                    side = str(oc.get("name", "")).lower()
                    pt = oc.get("point")
                    price = oc.get("price")
                    if not p_name or pt is None or price is None or side not in ("over", "under"):
                        continue
                    pk = normalize_player_key(p_name)
                    entry = by_player.setdefault(pk, {"line": float(pt)})
                    entry[side] = int(price)
                for pk, q in by_player.items():
                    if "over" in q and "under" in q:
                        books_by_prop.setdefault((pk, stat_name), {})[bm_title] = q
                        game_props_added += 1
        if game_props_added > 0:
            if matchup not in fetched_games_set:
                fetched_games.append(matchup)
                fetched_games_set.add(matchup)
            newly_fetched_games.append(matchup)

    cache_data["_quota"] = {
        "date": today_et,
        "spent_today": spent_today,
        "daily_budget": daily_budget,
        "remaining": remaining,
        "markets_per_game": cost_per_game,
        "updated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    try:
        serializable = {f"{pk}::{st}": books for (pk, st), books in books_by_prop.items()}
        cache_data[date_str] = {
            "fetched_ts": now_ts,
            "fetched_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fetched_games": fetched_games,
            "attempted_games_ts": attempted_games_ts,
            "books_by_prop": serializable,
        }
        tmp_c = f"{cache_path}.tmp"
        with open(tmp_c, "w", encoding="utf-8") as f:
            f.write(json.dumps(cache_data, indent=2))
        os.replace(tmp_c, cache_path)
    except Exception as _exc:
        if os.environ.get("CANOPY_DEBUG"):
            print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
    _set_status(
        "partial_budget" if budget_stopped else "ok",
        "fetched_live_odds",
        newly_fetched_games=newly_fetched_games,
        fetched_games=fetched_games,
        total_cached_props=len(books_by_prop),
        spent_today=spent_today,
        daily_budget=daily_budget,
        remaining=remaining,
    )
    return books_by_prop


def check_odds_quota(cache_path: str = DEFAULT_ODDS_CACHE_PATH) -> Dict[str, Any]:
    """Read-only inspection of cached Odds API quota and cached dates (0 network calls)."""
    if not os.path.isfile(cache_path):
        return {"cache_exists": False, "quota": {}, "cached_dates": []}
    try:
        with open(cache_path, "r", encoding="utf-8") as _f:
            cache_data = json.load(_f)
    except Exception as e:
        return {"cache_exists": True, "error": str(e)}
    dates = sorted(k for k in cache_data.keys() if not k.startswith("_"))
    return {
        "cache_exists": True,
        "quota": cache_data.get("_quota") or {},
        "cached_dates": dates,
        "latest_date_props": len((cache_data.get(dates[-1]) or {}).get("books_by_prop") or {}) if dates else 0,
    }


def _tool_fetch_market_slate(include_alt_lines: bool = False) -> Dict[str, Any]:
    projs, status = fetch_prizepicks_nba_live(include_alt_lines=include_alt_lines)
    by_stat: Dict[str, int] = {}
    for p in projs:
        st = p.get("stat_type", "Unknown")
        by_stat[st] = by_stat.get(st, 0) + 1
    return {
        "prizepicks_status": status,
        "counts_by_stat": by_stat,
        "sample_projections": [
            {
                "name": p["name"],
                "team": p["team"],
                "stat_type": p["stat_type"],
                "pp_line": p["pp_line"],
                "line_type": p["line_type"],
                "et_date": p["et_date"],
            }
            for p in projs[:25]
        ],
    }


AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "fetch_market_slate",
        "description": "Fetch live NBA PrizePicks projections summary and counts by stat type.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "include_alt_lines": {
                    "type": "BOOLEAN",
                    "description": "Whether to include goblin/demon alt lines (defaults to false for compact summary).",
                }
            },
        },
        "fn": _tool_fetch_market_slate,
    },
    {
        "name": "check_odds_quota",
        "description": "Check cached The Odds API v4 monthly quota remaining, daily spend, and cached dates without making network calls.",
        "parameters": {
            "type": "OBJECT",
            "properties": {},
        },
        "fn": check_odds_quota,
    },
]
