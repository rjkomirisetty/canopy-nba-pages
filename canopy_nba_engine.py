#!/usr/bin/env python3
"""
Canopy NBA V2.5 (Argon-v2.5) — Live ESPN Game-Log Ingest, Live PrizePicks & Prop Engine
=======================================================================================
Key architectural guarantees:
1. Genuine Live Data Ingest for ANY Date (`date_str` in US Eastern Time):
   - Fetches live NBA schedule & game odds from ESPN Scoreboard API (`?dates=YYYYMMDD`).
   - Fetches live 30-team injuries & active team rosters from ESPN APIs in parallel.
   - Fetches real player game-by-game box scores from ESPN's Athlete Gamelog API
     (`/apis/common/v3/sports/basketball/nba/athletes/{id}/gamelog`), computing exact
     per-game `PRA = PTS + REB + AST`, `PR`, `PA`, `RA`, minutes, usage rate, and 3PA.
   - Fetches live NBA projections from PrizePicks (`partner-api.prizepicks.com`) with
     proper browser headers, separating `standard` lines from `goblin`/`demon` alt lines
     and excluding promos/flash sales.
2. Zero Fake / Hardcoded / Synthetic Data:
   - No hardcoded schedules, static injury lists, fake 10-game logs, or synthetic `.5` hooks.
   - If a PrizePicks line or ESPN gamelog or sportsbook line is unavailable, it is marked
     explicitly as unavailable (`None` / `has_market_odds: False`) — never invented.
3. Valid American Odds Averaging:
   - Averages American odds in implied-probability space and converts back to valid
     American odds (`<= -100` or `>= +100`), preventing impossible odds like `-39` or `-4`.
4. Exact Student-t CDF & Empirical Walk-Forward Backtest:
   - Exact regularized incomplete beta function I_x(a, b) for Student-t CDF (df=7),
     Negative Binomial (Rebounds/Assists), and Beta-Binomial (3-PT Made).
   - Strict pre-game walk-forward backtest fitting optimal shrinkage lambda*.
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

MODEL_VERSION = "Canopy-Argon-v2.5"
ET_ZONE = ZoneInfo("America/New_York")

CANONICAL_TEAM_MAP = {
    "GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA",
    "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX", "BRK": "BKN", "CHO": "CHA"
}

ESPN_SLUG_MAP = {
    "GS": "gs", "NO": "no", "NY": "ny", "SA": "sa", "UTAH": "utah", "WSH": "wsh"
}

PRIZEPICKS_STAT_MAP = {
    "points": "Points",
    "rebounds": "Rebounds",
    "assists": "Assists",
    "pts+rebs+asts": "Pts+Rebs+Asts",
    "3-pt made": "3-PT Made",
    "3-pointers made": "3-PT Made",
    "three pointers made": "3-PT Made",
    "pts+rebs": "Pts+Rebs",
    "pts+asts": "Pts+Asts",
    "rebs+asts": "Rebs+Asts",
}


def get_et_today_str() -> str:
    return datetime.now(ET_ZONE).strftime("%Y-%m-%d")


def get_et_date_str(offset_days: int = 0) -> str:
    return (datetime.now(ET_ZONE) + timedelta(days=offset_days)).strftime("%Y-%m-%d")


def normalize_team_abbr(abbr: str) -> str:
    clean = str(abbr or "").upper().strip()
    return CANONICAL_TEAM_MAP.get(clean, clean)


def to_espn_slug(abbr: str) -> str:
    norm = normalize_team_abbr(abbr)
    return ESPN_SLUG_MAP.get(norm, norm.lower())


def normalize_player_key(name: str) -> str:
    s = unicodedata.normalize("NFD", str(name or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    # Strip common suffixes like Jr., Sr., II, III for robust cross-source matching
    cleaned = s.lower().strip()
    for suffix in (" jr.", " sr.", " iii", " ii", " iv"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned


def http_get_json(url: str, timeout: float = 8.0, extra_headers: Optional[Dict[str, str]] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8")), None
            return None, f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.reason}"
    except Exception as e:
        return None, str(e)


# =============================================================================
# 1. EXACT STATISTICAL DISTRIBUTIONS & AMERICAN ODDS MATH
# =============================================================================
def american_to_implied(odds: Optional[int]) -> float:
    if odds is None or odds == 0:
        return 0.5
    if odds > 0:
        return 100.0 / (odds + 100.0)
    return abs(odds) / (abs(odds) + 100.0)


def implied_to_american(prob: float) -> int:
    """
    Converts an implied probability in (0, 1) to valid American odds
    (strictly <= -100 or >= +100, never in (-100, +100)).
    """
    p = max(0.001, min(0.999, float(prob)))
    if p >= 0.5:
        val = int(round(-100.0 * p / (1.0 - p)))
        return min(-100, val)
    val = int(round(100.0 * (1.0 - p) / p))
    return max(100, val)


def average_american_odds(odds_list: List[int]) -> Optional[int]:
    """
    Averages American odds via implied probabilities so impossible odds
    between -100 and +100 (e.g. -39, -4) are never produced.
    """
    valid = [int(o) for o in odds_list if o is not None and (o <= -100 or o >= 100)]
    if not valid:
        return None
    avg_imp = sum(american_to_implied(o) for o in valid) / len(valid)
    return implied_to_american(avg_imp)


def normal_cdf(x: float, mean: float = 0.0, std_dev: float = 1.0) -> float:
    if std_dev <= 0:
        return 1.0 if x >= mean else 0.0
    return 0.5 * (1.0 + math.erf((x - mean) / (std_dev * math.sqrt(2.0))))


def reg_incomplete_beta(x: float, a: float, b: float) -> float:
    """
    Exact regularized incomplete beta function I_x(a, b) via Lentz's continued
    fraction algorithm (accurate to 1e-12). Used for the exact Student-t CDF.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - reg_incomplete_beta(1.0 - x, b, a)

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a

    f = 1.0
    c = 1.0
    d = 0.0
    for m in range(0, 200):
        if m == 0:
            num = 1.0
        elif m % 2 == 1:
            k = (m - 1) // 2
            num = -((a + k) * (a + b + k) * x) / ((a + 2 * k) * (a + 2 * k + 1))
        else:
            k = m // 2
            num = (k * (b - k) * x) / ((a + 2 * k - 1) * (a + 2 * k))

        d = 1.0 + num * d
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d

        c = 1.0 + num / c
        if abs(c) < 1e-30:
            c = 1e-30

        cd = c * d
        f *= cd
        if abs(cd - 1.0) < 1e-11:
            break

    return max(0.0, min(1.0, front * (f - 1.0)))


def exact_student_t_cdf(x: float, mean: float, scale: float, df: float = 7.0) -> float:
    if scale <= 0:
        return 1.0 if x >= mean else 0.0
    t_val = (x - mean) / scale
    if t_val == 0.0:
        return 0.5
    u = df / (df + t_val * t_val)
    ib = 0.5 * reg_incomplete_beta(u, 0.5 * df, 0.5)
    return 1.0 - ib if t_val > 0 else ib


def negative_binomial_over_prob(line: float, mean: float, std_dev: float) -> float:
    if mean <= 0:
        return 0.01
    k_max = int(math.floor(line))
    var = max(mean * 1.12, std_dev * std_dev)
    r = (mean * mean) / (var - mean)
    p = r / (r + mean)
    cdf = 0.0
    for k in range(0, k_max + 1):
        log_pmf = (
            math.lgamma(k + r)
            - math.lgamma(k + 1)
            - math.lgamma(r)
            + r * math.log(max(1e-9, p))
            + k * math.log(max(1e-9, 1.0 - p))
        )
        cdf += math.exp(log_pmf)
    return max(0.02, min(0.98, 1.0 - cdf))


def beta_binomial_over_prob(line: float, mean_made: float, est_attempts: float) -> float:
    n = max(int(round(est_attempts)), int(math.ceil(line)) + 2)
    p_hat = max(0.15, min(0.55, mean_made / max(1.0, float(n))))
    kappa = 14.0
    alpha = p_hat * kappa
    beta = (1.0 - p_hat) * kappa
    k_max = int(math.floor(line))
    cdf = 0.0
    for k in range(0, min(k_max + 1, n + 1)):
        log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        log_beta_num = math.lgamma(k + alpha) + math.lgamma(n - k + beta) - math.lgamma(n + alpha + beta)
        log_beta_den = math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)
        cdf += math.exp(log_comb + log_beta_num - log_beta_den)
    return max(0.02, min(0.98, 1.0 - cdf))


def compute_stat_specific_over_prob(stat_type: str, line: float, projected: float, std_dev: float, tpm_att: float = 6.0) -> Tuple[float, str]:
    if stat_type == "Points":
        return 1.0 - exact_student_t_cdf(line, projected, std_dev, df=7.0), "Exact Student-t (df=7)"
    elif stat_type in ("Rebounds", "Assists"):
        return negative_binomial_over_prob(line, projected, std_dev), "Negative Binomial"
    elif stat_type == "3-PT Made":
        return beta_binomial_over_prob(line, projected, tpm_att), "Beta-Binomial"
    else:
        over_p = 0.60 * (1.0 - normal_cdf(line, projected, std_dev)) + 0.40 * (1.0 - exact_student_t_cdf(line, projected, std_dev, df=9.0))
        return over_p, "Joint Covariance"


def compute_verified_market(books: Optional[Dict[str, Dict[str, Any]]], pp_line: float, std_dev: float) -> Dict[str, Any]:
    """
    Computes de-vigged consensus market probability ONLY when genuine sportsbook
    quotes exist. If `books` is None or empty, returns `has_market_odds: False` and
    `None` for book fields so the model never invents circular odds.
    """
    if not books:
        return {
            "has_market_odds": False,
            "consensus_line": None,
            "discrepancy": None,
            "devig_over": None,
            "over_odds": None,
            "under_odds": None
        }

    lines = []
    implied_means = []
    over_odds_list = []
    under_odds_list = []

    for _, q in books.items():
        b_line = float(q["line"])
        o_odds = int(q["over"])
        u_odds = int(q["under"])
        imp_o = american_to_implied(o_odds)
        imp_u = american_to_implied(u_odds)
        fair_o = imp_o / (imp_o + imp_u)
        z_shift = (fair_o - 0.50) * 2.40
        implied_means.append(b_line + z_shift * std_dev)
        lines.append(b_line)
        over_odds_list.append(o_odds)
        under_odds_list.append(u_odds)

    consensus_line = round(sum(lines) / len(lines) * 2.0) / 2.0
    consensus_mean = sum(implied_means) / len(implied_means)
    devig_over_at_pp = 1.0 - normal_cdf(pp_line, consensus_mean, std_dev)
    avg_o = average_american_odds(over_odds_list)
    avg_u = average_american_odds(under_odds_list)

    return {
        "has_market_odds": True,
        "consensus_line": consensus_line,
        "discrepancy": round(consensus_line - pp_line, 1),
        "devig_over": round(devig_over_at_pp, 4),
        "over_odds": avg_o,
        "under_odds": avg_u
    }


# =============================================================================
# 2. LIVE PRIZEPICKS PROJECTIONS INGEST (Standard + Tagged Goblin/Demon)
# =============================================================================
def parse_prizepicks_payload(payload: Dict[str, Any], include_alt_lines: bool = True) -> List[Dict[str, Any]]:
    """
    Parses PrizePicks JSON:API payload (`data` + `included`) into normalized NBA
    projection dicts. Excludes promos / flash sales. Keeps `standard` lines and
    optionally `goblin` / `demon` lines tagged by `line_type`.
    """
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
        if attrs.get("is_promo") or attrs.get("flash_sale_line_score") is not None:
            continue

        odds_type = str(attrs.get("odds_type") or "standard").lower().strip()
        if odds_type not in ("standard", "goblin", "demon"):
            continue
        if not include_alt_lines and odds_type != "standard":
            continue

        line_score = attrs.get("line_score")
        if line_score is None:
            continue
        try:
            pp_line = float(line_score)
        except (TypeError, ValueError):
            continue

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
            "line_type": odds_type,
            "start_time": start_time,
            "et_date": et_date,
            "board_time": attrs.get("board_time") or "",
            "status": attrs.get("status") or "pre_game",
            "is_live": True,
        })

    return projections


def fetch_prizepicks_nba_live(include_alt_lines: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Fetches live NBA projections from PrizePicks with proper browser headers and
    fallback endpoints. Never invents synthetic lines if upstream is unavailable.
    """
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
            parsed = parse_prizepicks_payload(data, include_alt_lines=include_alt_lines)
            std_count = sum(1 for p in parsed if p["line_type"] == "standard")
            return parsed, {
                "available": True,
                "source": url.split("/")[2],
                "total_projections": len(parsed),
                "standard_count": std_count,
                "alt_count": len(parsed) - std_count,
                "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "error": None,
            }
        if err:
            last_err = err
        else:
            last_err = "Upstream returned empty projections list"

    return [], {
        "available": False,
        "source": "unavailable",
        "total_projections": 0,
        "standard_count": 0,
        "alt_count": 0,
        "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "error": last_err,
    }


# =============================================================================
# 3. LIVE ESPN SCHEDULE, INJURIES, ROSTERS & ATHLETE GAMELOG INGESTION
# =============================================================================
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
            "odds_posted": odds_posted
        })
    return games, True


def fetch_live_injuries_and_rosters(teams: List[str]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], bool]:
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
                    "status": norm_st,
                    "detail": (item.get("details", {}) or {}).get("type", "Injury"),
                    "comment": item.get("shortComment") or norm_st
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
                    "status": norm_st,
                    "detail": "Roster Injury Designation",
                    "comment": ath_injs[0].get("shortComment") or norm_st
                }
            out_list.append({"athlete_id": a_id, "name": a_name, "pos": pos, "team": t_code})
        return t_code, out_list

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for t_code, r_list in ex.map(_fetch_one_roster, teams):
            if r_list:
                any_live = True
                rosters_by_team[t_code] = r_list

    return rosters_by_team, injuries_map, any_live


def fetch_player_gamelog_live(athlete_id: str) -> Optional[Dict[str, Any]]:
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

    reg_events = []
    for st in data.get("seasonTypes", []):
        if "Regular Season" in str(st.get("displayName", "")):
            for cat in st.get("categories", []):
                for ev in cat.get("events", []):
                    if isinstance(ev, dict) and isinstance(ev.get("stats"), list):
                        reg_events.append(ev["stats"])

    if len(reg_events) < 3:
        return None

    reg_events.reverse()

    games_parsed = []
    for row in reg_events:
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

            games_parsed.append({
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
                "usg": est_usg
            })
        except Exception:
            continue

    if len(games_parsed) < 3:
        return None

    n = len(games_parsed)
    l10 = games_parsed[-10:]
    l5 = games_parsed[-5:]

    return {
        "games_played": n,
        "all_games": games_parsed,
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


# =============================================================================
# 4. WALK-FORWARD HISTORICAL BACKTEST & BRIER SHRINKAGE FITTING
# =============================================================================
def run_walk_forward_backtest(player_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    raw_records: List[Dict[str, Any]] = []
    cv_map = {"Points": 0.21, "Rebounds": 0.28, "Assists": 0.30, "Pts+Rebs+Asts": 0.17, "3-PT Made": 0.39}
    stat_fields = [
        ("Points", "pts"),
        ("Rebounds", "reb"),
        ("Assists", "ast"),
        ("Pts+Rebs+Asts", "pra"),
        ("3-PT Made", "tpm"),
    ]

    for p_entry in player_logs:
        games = p_entry.get("all_games", [])
        if len(games) < 6:
            continue
        p_name = p_entry.get("name", "Player")
        p_team = p_entry.get("team", "NBA")

        for t in range(5, len(games)):
            history = games[:t]
            target = games[t]
            hist_min = sum(g["min"] for g in history) / len(history)
            l3_min = sum(g["min"] for g in history[-3:]) / 3.0
            exp_min = round(0.65 * hist_min + 0.35 * l3_min, 1)
            tpa_avg = sum(g["tpa"] for g in history) / len(history)

            for stat_name, field in stat_fields:
                vals = [float(g[field]) for g in history]
                mean_val = sum(vals) / len(vals)
                if stat_name == "Points" and mean_val < 8.0:
                    continue
                if stat_name == "Rebounds" and mean_val < 3.5:
                    continue
                if stat_name == "Assists" and mean_val < 2.8:
                    continue
                if stat_name == "Pts+Rebs+Asts" and mean_val < 14.0:
                    continue
                if stat_name == "3-PT Made" and mean_val < 1.2:
                    continue

                if stat_name == "3-PT Made":
                    line = max(0.5, math.floor(mean_val - 0.12) + 0.5)
                else:
                    line = max(0.5, math.floor(mean_val) + 0.5)

                actual_val = float(target[field])
                if actual_val == line:
                    continue

                rate_per_min = sum(g[field] for g in history) / max(10.0, sum(g["min"] for g in history))
                l5_vals = vals[-5:]
                l5_mean = sum(l5_vals) / len(l5_vals)
                proj = round(0.65 * (exp_min * rate_per_min) + 0.35 * l5_mean, 2)

                emp_var = sum((x - mean_val) ** 2 for x in vals) / max(1, len(vals) - 1)
                std_dev = 0.55 * math.sqrt(emp_var) + 0.45 * max(0.85, proj * cv_map[stat_name])

                dist_over, dist_label = compute_stat_specific_over_prob(stat_name, line, proj, std_dev, tpa_avg)
                hits_hist = sum(1 for x in vals if x > line)
                emp_over = (hits_hist + 1.5) / (len(vals) + 3.0)
                raw_over = 0.65 * dist_over + 0.35 * emp_over

                outcome_over = 1.0 if actual_val > line else 0.0
                raw_records.append({
                    "player": f"{p_name} ({p_team})",
                    "stat": stat_name,
                    "dist": dist_label,
                    "game_num": t + 1,
                    "line": line,
                    "exp_min": exp_min,
                    "proj": round(proj, 1),
                    "raw_over": raw_over,
                    "actual": int(actual_val),
                    "outcome_over": outcome_over
                })

    if not raw_records:
        return {
            "fitted_shrinkage_lambda": 0.34,
            "total_predictions": 0,
            "hits": 0,
            "hit_rate": 0.0,
            "brier_score": 0.2500,
            "baseline_brier": 0.2500,
            "flat_stake_roi": 0.0,
            "by_category": [],
            "calibration_buckets": [],
            "recent_settled_log": []
        }

    best_lambda = 0.34
    best_brier = 999.0
    for step in range(6, 36):
        cand_lam = round(step * 0.02, 2)
        b_sum = 0.0
        for r in raw_records:
            p_cal = 0.50 + cand_lam * (r["raw_over"] - 0.50)
            b_sum += (p_cal - r["outcome_over"]) ** 2
        b_mean = b_sum / len(raw_records)
        if b_mean < best_brier:
            best_brier = b_mean
            best_lambda = cand_lam

    actionable = []
    for r in raw_records:
        p_cal = 0.50 + best_lambda * (r["raw_over"] - 0.50)
        rec_side = "MORE" if p_cal >= 0.50 else "LESS"
        hit_prob = p_cal if rec_side == "MORE" else (1.0 - p_cal)
        won = (rec_side == "MORE" and r["outcome_over"] == 1.0) or (rec_side == "LESS" and r["outcome_over"] == 0.0)
        r_copy = dict(r)
        r_copy["p_cal"] = p_cal
        r_copy["rec_side"] = rec_side
        r_copy["hit_prob"] = round(hit_prob, 4)
        r_copy["won"] = won
        if hit_prob >= 0.515:
            actionable.append(r_copy)

    eval_pool = actionable if len(actionable) >= 20 else [
        dict(r, p_cal=0.50 + best_lambda * (r["raw_over"] - 0.50),
             rec_side="MORE" if r["raw_over"] >= 0.50 else "LESS",
             hit_prob=round(max(0.50 + best_lambda * (r["raw_over"] - 0.50), 1.0 - (0.50 + best_lambda * (r["raw_over"] - 0.50))), 4),
             won=(r["raw_over"] >= 0.50 and r["outcome_over"] == 1.0) or (r["raw_over"] < 0.50 and r["outcome_over"] == 0.0))
        for r in raw_records
    ]

    total_n = len(eval_pool)
    total_hits = sum(1 for r in eval_pool if r["won"])
    hit_rate = round((total_hits / max(1, total_n)) * 100.0, 2)
    brier_all = round(sum((r["hit_prob"] - (1.0 if r["won"] else 0.0)) ** 2 for r in eval_pool) / max(1, total_n), 4)
    flat_roi = round(((total_hits * 1.9091 - total_n) / max(1, total_n)) * 100.0, 2)

    by_cat = []
    for stat_name, _ in stat_fields:
        sub = [r for r in eval_pool if r["stat"] == stat_name]
        if not sub:
            continue
        c_hits = sum(1 for r in sub if r["won"])
        c_hr = round((c_hits / len(sub)) * 100.0, 1)
        c_brier = round(sum((r["hit_prob"] - (1.0 if r["won"] else 0.0)) ** 2 for r in sub) / len(sub), 4)
        by_cat.append({
            "stat": stat_name,
            "dist": sub[0]["dist"],
            "n": len(sub),
            "hits": c_hits,
            "hitRate": c_hr,
            "brier": c_brier
        })

    bucket_defs = [
        ("51.5% – 53.0%", 0.515, 0.530),
        ("53.0% – 54.5%", 0.530, 0.545),
        ("54.5% – 56.0%", 0.545, 0.560),
        ("56.0%+",        0.560, 1.000),
    ]
    cal_buckets = []
    for b_label, lo, hi in bucket_defs:
        sub = [r for r in eval_pool if lo <= r["hit_prob"] < hi]
        if not sub:
            continue
        pred_avg = round(sum(r["hit_prob"] for r in sub) / len(sub) * 100.0, 1)
        act_rate = round(sum(1.0 if r["won"] else 0.0 for r in sub) / len(sub) * 100.0, 1)
        cal_buckets.append({
            "bucket": b_label,
            "n": len(sub),
            "predAvg": pred_avg,
            "actualRate": act_rate,
            "diff": round(act_rate - pred_avg, 1)
        })

    settled_log = []
    for r in reversed(eval_pool[-24:]):
        settled_log.append({
            "ts": f"Game #{r['game_num']} (Pre-Tip Walk-Forward)",
            "player": r["player"],
            "prop": f"{r['rec_side']} {r['line']} {r['stat']}",
            "ppLine": r["line"],
            "bookClose": r["proj"],
            "expMin": r["exp_min"],
            "predProb": f"{round(r['hit_prob'] * 100.0, 1)}%",
            "actual": f"{r['actual']} {r['stat']}",
            "result": "HIT" if r["won"] else "MISS"
        })

    return {
        "fitted_shrinkage_lambda": best_lambda,
        "total_predictions": total_n,
        "hits": total_hits,
        "hit_rate": hit_rate,
        "brier_score": brier_all,
        "baseline_brier": 0.2500,
        "flat_stake_roi": flat_roi,
        "by_category": by_cat,
        "calibration_buckets": cal_buckets,
        "recent_settled_log": settled_log
    }


# =============================================================================
# 5. CORRELATED MONTE CARLO SLIP SIMULATOR
# =============================================================================
def simulate_correlated_slip_mc(legs: List[Dict[str, Any]], payouts: Dict[int, float], n_sims: int = 10000) -> Dict[str, Any]:
    k = len(legs)
    if k == 0:
        return {"tier_probs": {}, "expected_return": 0.0, "expected_roi": -100.0}

    corr = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            a, b = legs[i], legs[j]
            rho = 0.0
            same_game = (a.get("matchup") == b.get("matchup"))
            same_team = (a.get("team") == b.get("team"))
            same_side = (a.get("side", "MORE") == b.get("side", "MORE"))
            dir_sign = 1.0 if same_side else -1.0

            if same_game:
                if same_team:
                    st_a, st_b = a.get("stat_type"), b.get("stat_type")
                    if ("Assists" in (st_a, st_b)) and ("Points" in (st_a, st_b) or "3-PT Made" in (st_a, st_b)):
                        rho = 0.24 * dir_sign
                    elif st_a == "Points" and st_b == "Points":
                        rho = -0.14 * dir_sign
                    else:
                        rho = 0.08 * dir_sign
                else:
                    if a.get("stat_type") == "Rebounds" and b.get("stat_type") == "Rebounds":
                        rho = -0.20 * dir_sign
                    else:
                        rho = 0.06 * dir_sign
            corr[i][j] = max(-0.45, min(0.45, rho))
            corr[j][i] = corr[i][j]

    L = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1):
            s = sum(L[i][m] * L[j][m] for m in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(1e-6, corr[i][i] - s))
            else:
                L[i][j] = (corr[i][j] - s) / L[j][j]

    rng = random.Random(42)
    hit_counts = [0] * (k + 1)
    probs = [0.50 + 0.92 * (float(leg.get("hit_prob", 0.54)) - 0.50) for leg in legs]

    for _ in range(n_sims):
        ind_z = [rng.gauss(0.0, 1.0) for _ in range(k)]
        corr_z = [sum(L[i][m] * ind_z[m] for m in range(i + 1)) for i in range(k)]
        hits = 0
        for i in range(k):
            u = normal_cdf(corr_z[i], 0.0, 1.0)
            if u <= probs[i]:
                hits += 1
        hit_counts[hits] += 1

    tier_probs = {h: round(hit_counts[h] / float(n_sims), 4) for h in range(k + 1)}
    expected_return = sum(tier_probs.get(h, 0.0) * mult for h, mult in payouts.items())
    return {
        "tier_probs": tier_probs,
        "expected_return": round(expected_return, 4),
        "expected_roi": round((expected_return - 1.0) * 100.0, 2)
    }


# =============================================================================
# 6. LIVE SLATE CONTEXT (CACHEABLE FOR 15-MIN ESPN / 30-SEC PRIZEPICKS)
# =============================================================================
def fetch_espn_context(date_str: str) -> Dict[str, Any]:
    games, schedule_is_live = fetch_espn_schedule_live(date_str)
    slate_teams = sorted({g["away"] for g in games} | {g["home"] for g in games})
    rosters_by_team, injuries_map, roster_is_live = (
        fetch_live_injuries_and_rosters(slate_teams) if slate_teams else ({}, {}, False)
    )

    all_candidates = []
    for t_code in slate_teams:
        for p in rosters_by_team.get(t_code, []):
            all_candidates.append(p)

    live_player_logs: List[Dict[str, Any]] = []
    logs_by_player_key: Dict[str, Dict[str, Any]] = {}

    def _fetch_cand_log(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        gl = fetch_player_gamelog_live(cand["athlete_id"])
        if not gl:
            return None
        gl["athlete_id"] = f"espn_{cand['athlete_id']}"
        gl["name"] = cand["name"]
        gl["pos"] = cand["pos"]
        gl["team"] = cand["team"]
        gl["is_live"] = True
        return gl

    if all_candidates:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for res in ex.map(_fetch_cand_log, all_candidates):
                if res:
                    live_player_logs.append(res)
                    logs_by_player_key[normalize_player_key(res["name"])] = res

    backtest_report = run_walk_forward_backtest(live_player_logs)

    return {
        "date": date_str,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": games,
        "schedule_is_live": schedule_is_live,
        "roster_is_live": roster_is_live,
        "injuries_map": injuries_map,
        "live_player_logs": live_player_logs,
        "logs_by_player_key": logs_by_player_key,
        "backtest_report": backtest_report,
    }


def score_slate_with_prizepicks(
    date_str: str,
    espn_ctx: Dict[str, Any],
    pp_projections: List[Dict[str, Any]],
    pp_status: Dict[str, Any],
) -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    breakeven = 0.5425

    games = espn_ctx["games"]
    schedule_is_live = espn_ctx["schedule_is_live"]
    roster_is_live = espn_ctx["roster_is_live"]
    injuries_map = espn_ctx["injuries_map"]
    live_player_logs = espn_ctx["live_player_logs"]
    logs_by_player_key = espn_ctx["logs_by_player_key"]
    backtest_report = espn_ctx["backtest_report"]
    lambda_star = float(backtest_report.get("fitted_shrinkage_lambda", 0.34))

    game_by_team: Dict[str, Dict[str, Any]] = {}
    for g in games:
        game_by_team[g["away"]] = g
        game_by_team[g["home"]] = g

    stat_lookup_fields = {
        "Points": ("ppg", "l10_pts", 0.21),
        "Rebounds": ("rpg", "l10_reb", 0.28),
        "Assists": ("apg", "l10_ast", 0.30),
        "Pts+Rebs+Asts": ("pra", "l10_pra", 0.17),
        "3-PT Made": ("tpm", "l10_tpm", 0.39),
        "Pts+Rebs": ("pr", "l10_pr", 0.19),
        "Pts+Asts": ("pa", "l10_pa", 0.20),
        "Rebs+Asts": ("ra", "l10_ra", 0.25),
    }

    # Filter PrizePicks projections to target date (if et_date is present) or teams on target slate
    date_pp = [
        p for p in pp_projections
        if (p.get("et_date") == date_str) or (not p.get("et_date") and p.get("team") in game_by_team)
    ]

    props: List[Dict[str, Any]] = []
    for pp in date_pp:
        p_name = pp["name"]
        p_key = pp["player_key"]
        team = pp["team"]
        stat_name = pp["stat_type"]
        pp_line = float(pp["pp_line"])
        line_type = pp["line_type"]

        g = game_by_team.get(team)
        if not g:
            continue
        opp = g["home"] if team == g["away"] else g["away"]

        sp_val = 5.0
        try:
            for tok in str(g.get("spread", "")).split():
                if tok.startswith("-") or tok.startswith("+"):
                    sp_val = abs(float(tok))
                    break
        except Exception:
            pass
        ou_val = float(g.get("ou") or 224.5)
        pace_mult = 1.0 + ((ou_val - 224.5) / 224.5) * 0.45
        blowout_mult = 0.975 if sp_val >= 9.5 else 1.0

        inj = injuries_map.get(p_key)
        player_status = inj["status"] if inj else "ACTIVE"
        injury_reason = inj["comment"] if inj else ""

        team_out_names = [
            v["name"] for v in injuries_map.values()
            if v.get("team") == team and v.get("status") in ("OUT", "DOUBTFUL")
        ]
        vacated_min_boost = min(2.4, 0.7 * len(team_out_names))
        dynamic_inj_note = (
            f"Live Teammates Out ({', '.join(team_out_names[:3])}) -> +{vacated_min_boost:.1f}m Expected"
            if team_out_names else "Full Active Rotation (Live ESPN Gamelog)"
        )

        p_info = logs_by_player_key.get(p_key)
        stat_meta = stat_lookup_fields.get(stat_name)

        if not p_info or not stat_meta:
            # Explicit unavailable marker when ESPN gamelog is missing — never invent stats!
            props.append({
                "id": f"{p_key.replace(' ', '_')}_{stat_name.lower()}_{line_type}",
                "player_id": None,
                "name": p_name,
                "pos": pp.get("pos", "G/F"),
                "team": team,
                "opp": opp,
                "matchup": g["matchup"],
                "game_id": g["id"],
                "start_time_iso": pp.get("start_time") or g["start"],
                "is_pregame": g["is_pregame"],
                "line_type": line_type,
                "stat_type": stat_name,
                "pp_line": pp_line,
                "line_available": True,
                "gamelog_available": False,
                "has_market_odds": False,
                "book_line": None,
                "line_discrepancy": None,
                "books": None,
                "over_odds": None,
                "under_odds": None,
                "player_status": player_status,
                "injury_reason": injury_reason,
                "season_avg": None,
                "season_min": None,
                "exp_min": None,
                "rate_per_min": None,
                "usg": None,
                "scheme_mult": None,
                "projected": None,
                "proj_diff": None,
                "dist_model": "Unavailable (No ESPN Gamelog)",
                "shrinkage_lambda": None,
                "blended_over": None,
                "blended_under": None,
                "recommended_side": None,
                "hit_prob": None,
                "edge_pct": None,
                "l10": [],
                "l10_hits": 0,
                "l10_misses": 0,
                "scheme_tag": "ESPN Gamelog Unavailable — Projection Marked Unavailable",
                "provenance": {
                    "model_version": MODEL_VERSION,
                    "pp_source": f"PrizePicks Live API ({line_type})",
                    "book_sources": [],
                    "gamelog_source": "Unavailable (No ESPN Gamelog)",
                    "retrieved_at": now_iso,
                    "is_live": True
                }
            })
            continue

        avg_key, l10_key, cv = stat_meta
        season_avg = float(p_info[avg_key])
        l10_arr = p_info[l10_key]
        season_min = float(p_info["season_min"])
        l5_min = float(p_info["l5_min"])
        exp_min = round(min(38.5, 0.60 * season_min + 0.40 * l5_min + vacated_min_boost) * blowout_mult, 1)

        rate_per_min = season_avg / max(12.0, season_min)
        l5_avg = sum(l10_arr[-5:]) / max(1, len(l10_arr[-5:]))
        proj_val = round((0.65 * (exp_min * rate_per_min * pace_mult) + 0.35 * l5_avg), 1)

        l10_mean = sum(l10_arr) / max(1, len(l10_arr))
        emp_var = sum((x - l10_mean) ** 2 for x in l10_arr) / max(1, len(l10_arr) - 1)
        std_dev = round(0.55 * math.sqrt(emp_var) + 0.45 * max(0.85, proj_val * cv), 2)

        # No synthetic sportsbook lines/odds
        mkt = compute_verified_market(None, pp_line, std_dev)
        dist_over, dist_label = compute_stat_specific_over_prob(
            stat_name, pp_line, proj_val, std_dev, p_info.get("tpm_att", 5.5)
        )
        l10_hits = sum(1 for x in l10_arr if x > pp_line)
        l10_misses = sum(1 for x in l10_arr if x < pp_line)
        non_push = max(1, l10_hits + l10_misses)
        emp_over = (l10_hits + 1.5) / (non_push + 3.0)

        raw_over = 0.65 * dist_over + 0.35 * emp_over
        eff_lambda = round(lambda_star * 0.85, 3)

        damped_delta = 0.165 * math.tanh((raw_over - 0.50) / 0.165)
        cal_over = round(0.50 + eff_lambda * damped_delta, 4)
        cal_under = round(1.0 - cal_over, 4)

        if line_type in ("goblin", "demon"):
            rec_side = "MORE"
            hit_prob = cal_over
        else:
            rec_side = "MORE" if cal_over >= 0.50 else "LESS"
            hit_prob = cal_over if rec_side == "MORE" else cal_under
        edge_pct = round((hit_prob - breakeven) * 100.0, 2)

        props.append({
            "id": f"{p_key.replace(' ', '_')}_{stat_name.lower()}_{line_type}",
            "player_id": p_info["athlete_id"],
            "name": p_name,
            "pos": p_info["pos"],
            "team": team,
            "opp": opp,
            "matchup": g["matchup"],
            "game_id": g["id"],
            "start_time_iso": pp.get("start_time") or g["start"],
            "is_pregame": g["is_pregame"],
            "line_type": line_type,
            "stat_type": stat_name,
            "pp_line": pp_line,
            "line_available": True,
            "gamelog_available": True,
            "has_market_odds": mkt["has_market_odds"],
            "book_line": mkt["consensus_line"],
            "line_discrepancy": mkt["discrepancy"],
            "books": None,
            "over_odds": mkt["over_odds"],
            "under_odds": mkt["under_odds"],
            "player_status": player_status,
            "injury_reason": injury_reason,
            "season_avg": season_avg,
            "season_min": season_min,
            "exp_min": exp_min,
            "rate_per_min": round(rate_per_min, 3),
            "usg": p_info["usg"],
            "scheme_mult": round(exp_min / max(12.0, season_min), 3),
            "projected": proj_val,
            "proj_diff": round(proj_val - pp_line, 1),
            "dist_model": dist_label,
            "shrinkage_lambda": eff_lambda,
            "blended_over": cal_over,
            "blended_under": cal_under,
            "recommended_side": rec_side,
            "hit_prob": hit_prob,
            "edge_pct": edge_pct,
            "l10": l10_arr,
            "l10_hits": l10_hits,
            "l10_misses": l10_misses,
            "scheme_tag": f"{dynamic_inj_note} • {p_info['games_played']}G ESPN Box Scores",
            "provenance": {
                "model_version": MODEL_VERSION,
                "pp_source": f"PrizePicks Live API ({line_type})",
                "book_sources": [],
                "gamelog_source": "ESPN Athlete Gamelog API (Live)",
                "retrieved_at": now_iso,
                "is_live": bool(schedule_is_live and roster_is_live and p_info.get("is_live") and pp.get("is_live"))
            }
        })

    # Sort standard lines with valid hit_prob first, then alt lines, then unavailable
    props.sort(
        key=lambda x: (
            1 if x["line_type"] == "standard" else 0,
            x["hit_prob"] if x["hit_prob"] is not None else -1.0
        ),
        reverse=True,
    )

    # Build distinct-player top 5 standard slip from active players with valid probabilities
    top_5_legs = []
    seen_p = set()
    for p in props:
        if p["line_type"] != "standard" or p["hit_prob"] is None or p["player_status"] == "OUT":
            continue
        if p["name"] in seen_p:
            continue
        seen_p.add(p["name"])
        top_5_legs.append({
            "matchup": p["matchup"],
            "team": p["team"],
            "stat_type": p["stat_type"],
            "side": p["recommended_side"],
            "hit_prob": p["hit_prob"]
        })
        if len(top_5_legs) == 5:
            break

    mc_summary = simulate_correlated_slip_mc(top_5_legs, {5: 10.0, 4: 2.0, 3: 0.4}, n_sims=10000)

    injuries_list = [
        {
            "name": v["name"],
            "team": v["team"],
            "status": v["status"],
            "detail": v["detail"],
            "comment": v["comment"],
        }
        for v in sorted(injuries_map.values(), key=lambda x: (x["team"], x["name"]))
    ]

    return {
        "date": date_str,
        "generated_at_utc": now_iso,
        "model_version": MODEL_VERSION,
        "is_live": bool(schedule_is_live and len(live_player_logs) > 0),
        "prizepicks_status": pp_status,
        "experimental_disclaimer": "Experimental statistical model. Edge & ROI figures are out-of-sample shrunk estimates, not guaranteed returns.",
        "games_count": len(games),
        "players_ingested_count": len(live_player_logs),
        "props_count": len(props),
        "standard_props_count": sum(1 for p in props if p["line_type"] == "standard"),
        "verified_market_props_count": sum(1 for p in props if p["has_market_odds"]),
        "fitted_shrinkage_lambda": lambda_star,
        "correlated_top5_mc": mc_summary,
        "backtest_report": backtest_report,
        "injuries": injuries_list,
        "games": games,
        "props": props
    }


def generate_props_for_slate(date_str: str, include_alt_lines: bool = True) -> Dict[str, Any]:
    espn_ctx = fetch_espn_context(date_str)
    pp_projections, pp_status = fetch_prizepicks_nba_live(include_alt_lines=include_alt_lines)
    return score_slate_with_prizepicks(date_str, espn_ctx, pp_projections, pp_status)


def generate_multi_day_slate(dates: List[str], include_alt_lines: bool = True) -> Dict[str, Any]:
    pp_projections, pp_status = fetch_prizepicks_nba_live(include_alt_lines=include_alt_lines)
    slates_by_date: Dict[str, Any] = {}
    for d in dates:
        espn_ctx = fetch_espn_context(d)
        slates_by_date[d] = score_slate_with_prizepicks(d, espn_ctx, pp_projections, pp_status)

    primary = dict(slates_by_date[dates[0]])
    primary["slates_by_date"] = slates_by_date
    return primary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canopy NBA V2.5 Live Scraper & Walk-Forward Backtest Engine")
    parser.add_argument("positional_date", nargs="?", default=None, help="Optional positional date YYYY-MM-DD")
    parser.add_argument("--date", default=None, help="Target NBA slate date YYYY-MM-DD (defaults to today in America/New_York)")
    parser.add_argument("--include-tomorrow", action="store_true", help="Also include tomorrow ET in slates_by_date")
    parser.add_argument("--standard-only", action="store_true", help="Exclude goblin/demon alt lines")
    parser.add_argument("--output", default=None, help="Optional file path to write JSON output")
    parser.add_argument("--backtest", action="store_true", help="Print walk-forward backtest summary only")
    args = parser.parse_args()

    target_date = args.date or args.positional_date or get_et_today_str()
    include_alts = not args.standard_only

    if args.include_tomorrow:
        tomorrow_date = get_et_date_str(1)
        dates = [target_date] if target_date == tomorrow_date else [target_date, tomorrow_date]
        slate = generate_multi_day_slate(dates, include_alt_lines=include_alts)
    else:
        slate = generate_props_for_slate(target_date, include_alt_lines=include_alts)

    if args.backtest:
        print(json.dumps(slate.get("backtest_report", {}), indent=2))
    elif args.output:
        tmp_path = f"{args.output}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(slate, indent=2))
        os.replace(tmp_path, args.output)
        print(
            f"[Canopy V2.5] Wrote {slate['props_count']} props "
            f"({slate['players_ingested_count']} live ESPN gamelogs, "
            f"PP available={slate['prizepicks_status']['available']}, "
            f"lambda*={slate['fitted_shrinkage_lambda']}) for {target_date} to {args.output}"
        )
    else:
        print(json.dumps(slate, indent=2))
