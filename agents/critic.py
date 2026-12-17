"""
Critic Agent — Pre-Tip Closing-Line Ledger, Auto-Grading, Per-Stat Auto-Tuning
& Calibration Audit Diagnostics.
"""

import concurrent.futures
import json
import os
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents.common import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_MODEL_PARAMS_PATH,
    get_et_today_str,
    normalize_player_key,
)


def update_predictions_ledger(
    date_str: str,
    props: List[Dict[str, Any]],
    logs_by_player_key: Dict[str, Dict[str, Any]],
    ledger_path: str = DEFAULT_LEDGER_PATH,
    top_5_keys: Optional[set] = None,
    slip_tiers: Optional[Dict[str, int]] = None,
    fetch_gamelog_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    1. Grades any unresolved past entries in `predictions_ledger.json` against
       actual ESPN box scores (`games_by_date`).
    2. Snapshots pre-game `standard` props for `date_str` (if not already logged).
    3. Writes updated ledger atomically and returns summary stats.
    """
    from agents import scout

    gamelog_fetcher = fetch_gamelog_fn or scout.fetch_player_gamelog_live
    stat_to_field = {
        "Points": "pts",
        "Rebounds": "reb",
        "Assists": "ast",
        "Pts+Rebs+Asts": "pra",
        "3-PT Made": "tpm",
        "Pts+Rebs": "pr",
        "Pts+Asts": "pa",
        "Rebs+Asts": "ra",
    }

    entries: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(ledger_path):
        try:
            with open(ledger_path, "r", encoding="utf-8") as _f:
                raw = json.load(_f)
            for item in raw.get("entries", []):
                if item.get("key"):
                    entries[item["key"]] = item
        except Exception:
            entries = {}

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Fetch ESPN gamelogs for any PENDING past-date players not on today's slate
    today_et = get_et_today_str()
    missing_athlete_ids: Dict[str, str] = {}
    for rec in entries.values():
        if rec.get("status") in ("HIT", "MISS", "PUSH"):
            continue
        if rec.get("date", "") <= today_et:
            pk = rec.get("player_key", "")
            pid = str(rec.get("player_id") or "").replace("espn_", "").strip()
            if pk and pk not in logs_by_player_key and pid:
                missing_athlete_ids[pk] = pid

    extra_logs: Dict[str, Dict[str, Any]] = {}
    if missing_athlete_ids:
        def _fetch_missing(kv: Tuple[str, str]) -> Tuple[str, Optional[Dict[str, Any]]]:
            return kv[0], gamelog_fetcher(kv[1])

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for pk, gl in ex.map(_fetch_missing, list(missing_athlete_ids.items())[:250]):
                if gl:
                    extra_logs[pk] = gl

    # 2. Auto-grade unresolved entries against real ESPN box scores
    for _, rec in entries.items():
        if rec.get("status") in ("HIT", "MISS", "PUSH"):
            continue
        pk = rec.get("player_key", "")
        p_info = logs_by_player_key.get(pk) or extra_logs.get(pk)
        if not p_info:
            continue
        g_actual = (p_info.get("games_by_date") or {}).get(rec.get("date", ""))
        field = stat_to_field.get(rec.get("stat_type", ""))
        if not g_actual or not field or field not in g_actual:
            continue
        actual_val = float(g_actual[field])
        line = float(rec["pp_line"])
        side = rec.get("recommended_side", "MORE")
        if actual_val == line:
            res = "PUSH"
        elif (side == "MORE" and actual_val > line) or (side == "LESS" and actual_val < line):
            res = "HIT"
        else:
            res = "MISS"
        rec["actual"] = actual_val
        rec["status"] = res
        rec["graded_at_utc"] = now_iso

    # 3. Snapshot and refresh pre-game standard predictions
    t5_set = top_5_keys or set()
    tier_map = slip_tiers or {}
    for p in props:
        if p.get("line_type") != "standard" or not p.get("is_pregame") or p.get("hit_prob") is None or p.get("player_status") == "OUT":
            continue
        p_key = normalize_player_key(p["name"])
        rec_key = f"{date_str}::{p_key}::{p['stat_type'].lower()}"
        is_t5 = rec_key in t5_set
        s_tier = int(tier_map.get(rec_key, 0))
        if rec_key not in entries:
            entries[rec_key] = {
                "key": rec_key,
                "date": date_str,
                "player_key": p_key,
                "player_id": p.get("player_id"),
                "name": p["name"],
                "team": p["team"],
                "matchup": p["matchup"],
                "stat_type": p["stat_type"],
                "opening_pp_line": p["pp_line"],
                "pp_line": p["pp_line"],
                "start_time_iso": p.get("start_time_iso"),
                "has_market_odds": bool(p.get("has_market_odds")),
                "book_line": p.get("book_line"),
                "line_discrepancy": p.get("line_discrepancy"),
                "projected": p["projected"],
                "exp_min": p["exp_min"],
                "hit_prob": p["hit_prob"],
                "edge_pct": p["edge_pct"],
                "recommended_side": p["recommended_side"],
                "is_top5_slip": is_t5,
                "slip_tier": s_tier,
                "captured_at_utc": now_iso,
                "updated_at_utc": now_iso,
                "status": "PENDING",
                "actual": None,
                "graded_at_utc": None,
            }
        elif entries[rec_key].get("status") == "PENDING":
            entries[rec_key].update({
                "pp_line": p["pp_line"],
                "has_market_odds": bool(p.get("has_market_odds")),
                "book_line": p.get("book_line"),
                "line_discrepancy": p.get("line_discrepancy"),
                "projected": p["projected"],
                "exp_min": p["exp_min"],
                "hit_prob": p["hit_prob"],
                "edge_pct": p["edge_pct"],
                "recommended_side": p["recommended_side"],
                "is_top5_slip": is_t5,
                "slip_tier": s_tier,
                "updated_at_utc": now_iso,
            })

    graded = [e for e in entries.values() if e.get("status") in ("HIT", "MISS")]
    hits = sum(1 for e in graded if e.get("status") == "HIT")
    brier = round(
        sum((float(e["hit_prob"]) - (1.0 if e["status"] == "HIT" else 0.0)) ** 2 for e in graded) / len(graded),
        4,
    ) if graded else None
    roi = round(((hits * 1.9091 - len(graded)) / len(graded)) * 100.0, 2) if graded else None

    graded_t5 = [e for e in graded if e.get("is_top5_slip")]
    hits_t5 = sum(1 for e in graded_t5 if e.get("status") == "HIT")
    t5_summary = {
        "graded_count": len(graded_t5),
        "hits": hits_t5,
        "misses": len(graded_t5) - hits_t5,
        "hit_rate": round((hits_t5 / len(graded_t5)) * 100.0, 2) if graded_t5 else None,
        "brier_score": round(
            sum((float(e["hit_prob"]) - (1.0 if e["status"] == "HIT" else 0.0)) ** 2 for e in graded_t5) / len(graded_t5),
            4,
        ) if graded_t5 else None,
        "flat_roi_pct": round(((hits_t5 * 1.9091 - len(graded_t5)) / len(graded_t5)) * 100.0, 2) if graded_t5 else None,
    }

    # 4. Auto-tune per-category shrinkage multipliers once >= 25 real graded picks exist
    stat_mults: Dict[str, float] = {}
    if len(graded) >= 25:
        by_st: Dict[str, List[Dict[str, Any]]] = {}
        for e in graded:
            by_st.setdefault(e.get("stat_type", ""), []).append(e)
        for st, sub in by_st.items():
            if len(sub) >= 10:
                avg_pred = sum(float(x["hit_prob"]) for x in sub) / len(sub)
                act_hr = sum(1.0 if x["status"] == "HIT" else 0.0 for x in sub) / len(sub)
                ratio = (act_hr - 0.50) / max(0.02, avg_pred - 0.50)
                stat_mults[st] = round(max(0.85, min(1.15, 0.70 + 0.30 * ratio)), 3)
        try:
            params_payload = {
                "updated_at_utc": now_iso,
                "graded_sample": len(graded),
                "graded_brier": brier,
                "graded_hit_rate": round((hits / len(graded)) * 100.0, 2),
                "stat_shrinkage_mult": stat_mults,
            }
            tmp_mp = f"{DEFAULT_MODEL_PARAMS_PATH}.tmp"
            with open(tmp_mp, "w", encoding="utf-8") as f:
                f.write(json.dumps(params_payload, indent=2))
            os.replace(tmp_mp, DEFAULT_MODEL_PARAMS_PATH)
        except Exception as _exc:
            if os.environ.get("CANOPY_DEBUG"):
                print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
    ledger_payload = {
        "updated_at_utc": now_iso,
        "total_logged": len(entries),
        "graded_count": len(graded),
        "hits": hits,
        "misses": len(graded) - hits,
        "hit_rate": round((hits / len(graded)) * 100.0, 2) if graded else None,
        "brier_score": brier,
        "flat_roi_pct": roi,
        "top5_slip_summary": t5_summary,
        "entries": sorted(entries.values(), key=lambda x: (x.get("date", ""), x.get("edge_pct") or 0.0), reverse=True)[:25000],
    }

    try:
        tmp_path = f"{ledger_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(ledger_payload, indent=2))
        os.replace(tmp_path, ledger_path)
    except Exception as _exc:
        if os.environ.get("CANOPY_DEBUG"):
            print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
    return {
        "total_logged": ledger_payload["total_logged"],
        "graded_count": ledger_payload["graded_count"],
        "hits": ledger_payload["hits"],
        "misses": ledger_payload["misses"],
        "hit_rate": ledger_payload["hit_rate"],
        "brier_score": ledger_payload["brier_score"],
        "flat_roi_pct": ledger_payload["flat_roi_pct"],
        "top5_slip_summary": t5_summary,
        "auto_tuned_stat_mults": stat_mults,
    }


def audit_ledger(ledger_path: str = DEFAULT_LEDGER_PATH) -> Dict[str, Any]:
    """
    Read-only diagnostic audit of `predictions_ledger.json`:
    computes overall hit rate, Brier score, ROI, Top-5 slip summary,
    category breakdown, book-agreement vs disagreement splits, and recent misses.
    """
    if not os.path.isfile(ledger_path):
        return {"ledger_exists": False, "error": "predictions_ledger.json not found"}
    try:
        with open(ledger_path, "r", encoding="utf-8") as _f:
            raw = json.load(_f)
    except Exception as e:
        return {"ledger_exists": True, "error": str(e)}

    entries = raw.get("entries") or []
    graded = [e for e in entries if e.get("status") in ("HIT", "MISS")]
    pending = [e for e in entries if e.get("status") == "PENDING"]

    def _stats(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0, "hits": 0, "hit_rate": None, "brier": None, "roi_pct": None}
        h = sum(1 for x in sub if x.get("status") == "HIT")
        b = round(sum((float(x["hit_prob"]) - (1.0 if x["status"] == "HIT" else 0.0)) ** 2 for x in sub) / len(sub), 4)
        roi = round(((h * 1.9091 - len(sub)) / len(sub)) * 100.0, 2)
        return {
            "n": len(sub),
            "hits": h,
            "hit_rate": round((h / len(sub)) * 100.0, 2),
            "brier": b,
            "roi_pct": roi,
        }

    by_stat: Dict[str, List[Dict[str, Any]]] = {}
    with_book: List[Dict[str, Any]] = []
    against_book: List[Dict[str, Any]] = []
    for e in graded:
        by_stat.setdefault(e.get("stat_type", "Unknown"), []).append(e)
        if e.get("has_market_odds") and e.get("book_line") is not None and e.get("pp_line") is not None:
            bl = float(e["book_line"])
            pl = float(e["pp_line"])
            side = e.get("recommended_side", "MORE")
            diff = (bl - pl) if side == "MORE" else (pl - bl)
            if diff >= 0.5:
                with_book.append(e)
            elif diff <= -0.5:
                against_book.append(e)

    recent_misses = [
        {
            "date": e.get("date"),
            "name": e.get("name"),
            "stat_type": e.get("stat_type"),
            "side": e.get("recommended_side"),
            "pp_line": e.get("pp_line"),
            "book_line": e.get("book_line"),
            "projected": e.get("projected"),
            "actual": e.get("actual"),
            "hit_prob": e.get("hit_prob"),
        }
        for e in graded
        if e.get("status") == "MISS"
    ][:12]

    return {
        "ledger_exists": True,
        "updated_at_utc": raw.get("updated_at_utc"),
        "total_logged": len(entries),
        "pending_count": len(pending),
        "overall": _stats(graded),
        "top5_slip": _stats([e for e in graded if e.get("is_top5_slip")]),
        "with_book_edge_05": _stats(with_book),
        "against_book_edge_05": _stats(against_book),
        "by_category": {st: _stats(sub) for st, sub in sorted(by_stat.items())},
        "recent_misses": recent_misses,
    }


def _tool_grade_pending_ledger() -> Dict[str, Any]:
    return update_predictions_ledger(get_et_today_str(), [], {})


AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "audit_ledger",
        "description": "Read-only audit of predictions_ledger.json returning hit rate, Brier score, ROI, Top-5 slip performance, category breakdown, and recent misses.",
        "parameters": {
            "type": "OBJECT",
            "properties": {},
        },
        "fn": audit_ledger,
    },
    {
        "name": "grade_pending_ledger",
        "description": "Grade any unresolved PENDING past-date entries in predictions_ledger.json using live ESPN gamelogs.",
        "parameters": {
            "type": "OBJECT",
            "properties": {},
        },
        "fn": _tool_grade_pending_ledger,
    },
]
