"""
Picker Agent — Optimal PrizePicks Slip Builder with Promo/Taco Anchoring,
Correlated Monte Carlo Verification & Quarter-Kelly Bankroll Sizing.
"""

import itertools
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from agents import quant
from agents.common import BASE_DIR, normalize_player_key

SLIP_PAYOUTS: Dict[str, Tuple[int, Dict[int, float]]] = {
    "2_power": (2, {2: 3.0}),
    "3_power": (3, {3: 5.0}),
    "3_flex": (3, {3: 2.25, 2: 1.25}),
    "4_flex": (4, {4: 5.0, 3: 1.5}),
    "5_flex": (5, {5: 10.0, 4: 2.0, 3: 0.4}),
    "6_flex": (6, {6: 25.0, 5: 2.0, 4: 0.4}),
}


def _candidate_score(p: Dict[str, Any]) -> Tuple[int, float, float]:
    """
    Ranks candidate legs for slip construction:
      Tier 4: Discounted Taco / Promo leg (flash sale or free square)
      Tier 3: Standard With-Book >= 0.5 discrepancy
      Tier 2: High-confidence model edge (hit_prob >= 0.57)
      Tier 1: Standard +EV (>= 1.5% edge)
      Tier 0: Marginal / alt
    """
    is_promo = bool(p.get("is_promo")) or p.get("line_type") == "promo"
    hit_p = float(p.get("hit_prob") or 0.5)
    edge_v = float(p.get("edge_pct") or -999.0)
    z_val = float(p.get("z_score") or 0.0)
    has_mkt = bool(p.get("has_market_odds"))
    book_line = p.get("book_line")
    pp_line = float(p.get("pp_line") or 0.0)
    side = p.get("recommended_side", "MORE")

    book_diff_s = 0.0
    if has_mkt and book_line is not None:
        book_diff_s = (float(book_line) - pp_line) if side == "MORE" else (pp_line - float(book_line))

    if is_promo:
        tier = 4
    elif has_mkt and book_diff_s <= -0.5:
        tier = 0
    elif edge_v <= 0.0:
        tier = 0
    elif has_mkt and book_diff_s >= 0.5:
        tier = 3
    elif hit_p >= 0.57:
        tier = 2
    elif edge_v >= 1.5:
        tier = 1
    else:
        tier = 0
    return (tier, edge_v, z_val)


def _has_bad_correlation(combo: Tuple[Dict[str, Any], ...]) -> bool:
    """Rejects combinations with duplicate players, >1 promo, or negative scoring cannibalization."""
    seen_players = set()
    promo_count = 0
    team_pts_more: Dict[str, int] = {}

    for leg in combo:
        pk = normalize_player_key(leg.get("name", ""))
        if pk in seen_players:
            return True
        seen_players.add(pk)

        if leg.get("is_promo") or leg.get("line_type") == "promo":
            promo_count += 1
            if promo_count > 1:
                return True

        if leg.get("stat_type") == "Points" and leg.get("recommended_side") == "MORE":
            tm = leg.get("team", "")
            team_pts_more[tm] = team_pts_more.get(tm, 0) + 1
            if team_pts_more[tm] > 1:
                return True

    return False


def _kelly_stake(
    tier_probs: Dict[int, float],
    payouts: Dict[int, float],
    bankroll: float,
    kelly_fraction: float,
    has_promo: bool,
) -> Dict[str, Any]:
    """
    Computes multi-outcome fractional Kelly stake percentage and dollar amount,
    capped at 5% bankroll (and noting $25 typical promo cap when a Taco/promo is used).
    """
    exp_ret = sum(tier_probs.get(h, 0.0) * mult for h, mult in payouts.items())
    if exp_ret <= 1.0:
        return {"stake_pct": 0.0, "stake_dollars": 0.0, "promo_cap_note": None}

    variance = sum(tier_probs.get(h, 0.0) * ((mult - exp_ret) ** 2) for h, mult in payouts.items())
    full_kelly = (exp_ret - 1.0) / max(0.25, variance)
    frac_pct = min(5.0, max(0.25, full_kelly * kelly_fraction * 100.0))
    dollars = round(bankroll * (frac_pct / 100.0), 2)
    cap_note = "PrizePicks Tacos/promos typically cap max entry at $20-$25." if has_promo and dollars > 25.0 else None
    if has_promo and dollars > 25.0:
        dollars = 25.0
    return {
        "stake_pct": round(frac_pct, 2),
        "stake_dollars": dollars,
        "promo_cap_note": cap_note,
    }


def _approx_independent_ev(combo: Tuple[Dict[str, Any], ...], payouts: Dict[int, float]) -> float:
    """Fast exact DP over independent leg hit probabilities to pre-rank combinations."""
    dist: Dict[int, float] = {0: 1.0}
    for leg in combo:
        hp = float(leg.get("hit_prob") or 0.5)
        nxt: Dict[int, float] = {}
        for k, prob in dist.items():
            nxt[k] = nxt.get(k, 0.0) + prob * (1.0 - hp)
            nxt[k + 1] = nxt.get(k + 1, 0.0) + prob * hp
        dist = nxt
    return sum(dist.get(h, 0.0) * mult for h, mult in payouts.items())


def build_optimal_slips(
    props: List[Dict[str, Any]],
    slip_types: Optional[List[str]] = None,
    include_promos: bool = True,
    include_alt_lines: bool = False,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
) -> Dict[str, Any]:
    """
    Constructs optimal correlated PrizePicks slips (e.g., 5_flex, 3_power, 2_power)
    from scored props, anchoring discounted Tacos/promos when available.
    """
    target_types = slip_types or ["5_flex", "3_power", "2_power"]

    eligible: List[Dict[str, Any]] = []
    for p in props:
        if p.get("hit_prob") is None or p.get("player_status") == "OUT":
            continue
        lt = p.get("line_type", "standard")
        is_promo = bool(p.get("is_promo")) or lt == "promo"
        if is_promo and not include_promos:
            continue
        if not is_promo and lt != "standard" and not include_alt_lines:
            continue
        score = _candidate_score(p)
        if score[0] == 0 and not is_promo:
            continue
        eligible.append(p)

    # Deduplicate to best prop per player (keeping promo if player has both)
    eligible.sort(key=_candidate_score, reverse=True)
    pool: List[Dict[str, Any]] = []
    seen_players = set()
    for p in eligible:
        pk = normalize_player_key(p.get("name", ""))
        if pk in seen_players:
            continue
        seen_players.add(pk)
        pool.append(p)
        if len(pool) >= 14:
            break

    promo_legs = [p for p in pool if p.get("is_promo") or p.get("line_type") == "promo"]
    slips_out: Dict[str, Any] = {}

    for stype in target_types:
        if stype not in SLIP_PAYOUTS:
            continue
        n_legs, payouts = SLIP_PAYOUTS[stype]
        if len(pool) < n_legs:
            slips_out[stype] = {"available": False, "reason": f"Only {len(pool)} eligible legs for {n_legs}-leg slip."}
            continue

        best_combo: Optional[Tuple[Dict[str, Any], ...]] = None
        best_mc: Optional[Dict[str, Any]] = None
        best_roi = -999.0

        # Pre-screen valid uncorrelated combinations analytically, then MC-verify top 10
        search_pool = pool[:12]
        candidates: List[Tuple[float, Tuple[Dict[str, Any], ...]]] = []
        for combo in itertools.combinations(search_pool, n_legs):
            if _has_bad_correlation(combo):
                continue
            candidates.append((_approx_independent_ev(combo, payouts), combo))
            if len(candidates) >= 120:
                break
        candidates.sort(key=lambda x: x[0], reverse=True)

        for _, combo in candidates[:10]:
            mc_legs = [
                {
                    "matchup": leg.get("matchup"),
                    "team": leg.get("team"),
                    "stat_type": leg.get("stat_type"),
                    "side": leg.get("recommended_side", "MORE"),
                    "hit_prob": leg.get("hit_prob", 0.54),
                }
                for leg in combo
            ]
            mc = quant.simulate_correlated_slip_mc(mc_legs, payouts, n_sims=3000)
            roi = float(mc.get("expected_roi", -100.0))
            if roi > best_roi:
                best_roi = roi
                best_combo = combo
                best_mc = mc

        if not best_combo or not best_mc:
            slips_out[stype] = {"available": False, "reason": "No valid uncorrelated slip found."}
            continue

        # Re-run high-precision 10,000-sim MC on the winning slip
        final_mc_legs = [
            {
                "matchup": leg.get("matchup"),
                "team": leg.get("team"),
                "stat_type": leg.get("stat_type"),
                "side": leg.get("recommended_side", "MORE"),
                "hit_prob": leg.get("hit_prob", 0.54),
            }
            for leg in best_combo
        ]
        final_mc = quant.simulate_correlated_slip_mc(final_mc_legs, payouts, n_sims=10000)
        has_promo = any(bool(leg.get("is_promo")) or leg.get("line_type") == "promo" for leg in best_combo)
        sizing = _kelly_stake(final_mc["tier_probs"], payouts, bankroll, kelly_fraction, has_promo)

        slips_out[stype] = {
            "available": True,
            "slip_type": stype,
            "n_legs": n_legs,
            "has_promo": has_promo,
            "expected_roi_pct": final_mc["expected_roi"],
            "expected_return": final_mc["expected_return"],
            "tier_probs": final_mc["tier_probs"],
            "sizing": sizing,
            "legs": [
                {
                    "name": leg["name"],
                    "team": leg["team"],
                    "matchup": leg["matchup"],
                    "stat_type": leg["stat_type"],
                    "side": leg.get("recommended_side", "MORE"),
                    "pp_line": leg["pp_line"],
                    "original_line": leg.get("original_line"),
                    "is_promo": bool(leg.get("is_promo")) or leg.get("line_type") == "promo",
                    "promo_type": leg.get("promo_type"),
                    "discount_pct": leg.get("discount_pct", 0.0),
                    "book_line": leg.get("book_line"),
                    "projected": leg.get("projected"),
                    "hit_prob": leg.get("hit_prob"),
                    "edge_pct": leg.get("edge_pct"),
                }
                for leg in best_combo
            ],
        }

    return {
        "eligible_pool_count": len(pool),
        "promos_detected": len(promo_legs),
        "slips": slips_out,
    }


def _tool_build_picks(
    slip_types: Optional[List[str]] = None,
    include_promos: bool = True,
    bankroll: float = 1000.0,
) -> Dict[str, Any]:
    live_slate_path = os.path.join(BASE_DIR, "live_slate.json")
    if not os.path.isfile(live_slate_path):
        return {"error": "live_slate.json not found. Run orchestrator slate generation first."}
    try:
        with open(live_slate_path, "r", encoding="utf-8") as _f:
            slate = json.load(_f)
    except Exception as e:
        return {"error": str(e)}
    res = build_optimal_slips(
        slate.get("props") or [],
        slip_types=slip_types,
        include_promos=include_promos,
        bankroll=float(bankroll),
    )
    res["slate_date"] = slate.get("date")
    return res


AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "build_picks",
        "description": "Build optimal correlated PrizePicks slips (5_flex, 3_power, 2_power) from live_slate.json, factoring in discounted Taco/promo picks and quarter-Kelly sizing.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "slip_types": {
                    "type": "ARRAY",
                    "description": "Optional list of slip formats: 5_flex, 3_power, 3_flex, 2_power, 4_flex, 6_flex.",
                    "items": {"type": "STRING"},
                },
                "include_promos": {
                    "type": "BOOLEAN",
                    "description": "Include discounted Taco/promo picks (default true).",
                },
                "bankroll": {
                    "type": "NUMBER",
                    "description": "Bankroll in USD for quarter-Kelly stake sizing (default 1000).",
                },
            },
        },
        "fn": _tool_build_picks,
    }
]
