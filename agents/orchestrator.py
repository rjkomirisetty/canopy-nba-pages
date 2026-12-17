"""
Orchestrator Agent — Coordinates Scout, Market, Quant, Critic, and Picker for
deterministic slate scoring and free-tier Gemini API (Google AI Studio)
tool-calling queries.
"""

import argparse
import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents import critic, market, picker, quant, scout, sentinel
from agents.common import (
    ARCHETYPE_NAMES,
    BASE_DIR,
    DEFAULT_MODEL_PARAMS_PATH,
    MODEL_VERSION,
    _RATE_LIMITER,
    get_et_date_str,
    get_et_today_str,
    normalize_player_key,
)


def score_slate_with_prizepicks(
    date_str: str,
    espn_ctx: Dict[str, Any],
    pp_projections: List[Dict[str, Any]],
    pp_status: Dict[str, Any],
    force_odds: bool = False,
) -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    breakeven = 0.5425

    games = espn_ctx["games"]
    team_standings = espn_ctx.get("team_standings") or {}
    schedule_is_live = espn_ctx["schedule_is_live"]
    roster_is_live = espn_ctx["roster_is_live"]
    injuries_map = espn_ctx["injuries_map"]
    live_player_logs = espn_ctx["live_player_logs"]
    logs_by_player_key = espn_ctx["logs_by_player_key"]
    ml_models = espn_ctx.get("ml_models") or {}
    backtest_report = espn_ctx["backtest_report"]
    lambda_star = float(backtest_report.get("fitted_shrinkage_lambda", 0.34))
    cal_method = backtest_report.get("calibration_method", "linear_shrinkage")
    iso_knots = [tuple(k) for k in (backtest_report.get("isotonic_knots") or [])]

    tuned_stat_mults: Dict[str, float] = {}
    if os.path.isfile(DEFAULT_MODEL_PARAMS_PATH):
        try:
            with open(DEFAULT_MODEL_PARAMS_PATH, "r", encoding="utf-8") as _f:
                mp = json.load(_f)
            tuned_stat_mults = mp.get("stat_shrinkage_mult") or {}
        except Exception:
            tuned_stat_mults = {}

    min_weights = ml_models.get("minutes_weights")
    min_gbdt = ml_models.get("minutes_gbdt")
    stat_weights = ml_models.get("stat_weights") or {}
    stat_gbdt = ml_models.get("stat_gbdt") or {}
    def_arch_table = ml_models.get("def_arch_table") or {}
    tracking_data = espn_ctx.get("tracking_data") or quant.load_nba_tracking_data()
    live_track_players = tracking_data.get("live_players") or {}
    spatial_players = tracking_data.get("spatial_players") or {}
    spatial_teams = tracking_data.get("spatial_teams") or {}

    game_by_team: Dict[str, Dict[str, Any]] = {}
    for g in games:
        game_by_team[g["away"]] = g
        game_by_team[g["home"]] = g

    team_game_date_sets: Dict[str, set] = {}
    for pl in live_player_logs:
        t_abbr = pl.get("team", "")
        if not t_abbr:
            continue
        d_set = team_game_date_sets.setdefault(t_abbr, set())
        for gm in pl.get("all_games", []):
            if gm.get("et_date"):
                d_set.add(gm["et_date"])
    team_game_dates: Dict[str, List[str]] = {t: sorted(ds) for t, ds in team_game_date_sets.items()}

    stat_lookup_fields = {
        "Points": ("ppg", "l10_pts", "pts", 0.21),
        "Rebounds": ("rpg", "l10_reb", "reb", 0.28),
        "Assists": ("apg", "l10_ast", "ast", 0.30),
        "Pts+Rebs+Asts": ("pra", "l10_pra", "pra", 0.17),
        "3-PT Made": ("tpm", "l10_tpm", "tpm", 0.39),
        "Pts+Rebs": ("pr", "l10_pr", "pr", 0.19),
        "Pts+Asts": ("pa", "l10_pa", "pa", 0.20),
        "Rebs+Asts": ("ra", "l10_ra", "ra", 0.25),
    }

    date_pp = [
        p for p in pp_projections
        if (p.get("et_date") == date_str) or (not p.get("et_date") and p.get("team") in game_by_team)
    ]
    odds_api_status: Dict[str, Any] = {"state": "skipped", "reason": "no_prizepicks_props"}
    books_by_prop = (
        market.fetch_the_odds_api_props(date_str, games, status_out=odds_api_status, force_odds=force_odds)
        if date_pp else {}
    )
    derived_combo_keys = market.derive_combo_books_from_singles(books_by_prop) if books_by_prop else set()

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
        is_home = 1.0 if team == g["home"] else 0.0

        sp_val = 5.0
        try:
            for tok in str(g.get("spread", "")).split():
                if tok.startswith("-") or tok.startswith("+"):
                    sp_val = abs(float(tok))
                    break
        except Exception as _exc:
            if os.environ.get("CANOPY_DEBUG"):
                print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
        if g.get("ou") is not None:
            ou_val = float(g["ou"])
            pace_mult = 1.0 + ((ou_val - 224.5) / 224.5) * 0.40
        elif team in team_standings and opp in team_standings:
            t_tot = float(team_standings[team].get("avg_total") or 224.5)
            o_tot = float(team_standings[opp].get("avg_total") or 224.5)
            lg_tot = float(team_standings[opp].get("league_avg_total") or 224.5)
            est_ou = 0.5 * (t_tot + o_tot)
            pace_mult = max(0.94, min(1.06, 1.0 + ((est_ou - lg_tot) / max(180.0, lg_tot)) * 0.40))
        else:
            pace_mult = 1.0
        opp_def_mult = float((team_standings.get(opp) or {}).get("def_mult", 1.0))

        inj = injuries_map.get(p_key)
        player_status = inj["status"] if inj else "ACTIVE"
        injury_reason = inj["comment"] if inj else ""

        p_info = logs_by_player_key.get(p_key)
        stat_meta = stat_lookup_fields.get(stat_name)

        prop_id = (
            f"{p_key.replace(' ', '_')}_{stat_name.lower()}_{line_type}"
            + (f"_{pp_line}" if line_type in ("goblin", "demon") else "")
        )

        if not p_info or not stat_meta:
            props.append({
                "id": prop_id,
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
                "is_promo": bool(pp.get("is_promo")),
                "promo_type": pp.get("promo_type"),
                "original_line": pp.get("original_line"),
                "discount_pct": float(pp.get("discount_pct") or 0.0),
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
                "std_dev": None,
                "z_score": None,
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
                    "is_live": True,
                },
            })
            continue

        is_b2b = 0.0
        last_gd = p_info.get("last_game_et_date")
        if last_gd:
            try:
                d_cur = datetime.strptime(date_str, "%Y-%m-%d")
                d_prev = datetime.strptime(last_gd, "%Y-%m-%d")
                if (d_cur - d_prev).days == 1:
                    is_b2b = 1.0
            except Exception as _exc:
                if os.environ.get("CANOPY_DEBUG"):
                    print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
        opp_is_b2b = 0.0
        opp_dates = team_game_dates.get(opp, [])
        if opp_dates:
            try:
                prev_day = (datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
                if prev_day in opp_dates:
                    opp_is_b2b = 1.0
            except Exception as _exc:
                if os.environ.get("CANOPY_DEBUG"):
                    print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
        vacated_min_boost, vacated_usg_boost, fresh_out_names, ongoing_out_names = (
            scout.compute_injury_redistribution(
                p_key, p_info, team, injuries_map, logs_by_player_key, team_game_dates
            )
        )

        env_notes = []
        if fresh_out_names:
            env_notes.append(f"Fresh Out: {', '.join(fresh_out_names[:3])} (+{vacated_min_boost:.1f}m)")
        elif ongoing_out_names:
            env_notes.append(f"Ongoing Out (baked in): {', '.join(ongoing_out_names[:2])}")
        if is_b2b:
            env_notes.append("B2B")
        if opp_is_b2b:
            env_notes.append("Opp B2B")
        if abs(opp_def_mult - 1.0) >= 0.015:
            env_notes.append(f"Opp Def {opp_def_mult:.2f}x")
        all_games = p_info["all_games"]
        m_feats, m_fb = quant._build_minutes_features(all_games, is_home, is_b2b, date_str)
        is_3in4, road_trip_norm = m_feats[7], m_feats[8]
        road_trip_len = int(round(road_trip_norm * 6))

        season_min = float(p_info["season_min"])
        if sp_val >= 7.5 and season_min >= 28.0:
            blowout_mult = round(1.0 - min(0.05, 0.015 + 0.004 * (sp_val - 7.5)), 4)
        elif sp_val <= 4.5 and season_min >= 28.0:
            blowout_mult = 1.022
        elif sp_val >= 9.0 and season_min < 22.0:
            blowout_mult = round(1.0 + min(0.05, 0.015 + 0.004 * (sp_val - 9.0)), 4)
        else:
            blowout_mult = 1.0

        if is_3in4:
            env_notes.append("3-in-4")
        if road_trip_len >= 3:
            env_notes.append(f"Road G{road_trip_len}")
        if abs(blowout_mult - 1.0) >= 0.01:
            env_notes.append(f"Blowout {blowout_mult:.2f}x")
        dynamic_inj_note = " • ".join(env_notes) if env_notes else "Full Rotation"

        raw_ml_min = quant.predict_ridge(min_weights, m_feats, m_fb)
        if min_gbdt is not None:
            raw_ml_min += 0.85 * min_gbdt.predict_one(m_feats)
        base_ml_min = max(8.0, min(40.0, raw_ml_min))
        exp_min = round(min(39.0, (base_ml_min + vacated_min_boost) * blowout_mult), 1)

        avg_key, l10_key, raw_field, cv = stat_meta
        season_avg = float(p_info[avg_key])
        l10_arr = p_info[l10_key]

        hist_min_sum = max(10.0, sum(gm["min"] for gm in all_games))
        l10_games = all_games[-10:]
        l10_min_sum = max(5.0, sum(gm["min"] for gm in l10_games))
        rate_per_min = sum(float(gm[raw_field]) for gm in all_games) / hist_min_sum
        l10_rate = sum(float(gm[raw_field]) for gm in l10_games) / l10_min_sum
        raw_l5 = sum(l10_arr[-5:]) / max(1, len(l10_arr[-5:]))
        if len(l10_arr) >= 5:
            s_l10 = sorted(l10_arr)
            l10_med = s_l10[len(s_l10) // 2]
            l5_avg = 0.70 * raw_l5 + 0.30 * l10_med
        else:
            l5_avg = raw_l5

        p_arch = quant._player_archetype_from_games(p_info["pos"], all_games)
        opp_arch_mult = float(def_arch_table.get((opp, p_arch, raw_field), 1.0))
        s_usg = sum(float(gm.get("usg", 20.0)) for gm in all_games) / max(1, len(all_games))
        l5_usg = sum(float(gm.get("usg", 20.0)) for gm in all_games[-5:]) / max(1, min(5, len(all_games)))
        usg_delta = (l5_usg - s_usg) / 10.0

        arch_tag = ARCHETYPE_NAMES[p_arch]
        if abs(opp_arch_mult - 1.0) >= 0.02:
            arch_tag = f"{arch_tag} (Opp Arch {opp_arch_mult:.2f}x)"

        pace_up_val = 0.0
        if team in team_standings and opp in team_standings:
            t_tot_p = float(team_standings[team].get("avg_total") or 224.5)
            o_tot_p = float(team_standings[opp].get("avg_total") or 224.5)
            pace_up_val = max(-0.08, min(0.08, (o_tot_p - t_tot_p) / 224.5))
        reg_3p_val = quant._compute_3p_regression_signal(all_games, stat_name)
        eff_usg_delta = usg_delta + vacated_usg_boost

        ewma_rate, _, ha_delta, rest_norm = quant._compute_advanced_stat_signals(
            all_games, raw_field, is_home, date_str, season_avg, rate_per_min
        )
        opp_p_delta = quant._compute_opp_player_delta(all_games, opp, raw_field, season_avg)

        fallback_proj = (0.80 * (exp_min * rate_per_min) + 0.20 * l5_avg) * opp_def_mult * opp_arch_mult * pace_mult
        if stat_name in stat_weights and stat_weights[stat_name]:
            ml_feats = [
                1.0,
                exp_min * rate_per_min,
                exp_min * l10_rate,
                exp_min * ewma_rate,
                l5_avg,
                is_home,
                is_b2b,
                is_3in4,
                road_trip_norm,
                (opp_def_mult - 1.0) * season_avg,
                (opp_arch_mult - 1.0) * season_avg,
                eff_usg_delta * season_avg,
                opp_is_b2b,
                pace_up_val * season_avg,
                reg_3p_val,
                ha_delta,
                rest_norm,
                opp_p_delta,
            ]
            raw_ml_proj = quant.predict_ridge(stat_weights[stat_name], ml_feats, fallback_proj)
            if stat_name in stat_gbdt and stat_gbdt[stat_name] is not None:
                raw_ml_proj += 0.85 * stat_gbdt[stat_name].predict_one(ml_feats)
            proj_val = round(max(0.2, raw_ml_proj * pace_mult), 1)
        else:
            proj_val = round(max(0.2, fallback_proj), 1)

        track_mult, track_notes, track_profile = quant.compute_tracking_adjustment(
            stat_name,
            season_avg,
            live_track_players.get(p_key),
            spatial_players.get(p_key),
            spatial_teams.get(opp),
        )
        if track_mult != 1.0:
            proj_val = round(max(0.2, proj_val * track_mult), 1)

        l10_mean = sum(l10_arr) / max(1, len(l10_arr))
        emp_var = sum((x - l10_mean) ** 2 for x in l10_arr) / max(1, len(l10_arr) - 1)
        std_dev = round(0.40 * math.sqrt(emp_var) + 0.60 * max(0.85, proj_val * cv), 2)

        books = books_by_prop.get((p_key, stat_name))
        mkt = market.compute_verified_market(books, pp_line, std_dev)
        dist_over, dist_label = quant.compute_stat_specific_over_prob(
            stat_name, pp_line, proj_val, std_dev, p_info.get("tpm_att", 5.5)
        )
        l10_hits = sum(1 for x in l10_arr if x > pp_line)
        l10_misses = sum(1 for x in l10_arr if x < pp_line)
        non_push = max(1, l10_hits + l10_misses)
        emp_over = (l10_hits + 2.5) / (non_push + 5.0)

        if mkt["has_market_odds"] and mkt["devig_over"] is not None:
            disc_val = float(mkt["discrepancy"] or 0.0)
            if abs(disc_val) >= 0.5:
                raw_over = 0.78 * mkt["devig_over"] + 0.17 * dist_over + 0.05 * emp_over
            else:
                raw_over = 0.55 * mkt["devig_over"] + 0.35 * dist_over + 0.10 * emp_over
        else:
            raw_over = 0.80 * dist_over + 0.20 * emp_over

        tentative_more = raw_over >= 0.50
        if mkt["has_market_odds"] and mkt["consensus_line"] is not None:
            bl_val = float(mkt["consensus_line"])
            book_diff_side = (bl_val - pp_line) if tentative_more else (pp_line - bl_val)
            if book_diff_side <= -0.5:
                raw_over = 0.50 + 0.20 * (raw_over - 0.50)

        stat_mult = float(tuned_stat_mults.get(stat_name, 1.0))
        stat_prior_mult = 0.70 if stat_name == "3-PT Made" else (0.80 if stat_name == "Pts+Asts" else 1.0)
        eff_lambda = round(lambda_star * 0.85 * stat_mult * stat_prior_mult, 3)

        if cal_method == "isotonic_pava" and iso_knots:
            iso_p = quant.apply_isotonic_knots(raw_over, iso_knots)
            cal_over = 0.50 + 0.85 * stat_prior_mult * (iso_p - 0.50)
        else:
            damped_delta = 0.165 * math.tanh((raw_over - 0.50) / 0.165)
            cal_over = 0.50 + eff_lambda * damped_delta

        cal_over = round(cal_over, 4)
        cal_under = round(1.0 - cal_over, 4)

        leg_factor = 0.65 if line_type == "goblin" else (0.95 if line_type == "demon" else 1.0)
        if line_type in ("goblin", "demon"):
            rec_side = "MORE"
            hit_prob = cal_over
        else:
            rec_side = "MORE" if cal_over >= 0.50 else "LESS"
            hit_prob = cal_over if rec_side == "MORE" else cal_under
        edge_pct = round((hit_prob * leg_factor - breakeven) * 100.0, 2)
        z_score = round(abs(proj_val - pp_line) / max(0.5, std_dev), 3)

        is_promo = bool(pp.get("is_promo"))
        promo_type = pp.get("promo_type")
        orig_line = pp.get("original_line")
        discount_pct = float(pp.get("discount_pct") or 0.0)
        promo_suffix = ""
        if is_promo:
            if discount_pct > 0 and orig_line is not None:
                promo_suffix = f" • Taco -{discount_pct}% vs {orig_line}"
            else:
                promo_suffix = " • Promo"
        track_suffix = f" • Track: {', '.join(track_notes)}" if track_notes else ""
        props.append({
            "id": prop_id,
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
            "is_promo": is_promo,
            "promo_type": promo_type,
            "original_line": orig_line,
            "discount_pct": discount_pct,
            "stat_type": stat_name,
            "pp_line": pp_line,
            "line_available": True,
            "gamelog_available": True,
            "has_market_odds": mkt["has_market_odds"],
            "derived_combo": (p_key, stat_name) in derived_combo_keys,
            "book_line": mkt["consensus_line"],
            "line_discrepancy": mkt["discrepancy"],
            "books": books,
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
            "std_dev": std_dev,
            "z_score": z_score,
            "dist_model": f"{dist_label} + Ridge ML",
            "shrinkage_lambda": eff_lambda,
            "blended_over": cal_over,
            "blended_under": cal_under,
            "recommended_side": rec_side,
            "hit_prob": hit_prob,
            "edge_pct": edge_pct,
            "l10": l10_arr,
            "l10_hits": l10_hits,
            "l10_misses": l10_misses,
            "tracking_mult": track_mult,
            "tracking_profile": track_profile if track_profile else None,
            "scheme_tag": f"{dynamic_inj_note} • {arch_tag} • {p_info['games_played']}G ESPN Box Scores{track_suffix}{promo_suffix}",
            "provenance": {
                "model_version": MODEL_VERSION,
                "pp_source": f"PrizePicks Live API ({line_type})",
                "book_sources": list(books.keys()) if books else [],
                "gamelog_source": "ESPN Athlete Gamelog API (Live)",
                "tracking_sources": [
                    src for src, present in (
                        ("NBA.com Second Spectrum", bool(live_track_players.get(p_key))),
                        ("2025-26 Game Pulse Spatial", bool(spatial_players.get(p_key) or spatial_teams.get(opp))),
                    ) if present
                ],
                "retrieved_at": now_iso,
                "is_live": bool(schedule_is_live and roster_is_live and p_info.get("is_live") and pp.get("is_live")),
            },
        })

    props.sort(
        key=lambda x: (
            x["edge_pct"] if x["edge_pct"] is not None else -999.0,
            1 if x["line_type"] == "standard" else 0,
            x["hit_prob"] if x["hit_prob"] is not None else -1.0,
        ),
        reverse=True,
    )

    def _slip_priority_key(p: Dict[str, Any]) -> Tuple[int, float, float]:
        has_mkt = bool(p.get("has_market_odds"))
        z_val = float(p.get("z_score") or 0.0)
        edge_v = float(p.get("edge_pct") or -999.0)
        side = p.get("recommended_side", "MORE")
        book_line = p.get("book_line")
        pp_line = float(p.get("pp_line") or 0.0)
        book_diff_s = 0.0
        if has_mkt and book_line is not None:
            book_diff_s = (float(book_line) - pp_line) if side == "MORE" else (pp_line - float(book_line))

        hit_p = float(p.get("hit_prob") or 0.5)
        if has_mkt and book_diff_s <= -0.5:
            tier = 0
        elif edge_v <= 0:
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

    eligible_std = [
        p for p in props
        if p["line_type"] == "standard" and p["hit_prob"] is not None and p["player_status"] != "OUT"
    ]
    eligible_std.sort(key=_slip_priority_key, reverse=True)

    slip_tiers: Dict[str, int] = {}
    for p in eligible_std:
        rk = f"{date_str}::{normalize_player_key(p['name'])}::{p['stat_type'].lower()}"
        slip_tiers[rk] = _slip_priority_key(p)[0]

    top_5_legs = []
    top_5_keys = set()
    seen_p = set()
    for p in eligible_std:
        if p["name"] in seen_p:
            continue
        seen_p.add(p["name"])
        rk = f"{date_str}::{normalize_player_key(p['name'])}::{p['stat_type'].lower()}"
        top_5_keys.add(rk)
        top_5_legs.append({
            "matchup": p["matchup"],
            "team": p["team"],
            "stat_type": p["stat_type"],
            "side": p["recommended_side"],
            "hit_prob": p["hit_prob"],
        })
        if len(top_5_legs) == 5:
            break

    ledger_summary = critic.update_predictions_ledger(
        date_str,
        props,
        logs_by_player_key,
        top_5_keys=top_5_keys,
        slip_tiers=slip_tiers,
    )

    mc_summary = quant.simulate_correlated_slip_mc(top_5_legs, {5: 10.0, 4: 2.0, 3: 0.4}, n_sims=10000)
    recommended_slips = picker.build_optimal_slips(props)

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
        "odds_api_status": odds_api_status,
        "experimental_disclaimer": "Experimental statistical model. Edge & ROI figures are out-of-sample estimates, not guaranteed returns.",
        "games_count": len(games),
        "players_ingested_count": len(live_player_logs),
        "props_count": len(props),
        "standard_props_count": sum(1 for p in props if p["line_type"] == "standard"),
        "verified_market_props_count": sum(1 for p in props if p["has_market_odds"]),
        "fitted_shrinkage_lambda": lambda_star,
        "calibration_method": cal_method,
        "correlated_top5_mc": mc_summary,
        "recommended_slips": recommended_slips,
        "backtest_report": backtest_report,
        "ledger_summary": ledger_summary,
        "injuries": injuries_list,
        "games": games,
        "props": props,
    }


def generate_props_for_slate(date_str: str, include_alt_lines: bool = True, force_odds: bool = False) -> Dict[str, Any]:
    espn_ctx = scout.fetch_espn_context(date_str)
    pp_projections, pp_status = market.fetch_prizepicks_nba_live(
        include_alt_lines=include_alt_lines, include_promos=True
    )
    return score_slate_with_prizepicks(date_str, espn_ctx, pp_projections, pp_status, force_odds=force_odds)


def generate_multi_day_slate(dates: List[str], include_alt_lines: bool = True, force_odds: bool = False) -> Dict[str, Any]:
    pp_projections, pp_status = market.fetch_prizepicks_nba_live(
        include_alt_lines=include_alt_lines, include_promos=True
    )
    slates_by_date: Dict[str, Any] = {}
    for d in dates:
        espn_ctx = scout.fetch_espn_context(d)
        slates_by_date[d] = score_slate_with_prizepicks(d, espn_ctx, pp_projections, pp_status, force_odds=force_odds)

    primary = dict(slates_by_date[dates[0]])
    primary["slates_by_date"] = slates_by_date
    return primary


# =============================================================================
# FREE-TIER GOOGLE AI STUDIO GEMINI API CLIENT & AGENTIC TOOL LOOP
# =============================================================================
def _all_registered_tools() -> Dict[str, Dict[str, Any]]:
    registry: Dict[str, Dict[str, Any]] = {}
    for mod in (scout, market, quant, critic, picker, sentinel):
        for spec in getattr(mod, "AGENT_TOOLS", []):
            registry[spec["name"]] = spec
    return registry


def call_gemini(
    contents: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    system_instruction: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Pure-stdlib REST call to Google AI Studio Gemini API (free-tier compatible)
    with 15-RPM rate pacing and 429 exponential backoff.
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    model_name = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    host = "generativelanguage.googleapis.com"
    url = f"https://{host}/v1beta/models/{model_name}:generateContent?key={key}"

    payload: Dict[str, Any] = {"contents": contents}
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    }
                    for t in tools
                ]
            }
        ]

    body = json.dumps(payload).encode("utf-8")
    last_err = "Unknown Gemini API error"
    for attempt in range(max_retries + 1):
        cb_err = _RATE_LIMITER.wait_for_slot(host)
        if cb_err:
            raise RuntimeError(cb_err)
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                _RATE_LIMITER.record_success(host)
                return data
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
            last_err = f"HTTP {e.code}: {err_body[:300]}"
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                if e.code == 429:
                    _RATE_LIMITER.record_block(host, cooldown_sec=4.0 * (attempt + 1))
                time.sleep(min(20.0, 2.5 * (2 ** attempt)))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = str(e)
            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(last_err)

    raise RuntimeError(last_err)


def _deterministic_brief(query: str) -> Dict[str, Any]:
    """
    Zero-API-key deterministic fallback summarizing local ledger & cache state
    and top +EV slate picks if `live_slate.json` is present.
    """
    audit = critic.audit_ledger()
    quota = market.check_odds_quota()
    live_slate_path = os.path.join(BASE_DIR, "live_slate.json")
    top_picks: List[Dict[str, Any]] = []
    slate_date = None
    if os.path.isfile(live_slate_path):
        try:
            with open(live_slate_path, "r", encoding="utf-8") as _f:
                sl = json.load(_f)
            slate_date = sl.get("date")
            for p in sl.get("props") or []:
                if p.get("line_type") == "standard" and p.get("edge_pct") is not None and p.get("player_status") != "OUT":
                    top_picks.append({
                        "name": p["name"],
                        "team": p["team"],
                        "stat_type": p["stat_type"],
                        "side": p["recommended_side"],
                        "pp_line": p["pp_line"],
                        "book_line": p.get("book_line"),
                        "projected": p.get("projected"),
                        "hit_prob": p.get("hit_prob"),
                        "edge_pct": p.get("edge_pct"),
                    })
                    if len(top_picks) >= 5:
                        break
        except Exception as _exc:
            if os.environ.get("CANOPY_DEBUG"):
                print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
    overall = audit.get("overall") or {}
    t5 = audit.get("top5_slip") or {}
    wb = audit.get("with_book_edge_05") or {}
    summary_lines = [
        f"Deterministic Canopy Brief (no GEMINI_API_KEY set) for query: {query}",
        f"- Ledger ({audit.get('total_logged', 0)} logged, {audit.get('pending_count', 0)} pending): "
        f"Overall {overall.get('hits', 0)}/{overall.get('n', 0)} ({overall.get('hit_rate')}%, ROI {overall.get('roi_pct')}%), "
        f"Top-5 Slip {t5.get('hits', 0)}/{t5.get('n', 0)} ({t5.get('hit_rate')}%), "
        f"With-Book >=0.5 {wb.get('hits', 0)}/{wb.get('n', 0)} ({wb.get('hit_rate')}%).",
        f"- Odds API Quota: {quota.get('quota', {}).get('remaining', 'unknown')} remaining, "
        f"spent today {quota.get('quota', {}).get('spent_today', 0)}.",
    ]
    if top_picks:
        summary_lines.append(f"- Latest saved slate ({slate_date}) top 5 standard edges:")
        for pk in top_picks:
            summary_lines.append(
                f"  * {pk['name']} ({pk['team']}) {pk['side']} {pk['pp_line']} {pk['stat_type']} "
                f"(proj {pk['projected']}, book {pk['book_line']}, edge {pk['edge_pct']}%)"
            )
    return {
        "mode": "deterministic_fallback",
        "answer": "\n".join(summary_lines),
        "tool_calls": ["audit_ledger", "check_odds_quota"],
        "audit": audit,
        "odds_quota": quota,
    }


def run_agentic_query(
    query: str,
    max_steps: int = 6,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs a free-tier Gemini API tool-calling loop over Scout, Market, Quant,
    and Critic tools. Falls back deterministically if GEMINI_API_KEY is absent.
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        return _deterministic_brief(query)

    registry = _all_registered_tools()
    tool_specs = list(registry.values())
    system_prompt = (
        "You are the Canopy NBA Orchestrator. Use the provided Scout, Market, Quant, and Critic tools "
        "to answer questions with real, verified data from ESPN, PrizePicks, The Odds API cache, "
        "and predictions_ledger.json. Never invent stats, lines, or outcomes."
    )
    contents: List[Dict[str, Any]] = [{"role": "user", "parts": [{"text": query}]}]
    executed_tools: List[str] = []

    for _ in range(max_steps):
        resp = call_gemini(contents, tools=tool_specs, system_instruction=system_prompt, model=model, api_key=key)
        candidates = resp.get("candidates") or []
        if not candidates:
            break
        model_content = candidates[0].get("content") or {}
        parts = model_content.get("parts") or []
        contents.append({"role": "model", "parts": parts})

        fn_calls = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
        if not fn_calls:
            text_out = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p).strip()
            return {"mode": "gemini_agentic", "answer": text_out, "tool_calls": executed_tools}

        fn_responses: List[Dict[str, Any]] = []
        for fc in fn_calls:
            t_name = fc.get("name", "")
            t_args = fc.get("args") or {}
            executed_tools.append(t_name)
            spec = registry.get(t_name)
            if not spec:
                result_obj: Any = {"error": f"Unknown tool: {t_name}"}
            else:
                try:
                    result_obj = spec["fn"](**t_args)
                except Exception as exc:
                    result_obj = {"error": str(exc)}
            fn_responses.append({
                "functionResponse": {
                    "name": t_name,
                    "response": {"result": result_obj},
                }
            })
        contents.append({"role": "user", "parts": fn_responses})

    return {
        "mode": "gemini_agentic",
        "answer": "Reached max tool-calling steps before final text response.",
        "tool_calls": executed_tools,
    }


def _format_picks_report(picks_res: Dict[str, Any], slate_date: Optional[str] = None) -> str:
    lines = [
        f"Canopy NBA Picker Report ({slate_date or 'saved slate'}) — "
        f"Pool: {picks_res.get('eligible_pool_count', 0)} legs, "
        f"Promos/Tacos detected: {picks_res.get('promos_detected', 0)}"
    ]
    slips = picks_res.get("slips") or {}
    for stype in ("5_flex", "3_power", "2_power", "3_flex", "4_flex", "6_flex"):
        info = slips.get(stype)
        if not info:
            continue
        if not info.get("available"):
            lines.append(f"\n[{stype.upper()}] Unavailable: {info.get('reason', 'N/A')}")
            continue
        sizing = info.get("sizing") or {}
        promo_tag = " [PROMO ANCHOR]" if info.get("has_promo") else ""
        lines.append(
            f"\n[{stype.upper()}]{promo_tag} Exp ROI: {info.get('expected_roi_pct')}% | "
            f"Stake: {sizing.get('stake_pct')}% (${sizing.get('stake_dollars')})"
        )
        if sizing.get("promo_cap_note"):
            lines.append(f"  Note: {sizing['promo_cap_note']}")
        for idx, leg in enumerate(info.get("legs") or [], 1):
            badge = ""
            if leg.get("is_promo"):
                orig = leg.get("original_line")
                disc = leg.get("discount_pct", 0.0)
                badge = f" [TACO -{disc}% vs {orig}]" if disc and orig is not None else " [PROMO]"
            lines.append(
                f"  {idx}. {leg['name']} ({leg['team']}) {leg['side']} {leg['pp_line']} {leg['stat_type']}{badge} "
                f"| proj={leg.get('projected')} book={leg.get('book_line')} "
                f"hit={round(float(leg.get('hit_prob') or 0) * 100, 1)}% edge={leg.get('edge_pct')}%"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canopy NBA Multi-Agent Orchestrator")
    parser.add_argument("--date", default=None, help="Target NBA slate date YYYY-MM-DD (defaults to today ET)")
    parser.add_argument("--ask", default=None, help="Ask a natural-language question via Gemini tool-calling (or deterministic fallback)")
    parser.add_argument("--brief", action="store_true", help="Print deterministic ledger + quota + top-5 brief without network calls")
    parser.add_argument("--picks", action="store_true", help="Build and print optimal correlated slips (with Taco/promo anchoring & Kelly sizing)")
    parser.add_argument("--health", action="store_true", help="Run Sentinel code audit, pipeline health check, and micro-benchmarks")
    parser.add_argument("--fix", action="store_true", help="Run Sentinel auto-fixer on safe code issues and print summary")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Bankroll in USD for quarter-Kelly stake sizing (default 1000)")
    parser.add_argument("--output", default=None, help="Optional JSON output path when running slate generation")
    args = parser.parse_args()

    if args.brief:
        res = _deterministic_brief("Daily Canopy NBA Brief")
        print(res["answer"])
    elif args.fix:
        fix_res = sentinel.auto_fix()
        print(json.dumps(fix_res, indent=2))
    elif args.health:
        rep = sentinel.run_full_audit()
        print(sentinel._format_sentinel_report(rep))
    elif args.picks:
        live_slate_path = os.path.join(BASE_DIR, "live_slate.json")
        if not args.date and os.path.isfile(live_slate_path):
            with open(live_slate_path, "r", encoding="utf-8") as _f:
                slate = json.load(_f)
        else:
            slate = generate_props_for_slate(args.date or get_et_today_str())
        picks_res = picker.build_optimal_slips(slate.get("props") or [], bankroll=args.bankroll)
        print(_format_picks_report(picks_res, slate_date=slate.get("date")))
    elif args.ask:
        res = run_agentic_query(args.ask)
        print(res["answer"])
    else:
        target_date = args.date or get_et_today_str()
        slate = generate_props_for_slate(target_date)
        if args.output:
            tmp_path = f"{args.output}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(slate, indent=2))
            os.replace(tmp_path, args.output)
        else:
            print(json.dumps(slate, indent=2))
