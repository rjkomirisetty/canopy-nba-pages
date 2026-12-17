#!/usr/bin/env python3
"""
Canopy NBA V2.7 (Argon-ML) — Backwards-Compatible Entry Point
===============================================================
Delegates to the modular `agents` package (`scout`, `market`, `quant`,
`critic`, `orchestrator`) while preserving all existing CLI flags, imports,
and `.github/workflows/update_slate.yml` behavior.
"""

import argparse
import json
import os

from agents.common import (
    ARCHETYPE_NAMES,
    BASE_DIR,
    CANONICAL_TEAM_MAP,
    COMBO_COMPONENT_MAP,
    DEFAULT_HIST_BOXSCORES_PATH,
    DEFAULT_LEDGER_PATH,
    DEFAULT_MODEL_PARAMS_PATH,
    DEFAULT_ODDS_CACHE_PATH,
    DEFAULT_TRACKING_PRIORS_PATH,
    DEFAULT_TRACKING_STATS_PATH,
    ESPN_SLUG_MAP,
    ET_ZONE,
    MODEL_VERSION,
    ODDS_CACHE_TTL_SECONDS,
    PRIZEPICKS_STAT_MAP,
    SHARP_BOOK_WEIGHTS,
    american_to_implied,
    average_american_odds,
    get_et_date_str,
    get_et_today_str,
    http_get_json,
    http_get_json_with_headers,
    implied_to_american,
    normal_cdf,
    normal_ppf,
    normalize_player_key,
    normalize_team_abbr,
    pos_group,
    power_devig_over,
    to_espn_slug,
)
from agents.critic import audit_ledger, update_predictions_ledger
from agents.market import (
    ODDS_API_MARKET_MAP,
    _book_weight,
    _decode_cached_books,
    _match_odds_event_id,
    _norm_odds_team,
    check_odds_quota,
    compute_verified_market,
    derive_combo_books_from_singles,
    fetch_prizepicks_nba_live,
    fetch_the_odds_api_props,
    parse_prizepicks_payload,
)
from agents.orchestrator import (
    generate_multi_day_slate,
    generate_props_for_slate,
    score_slate_with_prizepicks,
)
from agents.picker import build_optimal_slips
from agents.quant import (
    HistGBDTRegressor,
    _build_minutes_features,
    _compute_3p_regression_signal,
    _compute_advanced_stat_signals,
    _compute_opp_player_delta,
    _compute_schedule_density,
    _player_archetype_from_games,
    apply_isotonic_knots,
    beta_binomial_over_prob,
    classify_player_archetype,
    compute_defense_vs_archetype_table,
    compute_stat_specific_over_prob,
    compute_tracking_adjustment,
    enrich_logs_with_context,
    exact_student_t_cdf,
    fit_isotonic_pava,
    fit_ridge_regression,
    load_historical_boxscores,
    load_nba_tracking_data,
    negative_binomial_over_prob,
    predict_ridge,
    reg_incomplete_beta,
    run_walk_forward_backtest,
    simulate_correlated_slip_mc,
    train_minutes_and_stat_models,
)
from agents.scout import (
    compute_injury_redistribution,
    fetch_espn_context,
    fetch_espn_schedule_live,
    fetch_live_injuries_and_rosters,
    fetch_player_gamelog_live,
    fetch_team_standings_stats,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canopy NBA V2.7 Ridge ML & Walk-Forward Backtest Engine")
    parser.add_argument("positional_date", nargs="?", default=None, help="Optional positional date YYYY-MM-DD")
    parser.add_argument("--date", default=None, help="Target NBA slate date YYYY-MM-DD (defaults to today in America/New_York)")
    parser.add_argument("--include-tomorrow", action="store_true", help="Also include tomorrow ET in slates_by_date")
    parser.add_argument("--standard-only", action="store_true", help="Exclude goblin/demon alt lines")
    parser.add_argument("--force-odds", action="store_true", help="Bypass the morning ET hour gate when fetching today's odds")
    parser.add_argument("--output", default=None, help="Optional file path to write JSON output")
    parser.add_argument("--backtest", action="store_true", help="Print walk-forward backtest summary only")
    args = parser.parse_args()

    target_date = args.date or args.positional_date or get_et_today_str()
    include_alts = not args.standard_only

    if args.include_tomorrow:
        tomorrow_date = get_et_date_str(1)
        dates = [target_date] if target_date == tomorrow_date else [target_date, tomorrow_date]
        slate = generate_multi_day_slate(dates, include_alt_lines=include_alts, force_odds=args.force_odds)
    else:
        slate = generate_props_for_slate(target_date, include_alt_lines=include_alts, force_odds=args.force_odds)

    if args.backtest:
        print(json.dumps(slate.get("backtest_report", {}), indent=2))
    elif args.output:
        skip_write = False
        new_total = slate.get("props_count", 0) + sum(
            v.get("props_count", 0) for v in (slate.get("slates_by_date") or {}).values()
        )
        if (not slate.get("prizepicks_status", {}).get("available") or new_total == 0) and os.path.isfile(args.output):
            try:
                with open(args.output, "r", encoding="utf-8") as _f:
                    prev = json.load(_f)
                prev_total = prev.get("props_count", 0) + sum(
                    v.get("props_count", 0) for v in (prev.get("slates_by_date") or {}).values()
                )
                prev_dates = set((prev.get("slates_by_date") or {}).keys())
                if prev.get("date"):
                    prev_dates.add(prev["date"])
                if prev_total > 0 and target_date in prev_dates:
                    print(
                        f"[Canopy V2.7-ML] PrizePicks unavailable or empty ({slate.get('prizepicks_status', {}).get('error')}); "
                        f"preserving existing {args.output} ({prev_total} props)."
                    )
                    skip_write = True
            except Exception as _exc:
                if os.environ.get("CANOPY_DEBUG"):
                    print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
        if not skip_write:
            tmp_path = f"{args.output}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(slate, indent=2))
            os.replace(tmp_path, args.output)
            bt = slate.get("backtest_report", {})
            print(
                f"[Canopy V2.7-ML] Wrote {slate['props_count']} props "
                f"({slate['players_ingested_count']} live ESPN gamelogs, "
                f"cal={slate['calibration_method']}, "
                f"ML Brier={bt.get('brier_score')} vs Base={bt.get('baseline_brier')}, "
                f"ML MAE={bt.get('ml_mae')} vs Base={bt.get('baseline_mae')}) "
                f"for {target_date} to {args.output}"
            )
    else:
        print(json.dumps(slate, indent=2))
