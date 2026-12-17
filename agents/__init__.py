"""
Canopy NBA Multi-Agent Package
==============================
Modularizes the Canopy NBA prop engine into specialized agents designed for
the free GitHub Actions + Google AI Studio (Gemini API) stack:
  - scout:        ESPN schedules, standings, injuries, rosters, gamelogs
  - market:       PrizePicks projections, The Odds API v4 cache, devigging
  - quant:        Ridge + HistGBDT models, PAVA, tracking priors, MC simulator
  - critic:       Pre-tip closing-line ledger, auto-grading, auto-tuning
  - picker:       Optimal correlated slip builder with Taco/promo anchoring
  - sentinel:     Continuous debugger, AST code auditor & efficiency profiler
  - orchestrator: Free-tier Gemini API tool-calling loop & deterministic pipeline
"""

from agents.common import MODEL_VERSION, get_et_date_str, get_et_today_str
from agents.critic import audit_ledger, update_predictions_ledger
from agents.picker import build_optimal_slips
from agents.sentinel import auto_fix, check_pipeline_health, run_full_audit, scan_codebase
from agents.market import (
    compute_verified_market,
    derive_combo_books_from_singles,
    fetch_prizepicks_nba_live,
    fetch_the_odds_api_props,
    parse_prizepicks_payload,
)
from agents.quant import (
    HistGBDTRegressor,
    apply_isotonic_knots,
    compute_tracking_adjustment,
    fit_isotonic_pava,
    load_historical_boxscores,
    load_nba_tracking_data,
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

__all__ = [
    "MODEL_VERSION",
    "get_et_today_str",
    "get_et_date_str",
    "fetch_team_standings_stats",
    "fetch_espn_schedule_live",
    "fetch_live_injuries_and_rosters",
    "fetch_player_gamelog_live",
    "fetch_espn_context",
    "compute_injury_redistribution",
    "parse_prizepicks_payload",
    "fetch_prizepicks_nba_live",
    "fetch_the_odds_api_props",
    "derive_combo_books_from_singles",
    "compute_verified_market",
    "HistGBDTRegressor",
    "fit_isotonic_pava",
    "apply_isotonic_knots",
    "load_historical_boxscores",
    "load_nba_tracking_data",
    "compute_tracking_adjustment",
    "train_minutes_and_stat_models",
    "run_walk_forward_backtest",
    "simulate_correlated_slip_mc",
    "update_predictions_ledger",
    "audit_ledger",
    "build_optimal_slips",
    "scan_codebase",
    "check_pipeline_health",
    "run_full_audit",
    "auto_fix",
]
