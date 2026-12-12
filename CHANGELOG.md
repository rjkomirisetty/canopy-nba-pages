# Changelog

All notable engineering, modeling, and data-pipeline improvements to Canopy NBA are documented in this file.

## [2.6.2] — 2026-12-12

### Model Calibration & Slip Accuracy
- **Outlier-Damped L5 Projections (`canopy_nba_engine.py`):** Blended raw L5 form (`70%`) with the player's L10 median (`30%`) to prevent single-game outlier spikes from inflating projections.
- **Empirical Calibration Guards (`canopy_nba_engine.py`):** Added probability damping calibrated on 1,080 graded PrizePicks props (`predictions_ledger.json`):
  - Pulls `raw_over` 60% toward `0.50` when the sportsbook consensus line disagrees with the model side (`book_diff <= -0.5`).
  - Damps unconfirmed extreme model-vs-line gaps (`MORE >= 3.5` or `LESS >= 2.5` without `>= 0.5` sportsbook confirmation).
  - Applies a `1.15x` calibration boost to sweet-spot `LESS` plays (`0.3 <= pp_line - proj <= 2.0`) on core stat categories.
- **Synchronized `Top 5 +EV` Tiering (`canopy_nba_engine.py`, `index.html`):** Aligned backend `_slip_priority_key` and frontend `slipPriorityTier` to demote book-disagreeing picks, unconfirmed extreme gaps, and unconfirmed `3-PT Made` / `Pts+Asts` props to Tier 0 while promoting market-confirmed and sweet-spot `LESS` plays to Tier 3.

### Market Odds & Combo Line Derivation
- **Derived Combo Book Lines (`canopy_nba_engine.py`, `index.html`):** Added `derive_combo_books_from_singles` to compute sportsbook consensus lines for `Pts+Rebs+Asts`, `Pts+Rebs`, `Pts+Asts`, and `Rebs+Asts` by summing matching bookmakers' `Points`, `Rebounds`, and `Assists` lines, rendered with `(Sum)` in `index.html`.
- **Morning Gate & Manual Override (`canopy_nba_engine.py`, `.github/workflows/update_slate.yml`):** Lowered the automatic ET morning gate from `10:00 AM ET` to `7:00 AM ET` and added `--force-odds` for manual `workflow_dispatch` runs.

### Pre-Tip Ledger & Alt-Line Data Integrity
- **Closing Pre-Tip Line & `Top 5 +EV` Tracking (`canopy_nba_engine.py`):** Updated `update_predictions_ledger` to preserve `opening_pp_line`, refresh `PENDING` pre-game entries up to tip-off, freeze the final pre-tip line when `is_pregame` turns `False`, tag `is_top5_slip` / `slip_tier`, and report `top5_slip_summary` separately from full-board metrics.
- **Alt-Line ID & Merge Fixes (`canopy_nba_engine.py`, `index.html`):** Included `pp_line` in prop IDs and frontend merge/deduplication keys for `goblin` and `demon` alt lines, cleared `appState.livePpStandardMap` on date changes, and added `payload.included` `stat_type` resolution in `fetchLivePrizePicksBoard`.

## [2.6.1] — 2026-12-11
- **Incremental Per-Game Odds Backfill (`canopy_nba_engine.py`):** Replaced all-or-nothing daily odds caching with per-game `fetched_games` tracking and a 45-minute retry cooldown for games whose props post later in the day.
- **Quota Protection:** Added automatic 3-market (`Points`, `Rebounds`, `Assists`) trimming on slates with `>= 6` games and dynamic daily budget flexing guarding a 15-credit monthly reserve.

## [2.6.0] — 2026-12-09
- **Ridge ML & Historical Corpus:** Added walk-forward Ridge Regression minutes and per-stat models trained across 78,083 historical player-games (`historical_boxscores.json.gz`), Isotonic PAVA calibration, and auto-grading `predictions_ledger.json`.
