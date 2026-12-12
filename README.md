# Canopy NBA (`Canopy-Argon-v2.6-ML`) — Quantitative NBA Prop Engine & Automated Slate Pipeline

Canopy NBA is a zero-dependency quantitative sports analytics platform that ingests live NBA schedules, rosters, injury reports, player game logs, PrizePicks projections, and US sportsbook odds to produce calibrated hit probabilities, market-discrepancy signals, and correlated multi-leg entry slips.

> **Disclaimer:** Canopy NBA is an experimental statistical modeling and research platform. Displayed probabilities, edges, and Monte Carlo slip simulations are out-of-sample model estimates, not guaranteed financial returns.

## System Architecture

1. **`canopy_nba_engine.py` (Core ML & Market Odds Engine — Pure Python Stdlib)**
   - **Multi-Source Live Ingestion:** Concurrently queries ESPN Scoreboard, 30-Team Standings, 30-Team Injuries, Active Rosters, and Athlete Game-Log APIs via `ThreadPoolExecutor`, alongside PrizePicks (`partner-api.prizepicks.com`) and The Odds API v4 (`api.the-odds-api.com`).
   - **Historical Training Corpus:** Trains walk-forward Ridge Regression minutes and per-stat projection models across **78,083 player-games** (`historical_boxscores.json.gz`, 2023–2026 seasons) combined with live 2026–27 regular-season box scores.
   - **Distributional & Calibration Pipeline:**
     - **Outlier-Damped Projections:** Blends winsorized L5 form (70% raw L5 / 30% L10 median), expanding per-minute rates, teammate injury minutes redistribution, back-to-back/3-in-4 fatigue, blowout risk, and opponent positional-archetype defensive multipliers.
     - **Exact Stat Distributions:** Student-t CDF (`df=7` via regularized incomplete beta) for Points & combos, Negative Binomial for Rebounds & Assists, and Beta-Binomial for 3-PT Made.
     - **Market Blending & Empirical Guards:** De-vigs live DraftKings/FanDuel/BetMGM/Caesars lines, derives `(Sum)` combo book lines (`Pts+Rebs+Asts`, `Pts+Rebs`, `Pts+Asts`, `Rebs+Asts`) from component single-stat odds, and applies empirical calibration guards against book-disagreeing or extreme unconfirmed model outliers.
   - **Pre-Tip Closing-Line & Slip Ledger (`predictions_ledger.json`):** Refreshes `PENDING` standard props up to tip-off (freezing the closing pre-tip PrizePicks line at game start), tracks exact `Top 5 +EV` slip membership (`is_top5_slip`), auto-grades against final ESPN box scores, and exports category shrinkage adjustments (`model_params.json`).

2. **`index.html` (Single-Page Analytics & Slip Builder UI)**
   - Renders real-time prop cards with PrizePicks vs. sportsbook line deltas (`Δ`), derived combo `(Sum)` indicators, injury/rest context tags, and L10 hit-rate history.
   - Synchronizes `slipPriorityTier` with the backend engine to power the **Top 5 +EV** auto-slip builder (enforcing active players, standard lines, and one leg per player) alongside a 5,000-trial Gaussian Copula Monte Carlo slip simulator.
   - Maintains unique alt-line keying (`player::stat::lineType::line`) for `goblin` and `demon` props and resets cross-date state cleanly on slate switches.

3. **`.github/workflows/update_slate.yml` (Automated CI/CD Slate Pipeline)**
   - Runs every 15 minutes (`*/15 * * * *`) on GitHub Actions to update `live_slate.json`, `odds_cache.json`, `predictions_ledger.json`, and `model_params.json` for today and tomorrow ET.
   - Protects The Odds API free-tier quota via per-game incremental caching, a 45-minute empty-game retry cooldown, automatic 3-market trimming on large slates (`>= 6` games), and a `--force-odds` bypass for manual `workflow_dispatch` runs.

4. **`prizepicks_live_server.py` (Hardened Local Proxy Server)**
   - Multi-threaded `ThreadingHTTPServer` bound to `127.0.0.1` whitelisting only `/`, `/index.html`, `/live_slate.json`, `/api/prizepicks`, and `/api/health`.

## Repository Files

| File | Purpose |
| --- | --- |
| `canopy_nba_engine.py` | Live data ingest, Ridge ML models, market odds integration, calibration, and grading ledger |
| `index.html` | Interactive frontend, live browser PrizePicks sync, prop cards, and Monte Carlo slip builder |
| `historical_boxscores.json.gz` | 78,083 historical NBA player-games (2023–2026) for walk-forward model training |
| `scrape_historical_boxscores.py` | Offline/batch ESPN historical box-score scraper |
| `predictions_ledger.json` | Pre-tip closing-line prediction log, `Top 5 +EV` slip tags, and auto-graded outcomes |
| `odds_cache.json` | Per-game incremental sportsbook odds cache and daily/monthly API quota tracker |
| `model_params.json` | Auto-tuned per-category shrinkage multipliers from graded ledger outcomes |
| `live_slate.json` | Generated multi-day slate payload consumed by GitHub Pages |
| `CHANGELOG.md` | Versioned engineering changelog of model, pipeline, and UI improvements |
