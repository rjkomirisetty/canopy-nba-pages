# Canopy NBA V2.5 (Argon-v2.5) — Statistical Prop Engine & Walk-Forward Backtester

> **Experimental Disclaimer**: Canopy NBA is an experimental statistical modeling and research tool. Displayed probabilities, edges, and Monte Carlo slip returns are model estimates shrunk via walk-forward Brier-score minimization—not guaranteed financial returns. Props without an independent sportsbook quote are explicitly marked **No Market Odds**.

## Architecture
1. **`canopy_nba_engine.py` (Live ESPN Game-Log Ingest + Walk-Forward Backtester)**:
   - Accepts any date (`python3 canopy_nba_engine.py --date YYYY-MM-DD --output live_slate.json`).
   - Queries ESPN's live Scoreboard API, 30-Team Injury API, Active Team Roster API, and Athlete Game-Log API (`/apis/common/v3/sports/basketball/nba/athletes/{id}/gamelog`) in parallel using `ThreadPoolExecutor`.
   - Computes exact per-game `PRA = PTS + REB + AST`, minutes, usage rate, and 3PA from real 2026–27 regular-season box scores.
   - Implements exact mathematical distributions: **Exact Student-t CDF (`df=7`)** via Lentz's continued fraction for the regularized incomplete beta function $I_x(a, b)$, **Negative Binomial** for Rebounds/Assists, and **Beta-Binomial** for 3-PT Made.
   - Runs a strict pre-game **walk-forward backtest** (predicting game $t$ using only games $0 \dots t-1$) to fit the Brier-minimizing shrinkage factor $\lambda^*$ and export out-of-sample calibration buckets.
   - Never fabricates sportsbook lines or circular odds: props without a verified book quote carry `has_market_odds: false` and `book_line: null`.
2. **`index.html` (Single Canonical Frontend)**:
   - Shares the exact same `regIncompleteBeta` Student-t, Negative Binomial, Beta-Binomial, and $\lambda^*$ shrinkage math as `canopy_nba_engine.py`.
   - Displays explicit data freshness (`LIVE` vs `CACHED SNAPSHOT` with UTC timestamps), per-prop provenance, expected minutes & usage sensitivity sliders, a 5,000-trial Gaussian Copula Monte Carlo slip simulator with winner's curse adjustment, and a dedicated **Backtest & Calibration** tab.
3. **`prizepicks_live_server.py` (Hardened Multi-Threaded Local Server)**:
   - Uses `ThreadingHTTPServer` bound to `127.0.0.1` by default.
   - Strictly whitelists `/`, `/index.html`, `/live_slate.json`, `/api/prizepicks`, and `/api/health` (never exposing arbitrary working directory files) and returns HTTP `502` with JSON diagnostics on upstream failure.
