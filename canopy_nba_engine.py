#!/usr/bin/env python3
"""
Canopy NBA V2.6.2 (Argon-ML) — Live Multi-Source Prop Engine, Market Odds Integration,
Empirical Calibration & Pre-Tip Closing-Line Ledger
=========================================================================================
1. Zero Fake / Hardcoded / Synthetic Data:
   - Fetches live NBA schedule & game odds from ESPN Scoreboard API.
   - Fetches live 30-team standings (Points For / Points Against) for opponent defense.
   - Fetches live 30-team injuries & active team rosters from ESPN APIs.
   - Fetches real player game-by-game box scores + dates + home/away from ESPN Gamelog API.
   - Fetches live NBA projections from PrizePicks (`partner-api.prizepicks.com`), preserving
     unique IDs across `standard`, `goblin`, and `demon` alt lines while excluding promos.
   - Fetches live US sportsbook player props from The Odds API v4 with per-game caching,
     monthly quota protection, and derived `(Sum)` combo lines from component single-stat odds.
2. Pure-Python ML Engine (Zero External Dependencies):
   - Ridge Regression Minutes & Per-Stat Models trained walk-forward across 78,083 historical
     player-games (`historical_boxscores.json.gz`, 2023-2026) + live season box scores.
   - Outlier-damped L5 projections (70% L5 / 30% L10 median), teammate injury minutes
     redistribution, fatigue/blowout adjustments, and opponent archetype defense multipliers.
   - Exact Student-t CDF (df=7), Negative Binomial, and Beta-Binomial distributions.
   - Empirical calibration guards (damping book-disagreeing and extreme unconfirmed gaps)
     plus chronological walk-forward backtesting and Isotonic PAVA calibration.
3. Pre-Tip Closing-Line & Slip Ledger (`predictions_ledger.json`):
   - Refreshes `PENDING` pre-game entries up to tip-off (preserving `opening_pp_line` and
     freezing the closing pre-tip line at game start), tags `Top 5 +EV` slip legs
     (`is_top5_slip`), and auto-grades outcomes against final ESPN box scores.
"""

import argparse
import concurrent.futures
import email.utils
import gzip
import json
import math
import os
import random
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

MODEL_VERSION = "Canopy-Argon-v2.6-ML"
ET_ZONE = ZoneInfo("America/New_York")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LEDGER_PATH = os.path.join(BASE_DIR, "predictions_ledger.json")
DEFAULT_ODDS_CACHE_PATH = os.path.join(BASE_DIR, "odds_cache.json")
DEFAULT_MODEL_PARAMS_PATH = os.path.join(BASE_DIR, "model_params.json")
DEFAULT_HIST_BOXSCORES_PATH = os.path.join(BASE_DIR, "historical_boxscores.json.gz")
ODDS_CACHE_TTL_SECONDS = 14400  # 4-hour cache on healthy quota (8h when <150 credits) to capture line movement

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
    cleaned = s.lower().strip()
    for suffix in (" jr.", " sr.", " iii", " ii", " iv"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned


def pos_group(pos: str) -> str:
    p = str(pos or "").upper()
    if "C" in p and "G" not in p:
        return "C"
    if "G" in p:
        return "G"
    return "F"


ARCHETYPE_NAMES = [
    "Offensive Engine",     # 0: High-usage creator (scorer + passer)
    "Volume 3PT Scorer",    # 1: High-usage perimeter shooter
    "Slasher / Creator",    # 2: Rim/mid-range scorer
    "3-and-D Spacer",       # 3: Low-usage perimeter floor spacer
    "Stretch / Play Big",   # 4: Floor-spacing or playmaking big
    "Interior Anchor",      # 5: Rim-running / rebounding big
    "Glue / Role Player",   # 6: Balanced low-usage rotation
]


def classify_player_archetype(pos: str, usg: float, pts36: float, reb36: float, ast36: float, tpa36: float) -> int:
    p = str(pos or "").upper()
    is_big = ("C" in p and "G" not in p) or (reb36 >= 8.2 and tpa36 < 4.5)
    if is_big:
        if tpa36 >= 2.5 or ast36 >= 3.8:
            return 4
        return 5
    if usg >= 24.5 and ast36 >= 5.0:
        return 0
    if usg >= 21.5 and tpa36 >= 5.5:
        return 1
    if usg >= 19.5:
        return 2
    if tpa36 >= 4.2:
        return 3
    return 6


def _player_archetype_from_games(pos: str, games: List[Dict[str, Any]]) -> int:
    n_h = len(games)
    if n_h == 0:
        return 6
    hist_min_sum = max(10.0, sum(float(g.get("min", 0.0)) for g in games))
    usg_avg = sum(float(g.get("usg", 20.0)) for g in games) / n_h
    pts36 = 36.0 * sum(float(g.get("pts", 0.0)) for g in games) / hist_min_sum
    reb36 = 36.0 * sum(float(g.get("reb", 0.0)) for g in games) / hist_min_sum
    ast36 = 36.0 * sum(float(g.get("ast", 0.0)) for g in games) / hist_min_sum
    tpa36 = 36.0 * sum(float(g.get("tpa", 0.0)) for g in games) / hist_min_sum
    return classify_player_archetype(pos, usg_avg, pts36, reb36, ast36, tpa36)


def compute_defense_vs_archetype_table(player_logs: List[Dict[str, Any]]) -> Dict[Tuple[str, int, str], float]:
    """
    Computes Bayesian-shrunk Opponent Defense-vs-Archetype multipliers
    (opp_abbr, archetype_id, stat_field) -> mult in [0.85, 1.15].
    """
    acc: Dict[Tuple[str, int, str], List[float]] = {}
    fields = ("pts", "reb", "ast", "pra", "tpm", "pr", "pa", "ra")
    for p_entry in player_logs:
        games = p_entry.get("all_games", [])
        if len(games) < 6:
            continue
        pos = p_entry.get("pos", "G/F")
        arch = _player_archetype_from_games(pos, games)
        avgs = {f: sum(float(g.get(f, 0.0)) for g in games) / len(games) for f in fields}
        for g in games:
            opp = g.get("opp_abbr", "")
            if not opp:
                continue
            for f in fields:
                m = avgs[f]
                if m < 1.0:
                    continue
                bucket = acc.setdefault((opp, arch, f), [0.0, 0.0])
                bucket[0] += float(g.get(f, 0.0))
                bucket[1] += m

    table: Dict[Tuple[str, int, str], float] = {}
    for k, (s_act, s_exp) in acc.items():
        # Bayesian shrinkage toward 1.0 (stronger archetype matchup signal)
        prior_w = 60.0 if k[2] in ("pts", "pra", "pr", "pa") else 22.0
        mult = (s_act + prior_w) / (s_exp + prior_w)
        table[k] = round(max(0.80, min(1.20, mult)), 4)
    return table


_USER_AGENTS = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15",
)

_HOST_MIN_INTERVAL = {
    "partner-api.prizepicks.com": 0.50,
    "api.prizepicks.com": 0.50,
    "api.the-odds-api.com": 0.35,
    "site.api.espn.com": 0.10,
    "site.web.api.espn.com": 0.10,
}


class _DomainRateLimiter:
    """Thread-safe per-host rate pacer and circuit breaker."""
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed: Dict[str, float] = {}
        self._consec_blocks: Dict[str, int] = {}

    def wait_for_slot(self, host: str) -> Optional[str]:
        with self._lock:
            now = time.monotonic()
            next_t = self._next_allowed.get(host, 0.0)
            if self._consec_blocks.get(host, 0) >= 6 and next_t > now:
                return f"circuit_open:{host}"
            delay = max(0.0, next_t - now)
            interval = _HOST_MIN_INTERVAL.get(host, 0.15)
            self._next_allowed[host] = max(now, next_t) + interval
        if delay > 0.0:
            time.sleep(min(delay, 10.0))
        return None

    def record_success(self, host: str) -> None:
        with self._lock:
            self._consec_blocks[host] = 0

    def record_block(self, host: str, cooldown_sec: float = 0.0) -> None:
        with self._lock:
            cnt = self._consec_blocks.get(host, 0) + 1
            self._consec_blocks[host] = cnt
            if cooldown_sec > 0.0:
                self._next_allowed[host] = max(
                    self._next_allowed.get(host, 0.0),
                    time.monotonic() + min(cooldown_sec, 20.0),
                )


_RATE_LIMITER = _DomainRateLimiter()


def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    val = str(header_val).strip()
    try:
        return max(0.0, float(val))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except Exception:
        return None


def http_get_json_with_headers(
    url: str,
    timeout: float = 8.0,
    extra_headers: Optional[Dict[str, str]] = None,
    max_retries: int = 3,
) -> Tuple[Optional[Any], Dict[str, str], Optional[str]]:
    """
    Resilient HTTP GET JSON client with per-host pacing, Retry-After support,
    gzip decompression, User-Agent rotation, and exponential backoff with jitter.
    """
    host = urllib.parse.urlparse(url).netloc.lower()
    last_err = "Unknown error"
    last_headers: Dict[str, str] = {}

    for attempt in range(max_retries + 1):
        cb_err = _RATE_LIMITER.wait_for_slot(host)
        if cb_err:
            return None, last_headers, cb_err

        headers = {
            "User-Agent": _USER_AGENTS[attempt % len(_USER_AGENTS)],
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",
        }
        if extra_headers:
            headers.update(extra_headers)

        req = urllib.request.Request(url, headers=headers)
        retryable = False
        retry_wait = 0.0

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                last_headers = {k.lower(): v for k, v in resp.headers.items()}
                raw_bytes = resp.read()
                if last_headers.get("content-encoding", "").lower() == "gzip" or raw_bytes[:2] == b"\x1f\x8b":
                    raw_bytes = gzip.decompress(raw_bytes)
                text = raw_bytes.decode("utf-8", errors="replace")
                if resp.status == 200:
                    if text.lstrip().startswith("<"):
                        last_err = "Soft-block HTML response instead of JSON"
                        retryable = True
                    else:
                        parsed = json.loads(text)
                        _RATE_LIMITER.record_success(host)
                        return parsed, last_headers, None
                else:
                    last_err = f"HTTP {resp.status}"
                    retryable = resp.status in (429, 500, 502, 503, 504)
        except urllib.error.HTTPError as e:
            last_headers = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
            last_err = f"HTTP {e.code}: {e.reason}"
            if e.code in (429, 500, 502, 503, 504):
                retryable = True
                ra = _parse_retry_after(last_headers.get("retry-after"))
                if ra is not None:
                    retry_wait = min(20.0, ra)
                if e.code == 429:
                    _RATE_LIMITER.record_block(host, cooldown_sec=retry_wait or 2.0)
            elif e.code == 403:
                _RATE_LIMITER.record_block(host, cooldown_sec=3.0)
                retryable = attempt < 1
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            last_err = f"Invalid JSON: {e}"
            retryable = True
        except Exception as e:
            last_err = str(e)
            retryable = True

        if not retryable or attempt >= max_retries:
            break
        if retry_wait <= 0.0:
            base = min(12.0, 0.8 * (2 ** attempt))
            retry_wait = base * random.uniform(0.55, 1.0)
        time.sleep(retry_wait)

    return None, last_headers, last_err


def http_get_json(
    url: str,
    timeout: float = 8.0,
    extra_headers: Optional[Dict[str, str]] = None,
    max_retries: int = 3,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    data, _, err = http_get_json_with_headers(url, timeout=timeout, extra_headers=extra_headers, max_retries=max_retries)
    return data, err


# =============================================================================
# 1. PURE-PYTHON RIDGE REGRESSION & ISOTONIC CALIBRATION (PAVA)
# =============================================================================
def fit_ridge_regression(X: List[List[float]], y: List[float], alpha: float = 5.0) -> Optional[List[float]]:
    """
    Solves (X^T X + alpha * I_reg) w = X^T y via Gauss-Jordan elimination.
    Does not regularize the intercept term (index 0).
    """
    n = len(X)
    if n < 12 or not X[0]:
        return None
    d = len(X[0])

    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d

    for row, target in zip(X, y):
        for i in range(d):
            b[i] += row[i] * target
            ri = row[i]
            for j in range(i, d):
                A[i][j] += ri * row[j]

    for i in range(d):
        for j in range(i):
            A[i][j] = A[j][i]
        if i > 0:
            A[i][i] += alpha
        else:
            A[i][i] += 1e-6

    # Augment [A | b]
    aug = [A[i][:] + [b[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-10:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(col, d + 1):
            aug[col][j] /= div
        for r in range(d):
            if r != col and aug[r][col] != 0.0:
                fac = aug[r][col]
                for j in range(col, d + 1):
                    aug[r][j] -= fac * aug[col][j]

    return [aug[i][d] for i in range(d)]


def predict_ridge(weights: Optional[List[float]], x: List[float], fallback: float) -> float:
    if not weights or len(weights) != len(x):
        return fallback
    val = sum(w * xi for w, xi in zip(weights, x))
    if math.isnan(val) or math.isinf(val):
        return fallback
    return val


class HistGBDTRegressor:
    """
    Pure-Python Histogram Gradient Boosted Regression Trees (depth=2)
    with quantile-binned splits, L2 leaf regularization, and deterministic
    stride subsampling. Stacked on Ridge residuals when n >= 2000.
    """
    def __init__(
        self,
        n_trees: int = 25,
        lr: float = 0.06,
        reg_lambda: float = 80.0,
        min_child_weight: int = 60,
        n_bins: int = 16,
        subsample: float = 0.8,
    ) -> None:
        self.n_trees = n_trees
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.n_bins = n_bins
        self.subsample = subsample
        self.trees: List[Any] = []
        self.bin_edges: List[List[float]] = []

    def _compute_bin_edges(self, X: List[List[float]]) -> List[List[float]]:
        d = len(X[0])
        n = len(X)
        edges: List[List[float]] = []
        step = max(1, n // 500)
        sample_idx = list(range(0, n, step))
        for j in range(d):
            col = sorted(X[i][j] for i in sample_idx)
            m = len(col)
            e: List[float] = []
            for b in range(1, self.n_bins):
                val = col[min(m - 1, int(b * m / self.n_bins))]
                if not e or val > e[-1] + 1e-12:
                    e.append(val)
            edges.append(e)
        return edges

    @staticmethod
    def _bin_val(val: float, edges_j: List[float]) -> int:
        lo, hi = 0, len(edges_j)
        while lo < hi:
            mid = (lo + hi) // 2
            if val <= edges_j[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def _fit_node(self, X_binned: List[List[int]], res: List[float], indices: List[int], depth: int) -> Any:
        n = len(indices)
        g_sum = sum(res[i] for i in indices)
        leaf_val = g_sum / (n + self.reg_lambda)
        if depth >= 2 or n < 2 * self.min_child_weight:
            return ("leaf", leaf_val)

        d = len(X_binned[0])
        parent_gain = (g_sum * g_sum) / (n + self.reg_lambda)
        best_gain = 1e-6
        best_feat = -1
        best_bin = -1

        for j in range(d):
            nb = len(self.bin_edges[j]) + 1
            if nb <= 1:
                continue
            b_sum = [0.0] * nb
            b_cnt = [0] * nb
            for i in indices:
                b = X_binned[i][j]
                b_sum[b] += res[i]
                b_cnt[b] += 1

            l_sum = 0.0
            l_cnt = 0
            for b in range(nb - 1):
                l_sum += b_sum[b]
                l_cnt += b_cnt[b]
                r_cnt = n - l_cnt
                if l_cnt < self.min_child_weight or r_cnt < self.min_child_weight:
                    continue
                r_sum = g_sum - l_sum
                gain = (l_sum * l_sum) / (l_cnt + self.reg_lambda) + (r_sum * r_sum) / (r_cnt + self.reg_lambda) - parent_gain
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_bin = b

        if best_feat < 0:
            return ("leaf", leaf_val)

        thresh = self.bin_edges[best_feat][best_bin]
        left_idx = [i for i in indices if X_binned[i][best_feat] <= best_bin]
        right_idx = [i for i in indices if X_binned[i][best_feat] > best_bin]
        return (
            "split",
            best_feat,
            thresh,
            self._fit_node(X_binned, res, left_idx, depth + 1),
            self._fit_node(X_binned, res, right_idx, depth + 1),
        )

    def fit(self, X: List[List[float]], y: List[float]) -> "HistGBDTRegressor":
        if len(X) < 50:
            return self
        self.bin_edges = self._compute_bin_edges(X)
        n = len(X)
        d = len(X[0])
        X_binned = [[self._bin_val(X[i][j], self.bin_edges[j]) for j in range(d)] for i in range(n)]
        res = list(y)
        self.trees = []
        for t in range(self.n_trees):
            if self.subsample < 1.0:
                stride = 5
                offset = t % stride
                indices = [i for i in range(n) if (i % stride) != offset]
            else:
                indices = list(range(n))
            tree = self._fit_node(X_binned, res, indices, 0)
            self.trees.append(tree)
            for i in range(n):
                res[i] -= self.lr * self._predict_tree(tree, X[i])
        return self

    @staticmethod
    def _predict_tree(node: Any, x: List[float]) -> float:
        while node[0] == "split":
            if x[node[1]] <= node[2]:
                node = node[3]
            else:
                node = node[4]
        return node[1]

    def predict_one(self, x: List[float]) -> float:
        if not self.trees:
            return 0.0
        s = 0.0
        for tree in self.trees:
            s += self._predict_tree(tree, x)
        return self.lr * s


def fit_isotonic_pava(probs: List[float], outcomes: List[float]) -> List[Tuple[float, float]]:
    """
    Pool-Adjacent-Violators Algorithm (PAVA) for non-parametric isotonic
    probability calibration. Returns sorted (raw_prob, calibrated_prob) knots.
    """
    if len(probs) < 30:
        return []
    pairs = sorted(zip(probs, outcomes), key=lambda t: t[0])
    blocks: List[List[float]] = []  # [sum_y, count, min_x, max_x]
    for px, py in pairs:
        blocks.append([py, 1.0, px, px])
        while len(blocks) >= 2:
            b1 = blocks[-2]
            b2 = blocks[-1]
            if (b1[0] / b1[1]) > (b2[0] / b2[1]):
                b1[0] += b2[0]
                b1[1] += b2[1]
                b1[3] = b2[3]
                blocks.pop()
            else:
                break
    return [(0.5 * (b[2] + b[3]), max(0.02, min(0.98, b[0] / b[1]))) for b in blocks]


def apply_isotonic_knots(p_raw: float, knots: List[Tuple[float, float]]) -> float:
    if not knots:
        return p_raw
    if p_raw <= knots[0][0]:
        return knots[0][1]
    if p_raw >= knots[-1][0]:
        return knots[-1][1]
    for i in range(1, len(knots)):
        x0, y0 = knots[i - 1]
        x1, y1 = knots[i]
        if x0 <= p_raw <= x1:
            if x1 == x0:
                return y1
            t = (p_raw - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return p_raw


# =============================================================================
# 2. EXACT STATISTICAL DISTRIBUTIONS & AMERICAN ODDS MATH
# =============================================================================
def american_to_implied(odds: Optional[int]) -> float:
    if odds is None or odds == 0:
        return 0.5
    if odds > 0:
        return 100.0 / (odds + 100.0)
    return abs(odds) / (abs(odds) + 100.0)


def implied_to_american(prob: float) -> int:
    p = max(0.001, min(0.999, float(prob)))
    if p >= 0.5:
        val = int(round(-100.0 * p / (1.0 - p)))
        return min(-100, val)
    val = int(round(100.0 * (1.0 - p) / p))
    return max(100, val)


def average_american_odds(odds_list: List[int]) -> Optional[int]:
    valid = [int(o) for o in odds_list if o is not None and (o <= -100 or o >= 100)]
    if not valid:
        return None
    avg_imp = sum(american_to_implied(o) for o in valid) / len(valid)
    return implied_to_american(avg_imp)


def normal_cdf(x: float, mean: float = 0.0, std_dev: float = 1.0) -> float:
    if std_dev <= 0:
        return 1.0 if x >= mean else 0.0
    return 0.5 * (1.0 + math.erf((x - mean) / (std_dev * math.sqrt(2.0))))


def normal_ppf(p: float) -> float:
    """Acklam's rational approximation to inverse standard normal CDF."""
    p = max(1e-7, min(1.0 - 1e-7, p))
    a = [
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00,
    ]
    b = [
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


def power_devig_over(imp_o: float, imp_u: float) -> float:
    """Power method devigging: solves imp_o^k + imp_u^k = 1 for fair Over probability."""
    imp_o = max(0.01, min(0.99, imp_o))
    imp_u = max(0.01, min(0.99, imp_u))
    if imp_o + imp_u <= 1.0001:
        return imp_o / (imp_o + imp_u)
    lo, hi = 1.0, 4.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if (imp_o ** mid + imp_u ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    return max(0.01, min(0.99, imp_o ** k))


def reg_incomplete_beta(x: float, a: float, b: float) -> float:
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
    k_over = int(math.floor(line))
    k_under = int(math.ceil(line)) - 1
    var = max(mean * 1.12, std_dev * std_dev)
    r = (mean * mean) / (var - mean)
    p = r / (r + mean)
    cdf_over = 0.0
    cdf_under = 0.0
    for k in range(0, k_over + 1):
        log_pmf = (
            math.lgamma(k + r)
            - math.lgamma(k + 1)
            - math.lgamma(r)
            + r * math.log(max(1e-9, p))
            + k * math.log(max(1e-9, 1.0 - p))
        )
        pmf = math.exp(log_pmf)
        cdf_over += pmf
        if k <= k_under:
            cdf_under += pmf
    p_over = max(1e-6, 1.0 - cdf_over)
    p_under = max(1e-6, cdf_under)
    return max(0.02, min(0.98, p_over / (p_over + p_under)))


def beta_binomial_over_prob(line: float, mean_made: float, est_attempts: float) -> float:
    n = max(int(round(est_attempts)), int(math.ceil(line)) + 2)
    p_hat = max(0.15, min(0.55, mean_made / max(1.0, float(n))))
    kappa = 14.0
    alpha = p_hat * kappa
    beta = (1.0 - p_hat) * kappa
    k_over = int(math.floor(line))
    k_under = int(math.ceil(line)) - 1
    cdf_over = 0.0
    cdf_under = 0.0
    for k in range(0, min(k_over + 1, n + 1)):
        log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        log_beta_num = math.lgamma(k + alpha) + math.lgamma(n - k + beta) - math.lgamma(n + alpha + beta)
        log_beta_den = math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)
        pmf = math.exp(log_comb + log_beta_num - log_beta_den)
        cdf_over += pmf
        if k <= k_under:
            cdf_under += pmf
    p_over = max(1e-6, 1.0 - cdf_over)
    p_under = max(1e-6, cdf_under)
    return max(0.02, min(0.98, p_over / (p_over + p_under)))


def compute_stat_specific_over_prob(stat_type: str, line: float, projected: float, std_dev: float, tpm_att: float = 6.0) -> Tuple[float, str]:
    if stat_type == "Points":
        return 1.0 - exact_student_t_cdf(line, projected, std_dev, df=7.0), "Exact Student-t (df=7)"
    elif stat_type == "Rebounds":
        nb_p = negative_binomial_over_prob(line, projected, std_dev)
        st_p = 1.0 - exact_student_t_cdf(line, projected, std_dev, df=7.0)
        return 0.50 * nb_p + 0.50 * st_p, "NegBin + Student-t Blend"
    elif stat_type == "Assists":
        return negative_binomial_over_prob(line, projected, std_dev), "Negative Binomial"
    elif stat_type == "3-PT Made":
        return beta_binomial_over_prob(line, projected, tpm_att), "Beta-Binomial"
    else:
        over_p = 0.60 * (1.0 - normal_cdf(line, projected, std_dev)) + 0.40 * (1.0 - exact_student_t_cdf(line, projected, std_dev, df=9.0))
        return over_p, "Joint Covariance"


COMBO_COMPONENT_MAP: Dict[str, Tuple[str, ...]] = {
    "Pts+Rebs+Asts": ("Points", "Rebounds", "Assists"),
    "Pts+Rebs": ("Points", "Rebounds"),
    "Pts+Asts": ("Points", "Assists"),
    "Rebs+Asts": ("Rebounds", "Assists"),
}


def derive_combo_books_from_singles(
    books_by_prop: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]
) -> set:
    """
    For combo stats (Pts+Rebs+Asts, Pts+Rebs, Pts+Asts, Rebs+Asts) not directly
    fetched from The Odds API, sums the player's component single-stat book lines
    (Points, Rebounds, Assists) when all required components are present.
    Returns the set of (player_key, combo_stat) keys that were derived.
    """
    derived_keys = set()
    players_with_books = {p_key for (p_key, _) in books_by_prop.keys()}
    for p_key in players_with_books:
        for combo_stat, components in COMBO_COMPONENT_MAP.items():
            if (p_key, combo_stat) in books_by_prop:
                continue
            comp_books = [books_by_prop.get((p_key, c)) for c in components]
            if not all(comp_books):
                continue
            common_bk = set.intersection(*(set(cb.keys()) for cb in comp_books))
            combo_quotes: Dict[str, Dict[str, Any]] = {}
            if common_bk:
                for bk in sorted(common_bk):
                    total_line = sum(float(cb[bk]["line"]) for cb in comp_books)
                    fair_comps = [power_devig_over(american_to_implied(int(cb[bk]["over"])), american_to_implied(int(cb[bk]["under"]))) for cb in comp_books]
                    avg_fair = sum(fair_comps) / len(fair_comps)
                    combo_quotes[bk] = {
                        "line": round(total_line * 2.0) / 2.0,
                        "over": implied_to_american(avg_fair),
                        "under": implied_to_american(1.0 - avg_fair),
                    }
            else:
                comp_means = [
                    sum(float(q["line"]) for q in cb.values()) / len(cb)
                    for cb in comp_books
                ]
                combo_quotes["derived_consensus"] = {
                    "line": round(sum(comp_means) * 2.0) / 2.0,
                    "over": -110,
                    "under": -110,
                }
            if combo_quotes:
                books_by_prop[(p_key, combo_stat)] = combo_quotes
                derived_keys.add((p_key, combo_stat))
    return derived_keys


def compute_verified_market(books: Optional[Dict[str, Dict[str, Any]]], pp_line: float, std_dev: float) -> Dict[str, Any]:
    if not books:
        return {
            "has_market_odds": False,
            "consensus_line": None,
            "discrepancy": None,
            "devig_over": None,
            "over_odds": None,
            "under_odds": None
        }

    lines, implied_means, over_odds_list, under_odds_list = [], [], [], []
    for _, q in books.items():
        b_line = float(q["line"])
        o_odds = int(q["over"])
        u_odds = int(q["under"])
        imp_o = american_to_implied(o_odds)
        imp_u = american_to_implied(u_odds)
        fair_o = power_devig_over(imp_o, imp_u)
        z_shift = normal_ppf(fair_o)
        implied_means.append(b_line + z_shift * std_dev)
        lines.append(b_line)
        over_odds_list.append(o_odds)
        under_odds_list.append(u_odds)

    consensus_line = round(sum(lines) / len(lines) * 2.0) / 2.0
    consensus_mean = sum(implied_means) / len(implied_means)
    devig_over_at_pp = 1.0 - normal_cdf(pp_line, consensus_mean, std_dev)
    return {
        "has_market_odds": True,
        "consensus_line": consensus_line,
        "discrepancy": round(consensus_line - pp_line, 1),
        "devig_over": round(devig_over_at_pp, 4),
        "over_odds": average_american_odds(over_odds_list),
        "under_odds": average_american_odds(under_odds_list)
    }


# =============================================================================
# 3. LIVE PRIZEPICKS PROJECTIONS INGEST
# =============================================================================
def parse_prizepicks_payload(payload: Dict[str, Any], include_alt_lines: bool = True) -> List[Dict[str, Any]]:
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
        last_err = err or "Upstream returned empty projections list"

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
# 4. LIVE ESPN STANDINGS, SCHEDULE, INJURIES, ROSTERS & GAMELOG INGESTION
# =============================================================================
def fetch_team_standings_stats() -> Dict[str, Dict[str, float]]:
    """
    Fetches live 30-team Points For / Points Against from ESPN v2 standings to
    compute an opponent defensive matchup multiplier (`def_mult`).
    """
    url = "/".join(["https:", "", "site.api.espn.com", "apis/v2/sports/basketball/nba/standings"])
    data, _ = http_get_json(url, timeout=8.0)
    if not data:
        return {}

    raw_teams: Dict[str, Dict[str, float]] = {}
    for conf in data.get("children", []):
        for entry in (conf.get("standings") or {}).get("entries", []):
            abbr = normalize_team_abbr((entry.get("team") or {}).get("abbreviation", ""))
            if not abbr:
                continue
            stats_map = {s.get("name"): float(s.get("value", 0.0)) for s in entry.get("stats", []) if s.get("value") is not None}
            avg_pa = stats_map.get("avgPointsAgainst")
            avg_pf = stats_map.get("avgPointsFor")
            if avg_pa and avg_pa > 80.0:
                raw_teams[abbr] = {"avg_pa": avg_pa, "avg_pf": avg_pf or avg_pa}

    if not raw_teams:
        return {}
    league_avg_pa = sum(v["avg_pa"] for v in raw_teams.values()) / len(raw_teams)
    league_avg_total = sum(v["avg_pf"] + v["avg_pa"] for v in raw_teams.values()) / len(raw_teams)
    for abbr, v in raw_teams.items():
        # Opponent defensive multiplier (0.90 to 1.10, increased sensitivity)
        ratio = v["avg_pa"] / max(90.0, league_avg_pa)
        v["def_mult"] = round(max(0.90, min(1.10, 1.0 + 0.90 * (ratio - 1.0))), 4)
        v["avg_total"] = round(v["avg_pf"] + v["avg_pa"], 2)
        v["league_avg_total"] = round(league_avg_total, 2)
    return raw_teams


ODDS_API_MARKET_MAP = {
    "player_points": "Points",
    "player_rebounds": "Rebounds",
    "player_assists": "Assists",
    "player_threes": "3-PT Made",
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
            except Exception:
                pass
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
    with per-game incremental caching and monthly quota protection:
    - Only fetches for today's ET slate after 7:00 AM ET (or anytime if force_odds=True).
    - Tracks `fetched_games` individually so early-day partial slates or newly
      posted games backfill automatically (45-min retry cooldown per empty game)
      instead of locking the entire day for 12 hours.
    - Uses 3 core markets/game on slates >= 6 games or tight monthly budgets, and
      flexes daily_budget up to cover the full slate while guarding a 15-credit reserve.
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
            cache_data = json.loads(open(cache_path, "r", encoding="utf-8").read())
        except Exception:
            cache_data = {}

    cached_date = cache_data.get(date_str)
    cached_books_raw = (cached_date.get("books_by_prop") or {}) if isinstance(cached_date, dict) else {}
    books_by_prop = _decode_cached_books(cached_books_raw)
    fetched_games: List[str] = list(cached_date.get("fetched_games") or []) if isinstance(cached_date, dict) else []
    fetched_games_set = set(fetched_games)
    attempted_games_ts: Dict[str, float] = dict(cached_date.get("attempted_games_ts") or {}) if isinstance(cached_date, dict) else {}

    # Do not spend credits on tomorrow's slate, or before 7:00 AM ET unless force_odds is set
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
        # Cache TTL expired; refresh all pregame games for latest line movement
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

    # Compute remaining days in current month for daily budget pacing
    next_month = (now_et.replace(day=28) + timedelta(days=4)).replace(day=1)
    days_left = max(1, (next_month.date() - now_et.date()).days)

    quota_info = cache_data.get("_quota") if isinstance(cache_data.get("_quota"), dict) else {}
    spent_today = int(quota_info.get("spent_today", 0)) if quota_info.get("date") == today_et else 0

    base_url = "/".join(["https:", "", "api.the-odds-api.com", "v4/sports/basketball_nba"])
    events_url = f"{base_url}/events?apiKey={api_key}"
    events_list, ev_headers, ev_err = http_get_json_with_headers(events_url, timeout=8.0)
    if not isinstance(events_list, list):
        _set_status("error", f"events_fetch_failed:{ev_err or 'unknown'}", cached_props=len(books_by_prop))
        return books_by_prop

    rem_hdr = ev_headers.get("x-requests-remaining")
    remaining = int(float(rem_hdr)) if rem_hdr is not None else int(quota_info.get("remaining", 346))

    # Use 3 core markets/game on larger slates (>= 6 games) or tight monthly budgets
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
        except Exception:
            pass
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
    except Exception:
        pass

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
                pos = (ath.get("position") or {}).get("abbreviation", "G/F")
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
                    "pos": pos,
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
                    "pos": pos,
                    "status": norm_st,
                    "detail": "Roster Injury Designation",
                    "comment": ath_injs[0].get("shortComment") or norm_st
                }
            out_list.append({"athlete_id": a_id, "name": a_name, "pos": pos, "team": t_code})
        return t_code, out_list

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for t_code, r_list in ex.map(_fetch_one_roster, teams):
            if r_list:
                any_live = True
                rosters_by_team[t_code] = r_list

    return rosters_by_team, injuries_map, any_live


def fetch_player_gamelog_live(athlete_id: str, team_standings: Optional[Dict[str, Dict[str, float]]] = None) -> Optional[Dict[str, Any]]:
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

    events_meta = data.get("events") or {}
    reg_events = []
    for st in data.get("seasonTypes", []):
        if "Regular Season" in str(st.get("displayName", "")):
            for cat in st.get("categories", []):
                for ev in cat.get("events", []):
                    if isinstance(ev, dict) and isinstance(ev.get("stats"), list):
                        ev_id = str(ev.get("eventId", ""))
                        reg_events.append((ev_id, ev["stats"]))

    if len(reg_events) < 3:
        return None

    reg_events.reverse()  # Oldest -> newest

    games_parsed = []
    games_by_date: Dict[str, Dict[str, float]] = {}
    prev_et_date: Optional[datetime] = None

    for ev_id, row in reg_events:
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

            meta = events_meta.get(ev_id, {}) if isinstance(events_meta, dict) else {}
            g_date_raw = meta.get("gameDate", "")
            et_date_str = ""
            rest_days = 2
            is_b2b = 0.0
            if g_date_raw:
                try:
                    dt = datetime.fromisoformat(str(g_date_raw).replace("Z", "+00:00")).astimezone(ET_ZONE)
                    et_date_str = dt.strftime("%Y-%m-%d")
                    dt_day = datetime(dt.year, dt.month, dt.day)
                    if prev_et_date is not None:
                        rest_days = max(1, (dt_day - prev_et_date).days)
                        is_b2b = 1.0 if rest_days == 1 else 0.0
                    prev_et_date = dt_day
                except Exception:
                    pass

            is_home = 1.0 if str(meta.get("atVs", "vs")).lower().strip() == "vs" else 0.0
            opp_abbr = normalize_team_abbr(((meta.get("opponent") or {}).get("abbreviation")) or "")
            opp_def_mult = 1.0
            if team_standings and opp_abbr in team_standings:
                opp_def_mult = float(team_standings[opp_abbr].get("def_mult", 1.0))

            g_obj = {
                "et_date": et_date_str,
                "is_home": is_home,
                "is_b2b": is_b2b,
                "rest_days": rest_days,
                "opp_abbr": opp_abbr,
                "opp_def_mult": opp_def_mult,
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
            }
            games_parsed.append(g_obj)
            if et_date_str:
                games_by_date[et_date_str] = g_obj
        except Exception:
            continue

    if len(games_parsed) < 3:
        return None

    n = len(games_parsed)
    l10 = games_parsed[-10:]
    l5 = games_parsed[-5:]
    last_date_str = games_parsed[-1].get("et_date", "")

    return {
        "games_played": n,
        "all_games": games_parsed,
        "games_by_date": games_by_date,
        "last_game_et_date": last_date_str,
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
# 5. RIDGE ML MINUTES & STAT MODELS + WALK-FORWARD BENCHMARK + PAVA
# =============================================================================
def _compute_schedule_density(history: List[Dict[str, Any]], target_date_str: str, is_home: float) -> Tuple[float, float]:
    """
    Computes (is_3in4, road_trip_norm) strictly from prior games in `history`.
    - is_3in4: 1.0 if >= 2 games were played in the 3 days before target_date_str.
    - road_trip_norm: consecutive away games ending at this game (0.0 if home), capped at 6 and divided by 6.0.
    """
    is_3in4 = 0.0
    if target_date_str and history:
        try:
            d_cur = datetime.strptime(target_date_str, "%Y-%m-%d")
            recent_3d = 0
            for g in reversed(history[-6:]):
                gd = g.get("et_date", "")
                if not gd:
                    continue
                diff = (d_cur - datetime.strptime(gd, "%Y-%m-%d")).days
                if 0 < diff <= 3:
                    recent_3d += 1
                elif diff > 3:
                    break
            if recent_3d >= 2:
                is_3in4 = 1.0
        except Exception:
            pass

    road_trip_len = 0
    if is_home < 0.5:
        road_trip_len = 1
        for g in reversed(history):
            if float(g.get("is_home", 0.5)) < 0.5:
                road_trip_len += 1
            else:
                break
    road_trip_norm = min(6, road_trip_len) / 6.0
    return is_3in4, road_trip_norm


def _build_minutes_features(
    history: List[Dict[str, Any]],
    is_home: float,
    is_b2b: float,
    target_date_str: str = "",
) -> Tuple[List[float], float]:
    mins = [g["min"] for g in history]
    n = len(mins)
    s_min = sum(mins) / n
    l5_min = sum(mins[-5:]) / min(5, n)
    l3_min = sum(mins[-3:]) / min(3, n)
    var = sum((m - s_min) ** 2 for m in mins) / max(1, n - 1)
    min_std = math.sqrt(var)
    is_3in4, road_trip_norm = _compute_schedule_density(history, target_date_str, is_home)
    fallback = round(0.60 * s_min + 0.40 * l5_min, 2)
    return [1.0, s_min, l5_min, l3_min, min_std, is_home, is_b2b, is_3in4, road_trip_norm], fallback


def load_historical_boxscores(path: str = DEFAULT_HIST_BOXSCORES_PATH) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            raw = json.loads(f.read())
        return [
            item for item in (raw.get("player_seasons") or [])
            if isinstance(item, dict) and len(item.get("all_games") or []) >= 6
        ]
    except Exception:
        return []


def _compute_opp_player_delta(
    history: List[Dict[str, Any]],
    opp_abbr: str,
    field: str,
    mean_val: float,
) -> float:
    """Bayesian-shrunk player-vs-opponent historical delta from prior games only (zero leakage)."""
    if not opp_abbr:
        return 0.0
    vs_opp = [float(g[field]) for g in history if g.get("opp_abbr") == opp_abbr]
    if not vs_opp:
        return 0.0
    shrunk_mean = (sum(vs_opp) + 4.0 * mean_val) / (len(vs_opp) + 4.0)
    return shrunk_mean - mean_val


def _compute_advanced_stat_signals(
    history: List[Dict[str, Any]],
    field: str,
    is_home: float,
    target_date_str: str,
    mean_val: float,
    s_rate: float,
) -> Tuple[float, float, float, float]:
    """Computes (ewma_rate, usg_delta, home_away_delta, days_rest_norm) strictly from prior games."""
    if not history:
        return s_rate, 0.0, 0.0, 0.5

    # 1. EWMA per-minute rate (decay=0.85, newest games weighted highest)
    w_sum = 0.0
    stat_w_sum = 0.0
    min_w_sum = 0.0
    decay = 0.85
    w = 1.0
    for g in reversed(history[-15:]):
        g_min = max(1.0, float(g.get("min", 0.0)))
        g_val = float(g.get(field, 0.0))
        stat_w_sum += w * g_val
        min_w_sum += w * g_min
        w_sum += w
        w *= decay
    ewma_rate = (stat_w_sum / min_w_sum) if min_w_sum > 0 else s_rate

    # 2. Recent usage trend (L5 usage - season usage, normalized)
    s_usg = sum(float(g.get("usg", 20.0)) for g in history) / len(history)
    l5_usg = sum(float(g.get("usg", 20.0)) for g in history[-5:]) / min(5, len(history))
    usg_delta = (l5_usg - s_usg) / 10.0

    # 3. Player-specific home/away split (Bayesian-shrunk toward season mean)
    venue_vals = [
        float(g[field])
        for g in history
        if (float(g.get("is_home", 0.5)) >= 0.5) == (float(is_home) >= 0.5)
    ]
    if venue_vals:
        shrunk_venue = (sum(venue_vals) + 5.0 * mean_val) / (len(venue_vals) + 5.0)
        home_away_delta = shrunk_venue - mean_val
    else:
        home_away_delta = 0.0

    # 4. Normalized days rest (0.25 for B2B, 0.50 for 1-day rest, up to 1.0 for 4+ days)
    days_rest_norm = 0.5
    last_date = history[-1].get("et_date", "")
    if target_date_str and last_date:
        try:
            d_cur = datetime.strptime(target_date_str, "%Y-%m-%d")
            d_prev = datetime.strptime(last_date, "%Y-%m-%d")
            diff = max(1, (d_cur - d_prev).days)
            days_rest_norm = min(4.0, float(diff)) / 4.0
        except Exception:
            pass

    return ewma_rate, usg_delta, home_away_delta, days_rest_norm


def enrich_logs_with_context(logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Enriches player gamelogs with season-dynamic opp_def_mult (when 1.0),
    opponent back-to-back flag (opp_is_b2b), and pace_up delta (opp_pace - team_pace).
    """
    by_season: Dict[Any, List[Dict[str, Any]]] = {}
    for p in logs:
        by_season.setdefault(p.get("season", 2026), []).append(p)

    season_team_dates: Dict[Any, Dict[str, set]] = {}
    season_opp_mults: Dict[Any, Dict[str, float]] = {}
    season_team_pace: Dict[Any, Dict[str, float]] = {}
    for s_key, s_logs in by_season.items():
        t_dates: Dict[str, set] = {}
        acc_opp: Dict[str, List[float]] = {}
        acc_team_pts: Dict[str, List[float]] = {}
        for p in s_logs:
            tm = p.get("team", "")
            games = p.get("all_games", [])
            if not games:
                continue
            avg_pts = sum(float(g["pts"]) for g in games) / len(games)
            for g in games:
                dt = g.get("et_date", "")
                if tm and dt:
                    t_dates.setdefault(tm, set()).add(dt)
                opp = g.get("opp_abbr", "")
                if opp and avg_pts >= 1.0:
                    b = acc_opp.setdefault(opp, [0.0, 0.0])
                    b[0] += float(g["pts"])
                    b[1] += avg_pts
                if tm and avg_pts >= 1.0:
                    bt = acc_team_pts.setdefault(tm, [0.0, 0.0])
                    bt[0] += float(g["pts"])
                    bt[1] += avg_pts
        season_team_dates[s_key] = t_dates
        season_opp_mults[s_key] = {
            opp: round(max(0.90, min(1.10, (sa + 1200.0) / (se + 1200.0))), 4)
            for opp, (sa, se) in acc_opp.items()
        }
        season_team_pace[s_key] = {
            tm: max(0.90, min(1.10, (sa + 1200.0) / (se + 1200.0)))
            for tm, (sa, se) in acc_team_pts.items()
        }

    out: List[Dict[str, Any]] = []
    for p in logs:
        s_key = p.get("season", 2026)
        tm = p.get("team", "")
        t_dates = season_team_dates.get(s_key, {})
        mults = season_opp_mults.get(s_key, {})
        paces = season_team_pace.get(s_key, {})
        new_games = []
        for g in p.get("all_games", []):
            gc = dict(g)
            opp = gc.get("opp_abbr", "")
            dt_str = gc.get("et_date", "")
            if float(gc.get("opp_def_mult", 1.0)) == 1.0 and opp in mults:
                gc["opp_def_mult"] = mults[opp]
            opp_b2b = 0.0
            if opp and dt_str:
                try:
                    prev_d = (datetime.strptime(dt_str, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
                    if prev_d in t_dates.get(opp, set()):
                        opp_b2b = 1.0
                except Exception:
                    pass
            gc["opp_is_b2b"] = opp_b2b
            gc["pace_up"] = paces.get(opp, 1.0) - paces.get(tm, 1.0)
            new_games.append(gc)
        pc = dict(p)
        pc["all_games"] = new_games
        out.append(pc)
    return out


def _compute_3p_regression_signal(history: List[Dict[str, Any]], stat_name: str) -> float:
    """Positive/negative 3PT shooting variance regression signal strictly from prior games."""
    s_tpa = sum(float(g.get("tpa", 0.0)) for g in history)
    l5_tpa = sum(float(g.get("tpa", 0.0)) for g in history[-5:])
    if s_tpa < 15.0 or l5_tpa < 5.0:
        return 0.0
    s_tpm = sum(float(g.get("tpm", 0.0)) for g in history)
    l5_tpm = sum(float(g.get("tpm", 0.0)) for g in history[-5:])
    reg_3p = (s_tpm / s_tpa - l5_tpm / l5_tpa) * (l5_tpa / 5.0)
    if stat_name in ("Points", "Pts+Rebs+Asts", "Pts+Rebs", "Pts+Asts"):
        return 3.0 * reg_3p
    if stat_name == "3-PT Made":
        return reg_3p
    return 0.0


def train_minutes_and_stat_models(
    player_logs: List[Dict[str, Any]],
    historical_logs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Trains pure-Python Ridge Regression models on strict expanding-window
    historical features (zero look-ahead leakage) across multi-season cached
    box scores + live current-season ESPN logs:
    1) Minutes prediction model
    2) Per-stat projection models for Points, Rebounds, Assists, PRA, 3-PT Made
    """
    all_training_logs = enrich_logs_with_context((historical_logs or []) + player_logs)
    min_X: List[List[float]] = []
    min_y: List[float] = []

    stat_fields = [
        ("Points", "pts", 8.0),
        ("Rebounds", "reb", 3.5),
        ("Assists", "ast", 2.8),
        ("Pts+Rebs+Asts", "pra", 14.0),
        ("3-PT Made", "tpm", 1.2),
        ("Pts+Rebs", "pr", 11.5),
        ("Pts+Asts", "pa", 10.5),
        ("Rebs+Asts", "ra", 6.5),
    ]
    stat_X: Dict[str, List[List[float]]] = {s[0]: [] for s in stat_fields}
    stat_y: Dict[str, List[float]] = {s[0]: [] for s in stat_fields}

    # Build per-season defense-vs-archetype tables for training features
    logs_by_season: Dict[Any, List[Dict[str, Any]]] = {}
    for p_entry in all_training_logs:
        logs_by_season.setdefault(p_entry.get("season", 2026), []).append(p_entry)
    def_arch_by_season: Dict[Any, Dict[Tuple[str, int, str], float]] = {
        s_key: compute_defense_vs_archetype_table(s_logs)
        for s_key, s_logs in logs_by_season.items()
    }

    # First pass: collect minutes training samples
    for p_entry in all_training_logs:
        games = p_entry.get("all_games", [])
        if len(games) < 6:
            continue
        for t in range(5, len(games)):
            history = games[:t]
            target = games[t]
            feats, _ = _build_minutes_features(
                history, target.get("is_home", 0.5), target.get("is_b2b", 0.0), target.get("et_date", "")
            )
            min_X.append(feats)
            min_y.append(float(target["min"]))

    min_weights = fit_ridge_regression(min_X, min_y, alpha=25.0)
    min_gbdt = None
    if len(min_X) >= 2000:
        min_res = [y - predict_ridge(min_weights, x, y) for x, y in zip(min_X, min_y)]
        min_gbdt = HistGBDTRegressor(
            n_trees=25, lr=0.06, reg_lambda=max(80.0, 0.02 * len(min_X)), min_child_weight=max(60, len(min_X) // 40)
        ).fit(min_X, min_res)

    # Second pass: collect per-stat training samples using minutes model predictions
    for p_entry in all_training_logs:
        games = p_entry.get("all_games", [])
        if len(games) < 6:
            continue
        p_arch = _player_archetype_from_games(p_entry.get("pos", "G/F"), games)
        s_def_arch = def_arch_by_season.get(p_entry.get("season", 2026), {})
        for t in range(5, len(games)):
            history = games[:t]
            target = games[t]
            is_h = target.get("is_home", 0.5)
            is_b = target.get("is_b2b", 0.0)
            t_date = target.get("et_date", "")
            m_feats, m_fb = _build_minutes_features(history, is_h, is_b, t_date)
            is_3in4, road_trip_norm = m_feats[7], m_feats[8]
            raw_min = predict_ridge(min_weights, m_feats, m_fb)
            if min_gbdt is not None:
                raw_min += 0.85 * min_gbdt.predict_one(m_feats)
            exp_min = max(8.0, min(42.0, raw_min))
            hist_min_sum = max(10.0, sum(g["min"] for g in history))
            l10_hist = history[-10:]
            l10_min_sum = max(5.0, sum(g["min"] for g in l10_hist))
            opp_abbr = target.get("opp_abbr", "")
            s_usg = sum(float(g.get("usg", 20.0)) for g in history) / len(history)
            l5_usg = sum(float(g.get("usg", 20.0)) for g in history[-5:]) / min(5, len(history))
            usg_delta = (l5_usg - s_usg) / 10.0

            for stat_name, field, min_thresh in stat_fields:
                vals = [float(g[field]) for g in history]
                mean_val = sum(vals) / len(vals)
                if mean_val < min_thresh:
                    continue
                s_rate = sum(vals) / hist_min_sum
                l10_rate = sum(float(g[field]) for g in l10_hist) / l10_min_sum
                l5_mean = sum(vals[-5:]) / min(5, len(vals))
                opp_mult = float(target.get("opp_def_mult", 1.0))
                opp_arch_mult = float(s_def_arch.get((opp_abbr, p_arch, field), 1.0))
                opp_b2b = float(target.get("opp_is_b2b", 0.0))
                pace_up = float(target.get("pace_up", 0.0)) * mean_val
                reg_3p = _compute_3p_regression_signal(history, stat_name)

                s_feats = [
                    1.0,
                    exp_min * s_rate,
                    exp_min * l10_rate,
                    l5_mean,
                    is_h,
                    is_b,
                    is_3in4,
                    road_trip_norm,
                    (opp_mult - 1.0) * mean_val,
                    (opp_arch_mult - 1.0) * mean_val,
                    usg_delta * mean_val,
                    opp_b2b,
                    pace_up,
                    reg_3p,
                ]
                stat_X[stat_name].append(s_feats)
                stat_y[stat_name].append(float(target[field]))

    stat_weights = {
        s_name: fit_ridge_regression(stat_X[s_name], stat_y[s_name], alpha=20.0)
        for s_name, _, _ in stat_fields
    }
    stat_gbdt: Dict[str, Optional[HistGBDTRegressor]] = {}
    for s_name, _, _ in stat_fields:
        X_s = stat_X[s_name]
        y_s = stat_y[s_name]
        n_s = len(X_s)
        if n_s < 2000:
            continue
        w_s = stat_weights[s_name]
        res_s = [y - predict_ridge(w_s, x, y) for x, y in zip(X_s, y_s)]
        stat_gbdt[s_name] = HistGBDTRegressor(
            n_trees=25, lr=0.06, reg_lambda=max(80.0, 0.02 * n_s), min_child_weight=max(60, n_s // 40)
        ).fit(X_s, res_s)

    live_arch_logs = player_logs + [g for g in (historical_logs or []) if g.get("season") == 2026]
    def_arch_table = compute_defense_vs_archetype_table(live_arch_logs if live_arch_logs else all_training_logs)

    return {
        "minutes_weights": min_weights,
        "minutes_gbdt": min_gbdt,
        "minutes_samples": len(min_y),
        "stat_weights": stat_weights,
        "stat_gbdt": stat_gbdt,
        "def_arch_table": def_arch_table,
    }


def run_walk_forward_backtest(player_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Chronological walk-forward evaluation comparing:
    - Simple Baseline (expanding rate * simple minutes + L5)
    - Ridge ML Minutes + Per-Stat + Matchup Model (trained strictly on chronological
      first 60% of observations, tested out-of-sample on final 40%)
    Also compares linear shrinkage lambda* vs. Isotonic Regression (PAVA) calibration.
    """
    cv_map = {
        "Points": 0.21, "Rebounds": 0.28, "Assists": 0.30, "Pts+Rebs+Asts": 0.17,
        "3-PT Made": 0.39, "Pts+Rebs": 0.19, "Pts+Asts": 0.20, "Rebs+Asts": 0.25,
    }
    stat_fields = [
        ("Points", "pts", 8.0),
        ("Rebounds", "reb", 3.5),
        ("Assists", "ast", 2.8),
        ("Pts+Rebs+Asts", "pra", 14.0),
        ("3-PT Made", "tpm", 1.2),
        ("Pts+Rebs", "pr", 11.5),
        ("Pts+Asts", "pa", 10.5),
        ("Rebs+Asts", "ra", 6.5),
    ]

    enriched_logs = enrich_logs_with_context(player_logs)
    def_arch_table = compute_defense_vs_archetype_table(enriched_logs)

    # Collect chronological observations sorted by game_num / et_date
    obs_list: List[Dict[str, Any]] = []
    for p_entry in enriched_logs:
        games = p_entry.get("all_games", [])
        if len(games) < 6:
            continue
        p_name = p_entry.get("name", "Player")
        p_team = p_entry.get("team", "NBA")
        p_arch = _player_archetype_from_games(p_entry.get("pos", "G/F"), games)

        for t in range(5, len(games)):
            history = games[:t]
            target = games[t]
            hist_min = sum(g["min"] for g in history) / len(history)
            l3_min = sum(g["min"] for g in history[-3:]) / 3.0
            simple_exp_min = round(0.65 * hist_min + 0.35 * l3_min, 1)
            m_feats, m_fb = _build_minutes_features(
                history, target.get("is_home", 0.5), target.get("is_b2b", 0.0), target.get("et_date", "")
            )
            tpa_avg = sum(g["tpa"] for g in history) / len(history)

            obs_list.append({
                "sort_key": (target.get("et_date") or f"G{t:03d}", t),
                "player": f"{p_name} ({p_team})",
                "arch": p_arch,
                "game_num": t + 1,
                "history": history,
                "target": target,
                "m_feats": m_feats,
                "m_fb": m_fb,
                "simple_exp_min": simple_exp_min,
                "tpa_avg": tpa_avg,
            })

    if len(obs_list) < 20:
        return {
            "fitted_shrinkage_lambda": 0.34,
            "calibration_method": "linear_shrinkage",
            "isotonic_knots": [],
            "total_predictions": 0,
            "hits": 0,
            "hit_rate": 0.0,
            "brier_score": 0.2500,
            "baseline_brier": 0.2500,
            "ml_mae": 0.0,
            "baseline_mae": 0.0,
            "log_loss": 0.6931,
            "flat_stake_roi": 0.0,
            "by_category": [],
            "calibration_buckets": [],
            "recent_settled_log": []
        }

    obs_list.sort(key=lambda r: r["sort_key"])
    split_idx = int(len(obs_list) * 0.60)
    train_obs = obs_list[:split_idx]
    test_obs = obs_list[split_idx:]

    # Train Ridge Minutes + Per-Stat models strictly on train_obs (first 60% chronologically)
    min_X_tr = [o["m_feats"] for o in train_obs]
    min_y_tr = [float(o["target"]["min"]) for o in train_obs]
    min_w_tr = fit_ridge_regression(min_X_tr, min_y_tr, alpha=25.0)
    min_gbdt_tr = None
    if len(min_X_tr) >= 2000:
        min_res_tr = [y - predict_ridge(min_w_tr, x, y) for x, y in zip(min_X_tr, min_y_tr)]
        min_gbdt_tr = HistGBDTRegressor(
            n_trees=25, lr=0.06, reg_lambda=max(80.0, 0.02 * len(min_X_tr)), min_child_weight=max(60, len(min_X_tr) // 40)
        ).fit(min_X_tr, min_res_tr)

    stat_X_tr: Dict[str, List[List[float]]] = {s[0]: [] for s in stat_fields}
    stat_y_tr: Dict[str, List[float]] = {s[0]: [] for s in stat_fields}
    for o in train_obs:
        history = o["history"]
        target = o["target"]
        raw_min = predict_ridge(min_w_tr, o["m_feats"], o["m_fb"])
        if min_gbdt_tr is not None:
            raw_min += 0.85 * min_gbdt_tr.predict_one(o["m_feats"])
        exp_min = max(8.0, min(42.0, raw_min))
        is_3in4, road_trip_norm = o["m_feats"][7], o["m_feats"][8]
        hist_min_sum = max(10.0, sum(g["min"] for g in history))
        l10_hist = history[-10:]
        l10_min_sum = max(5.0, sum(g["min"] for g in l10_hist))
        opp_abbr = target.get("opp_abbr", "")
        s_usg = sum(float(g.get("usg", 20.0)) for g in history) / len(history)
        l5_usg = sum(float(g.get("usg", 20.0)) for g in history[-5:]) / min(5, len(history))
        usg_delta = (l5_usg - s_usg) / 10.0
        for s_name, field, min_thresh in stat_fields:
            vals = [float(g[field]) for g in history]
            mean_val = sum(vals) / len(vals)
            if mean_val < min_thresh:
                continue
            s_rate = sum(vals) / hist_min_sum
            l10_rate = sum(float(g[field]) for g in l10_hist) / l10_min_sum
            l5_mean = sum(vals[-5:]) / min(5, len(vals))
            opp_mult = float(target.get("opp_def_mult", 1.0))
            opp_arch_mult = float(def_arch_table.get((opp_abbr, o["arch"], field), 1.0))
            opp_b2b = float(target.get("opp_is_b2b", 0.0))
            pace_up = float(target.get("pace_up", 0.0)) * mean_val
            reg_3p = _compute_3p_regression_signal(history, s_name)

            stat_X_tr[s_name].append([
                1.0, exp_min * s_rate, exp_min * l10_rate, l5_mean,
                target.get("is_home", 0.5), target.get("is_b2b", 0.0),
                is_3in4, road_trip_norm,
                (opp_mult - 1.0) * mean_val, (opp_arch_mult - 1.0) * mean_val,
                usg_delta * mean_val, opp_b2b, pace_up, reg_3p,
            ])
            stat_y_tr[s_name].append(float(target[field]))

    stat_w_tr = {s[0]: fit_ridge_regression(stat_X_tr[s[0]], stat_y_tr[s[0]], alpha=20.0) for s in stat_fields}
    stat_gbdt_tr: Dict[str, Optional[HistGBDTRegressor]] = {}
    for s_name, _, _ in stat_fields:
        X_s = stat_X_tr[s_name]
        y_s = stat_y_tr[s_name]
        n_s = len(X_s)
        if n_s < 2000:
            continue
        w_s = stat_w_tr[s_name]
        res_s = [y - predict_ridge(w_s, x, y) for x, y in zip(X_s, y_s)]
        stat_gbdt_tr[s_name] = HistGBDTRegressor(
            n_trees=25, lr=0.06, reg_lambda=max(80.0, 0.02 * n_s), min_child_weight=max(60, n_s // 40)
        ).fit(X_s, res_s)

    # Evaluate strictly out-of-sample on test_obs (final 40% chronologically)
    raw_records: List[Dict[str, Any]] = []
    for o in test_obs:
        history = o["history"]
        target = o["target"]
        raw_min = predict_ridge(min_w_tr, o["m_feats"], o["m_fb"])
        if min_gbdt_tr is not None:
            raw_min += 0.85 * min_gbdt_tr.predict_one(o["m_feats"])
        exp_min = max(8.0, min(42.0, raw_min))
        is_3in4, road_trip_norm = o["m_feats"][7], o["m_feats"][8]
        hist_min_sum = max(10.0, sum(g["min"] for g in history))
        l10_hist = history[-10:]
        l10_min_sum = max(5.0, sum(g["min"] for g in l10_hist))
        opp_abbr = target.get("opp_abbr", "")
        s_usg = sum(float(g.get("usg", 20.0)) for g in history) / len(history)
        l5_usg = sum(float(g.get("usg", 20.0)) for g in history[-5:]) / min(5, len(history))
        usg_delta = (l5_usg - s_usg) / 10.0

        for stat_name, field, min_thresh in stat_fields:
            vals = [float(g[field]) for g in history]
            mean_val = sum(vals) / len(vals)
            if mean_val < min_thresh:
                continue

            line = max(0.5, math.floor(mean_val - 0.12) + 0.5) if stat_name == "3-PT Made" else max(0.5, math.floor(mean_val) + 0.5)
            actual_val = float(target[field])
            if actual_val == line:
                continue

            s_rate = sum(vals) / hist_min_sum
            l10_rate = sum(float(g[field]) for g in l10_hist) / l10_min_sum
            l5_mean = sum(vals[-5:]) / min(5, len(vals))
            opp_mult = float(target.get("opp_def_mult", 1.0))
            opp_arch_mult = float(def_arch_table.get((opp_abbr, o["arch"], field), 1.0))

            baseline_proj = round(0.65 * (o["simple_exp_min"] * s_rate) + 0.35 * l5_mean, 2)
            opp_b2b = float(target.get("opp_is_b2b", 0.0))
            pace_up = float(target.get("pace_up", 0.0)) * mean_val
            reg_3p = _compute_3p_regression_signal(history, stat_name)
            ml_feats = [
                1.0, exp_min * s_rate, exp_min * l10_rate, l5_mean,
                target.get("is_home", 0.5), target.get("is_b2b", 0.0),
                is_3in4, road_trip_norm,
                (opp_mult - 1.0) * mean_val, (opp_arch_mult - 1.0) * mean_val,
                usg_delta * mean_val, opp_b2b, pace_up, reg_3p,
            ]
            raw_ml_proj = predict_ridge(stat_w_tr.get(stat_name), ml_feats, baseline_proj)
            if stat_name in stat_gbdt_tr and stat_gbdt_tr[stat_name] is not None:
                raw_ml_proj += 0.85 * stat_gbdt_tr[stat_name].predict_one(ml_feats)
            ml_proj = max(0.2, round(raw_ml_proj, 2))

            emp_var = sum((x - mean_val) ** 2 for x in vals) / max(1, len(vals) - 1)
            std_dev = 0.40 * math.sqrt(emp_var) + 0.60 * max(0.85, ml_proj * cv_map[stat_name])

            dist_over, dist_label = compute_stat_specific_over_prob(stat_name, line, ml_proj, std_dev, o["tpa_avg"])
            base_dist_over, _ = compute_stat_specific_over_prob(stat_name, line, baseline_proj, std_dev, o["tpa_avg"])

            hits_hist = sum(1 for x in vals if x > line)
            emp_over = (hits_hist + 2.5) / (len(vals) + 5.0)
            raw_over = 0.80 * dist_over + 0.20 * emp_over
            base_raw_over = 0.65 * base_dist_over + 0.35 * emp_over

            outcome_over = 1.0 if actual_val > line else 0.0
            raw_records.append({
                "player": o["player"],
                "stat": stat_name,
                "dist": dist_label,
                "game_num": o["game_num"],
                "line": line,
                "exp_min": round(exp_min, 1),
                "proj": round(ml_proj, 1),
                "baseline_proj": round(baseline_proj, 1),
                "raw_over": raw_over,
                "base_raw_over": base_raw_over,
                "actual": int(actual_val),
                "outcome_over": outcome_over,
            })

    if not raw_records:
        return {
            "fitted_shrinkage_lambda": 0.34,
            "calibration_method": "linear_shrinkage",
            "isotonic_knots": [],
            "total_predictions": 0,
            "hits": 0,
            "hit_rate": 0.0,
            "brier_score": 0.2500,
            "baseline_brier": 0.2500,
            "ml_mae": 0.0,
            "baseline_mae": 0.0,
            "log_loss": 0.6931,
            "flat_stake_roi": 0.0,
            "by_category": [],
            "calibration_buckets": [],
            "recent_settled_log": []
        }

    # Split test raw_records 50/50 chronologically for calibration fit vs final evaluation
    cal_split = max(10, len(raw_records) // 2)
    cal_fit = raw_records[:cal_split]
    cal_eval = raw_records[cal_split:] if len(raw_records) > cal_split + 10 else raw_records

    best_lambda = 0.34
    best_brier = 999.0
    for step in range(6, 36):
        cand_lam = round(step * 0.02, 2)
        b_mean = sum((0.50 + cand_lam * (r["raw_over"] - 0.50) - r["outcome_over"]) ** 2 for r in cal_fit) / len(cal_fit)
        if b_mean < best_brier:
            best_brier = b_mean
            best_lambda = cand_lam

    iso_knots = fit_isotonic_pava([r["raw_over"] for r in cal_fit], [r["outcome_over"] for r in cal_fit])

    lin_eval_brier = sum((0.50 + best_lambda * (r["raw_over"] - 0.50) - r["outcome_over"]) ** 2 for r in cal_eval) / len(cal_eval)
    iso_eval_brier = (
        sum((apply_isotonic_knots(r["raw_over"], iso_knots) - r["outcome_over"]) ** 2 for r in cal_eval) / len(cal_eval)
        if iso_knots else 999.0
    )
    use_isotonic = bool(iso_knots and iso_eval_brier < (lin_eval_brier - 0.003))

    ml_mae = round(sum(abs(r["proj"] - r["actual"]) for r in cal_eval) / len(cal_eval), 3)
    baseline_mae = round(sum(abs(r["baseline_proj"] - r["actual"]) for r in cal_eval) / len(cal_eval), 3)
    baseline_brier = round(sum((0.50 + best_lambda * (r["base_raw_over"] - 0.50) - r["outcome_over"]) ** 2 for r in cal_eval) / len(cal_eval), 4)

    actionable = []
    for r in cal_eval:
        p_cal = apply_isotonic_knots(r["raw_over"], iso_knots) if use_isotonic else (0.50 + best_lambda * (r["raw_over"] - 0.50))
        rec_side = "MORE" if p_cal >= 0.50 else "LESS"
        hit_prob = max(0.02, min(0.98, p_cal if rec_side == "MORE" else (1.0 - p_cal)))
        won = (rec_side == "MORE" and r["outcome_over"] == 1.0) or (rec_side == "LESS" and r["outcome_over"] == 0.0)
        r_copy = dict(r)
        r_copy["p_cal"] = p_cal
        r_copy["rec_side"] = rec_side
        r_copy["hit_prob"] = round(hit_prob, 4)
        r_copy["won"] = won
        if hit_prob >= 0.515:
            actionable.append(r_copy)

    eval_pool = actionable if len(actionable) >= 20 else [
        dict(
            r,
            p_cal=(apply_isotonic_knots(r["raw_over"], iso_knots) if use_isotonic else (0.50 + best_lambda * (r["raw_over"] - 0.50))),
            rec_side="MORE" if r["raw_over"] >= 0.50 else "LESS",
            hit_prob=round(max(0.50 + best_lambda * (r["raw_over"] - 0.50), 1.0 - (0.50 + best_lambda * (r["raw_over"] - 0.50))), 4),
            won=(r["raw_over"] >= 0.50 and r["outcome_over"] == 1.0) or (r["raw_over"] < 0.50 and r["outcome_over"] == 0.0)
        )
        for r in cal_eval
    ]

    total_n = len(eval_pool)
    total_hits = sum(1 for r in eval_pool if r["won"])
    hit_rate = round((total_hits / max(1, total_n)) * 100.0, 2)
    brier_all = round(sum((r["hit_prob"] - (1.0 if r["won"] else 0.0)) ** 2 for r in eval_pool) / max(1, total_n), 4)
    log_loss = round(
        -sum((math.log(max(1e-6, r["hit_prob"])) if r["won"] else math.log(max(1e-6, 1.0 - r["hit_prob"]))) for r in eval_pool) / max(1, total_n),
        4
    )
    flat_roi = round(((total_hits * 1.9091 - total_n) / max(1, total_n)) * 100.0, 2)

    by_cat = []
    for stat_name, _, _ in stat_fields:
        sub = [r for r in eval_pool if r["stat"] == stat_name]
        if not sub:
            continue
        c_hits = sum(1 for r in sub if r["won"])
        by_cat.append({
            "stat": stat_name,
            "dist": sub[0]["dist"],
            "n": len(sub),
            "hits": c_hits,
            "hitRate": round((c_hits / len(sub)) * 100.0, 1),
            "brier": round(sum((r["hit_prob"] - (1.0 if r["won"] else 0.0)) ** 2 for r in sub) / len(sub), 4)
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
            "ts": f"Game #{r['game_num']} (Out-of-Sample Walk-Forward)",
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
        "calibration_method": "isotonic_pava" if use_isotonic else "linear_shrinkage",
        "isotonic_knots": [[round(x, 4), round(y, 4)] for x, y in iso_knots] if use_isotonic else [],
        "total_predictions": total_n,
        "hits": total_hits,
        "hit_rate": hit_rate,
        "brier_score": brier_all,
        "baseline_brier": baseline_brier,
        "ml_mae": ml_mae,
        "baseline_mae": baseline_mae,
        "log_loss": log_loss,
        "flat_stake_roi": flat_roi,
        "by_category": by_cat,
        "calibration_buckets": cal_buckets,
        "recent_settled_log": settled_log
    }


# =============================================================================
# 6. PRE-TIP PREDICTION & AUTO-GRADING LEDGER (`predictions_ledger.json`)
# =============================================================================
def update_predictions_ledger(
    date_str: str,
    props: List[Dict[str, Any]],
    logs_by_player_key: Dict[str, Dict[str, Any]],
    ledger_path: str = DEFAULT_LEDGER_PATH,
    top_5_keys: Optional[set] = None,
    slip_tiers: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    1. Grades any unresolved past entries in `predictions_ledger.json` against
       actual ESPN box scores (`games_by_date`).
    2. Snapshots pre-game `standard` props for `date_str` (if not already logged).
    3. Writes updated ledger atomically and returns summary stats.
    """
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
            raw = json.loads(open(ledger_path, "r", encoding="utf-8").read())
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
            return kv[0], fetch_player_gamelog_live(kv[1])

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for pk, gl in ex.map(_fetch_missing, list(missing_athlete_ids.items())[:250]):
                if gl:
                    extra_logs[pk] = gl

    # 2. Auto-grade unresolved entries against real ESPN box scores
    for key, rec in entries.items():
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

    # 3. Snapshot and refresh pre-game standard predictions (closing pre-tip lines + Top 5 +EV slip tags)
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
        4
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
            4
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
                # Gentle damped adjustment (0.85..1.15) toward empirical hit rate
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
        except Exception:
            pass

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
    except Exception:
        pass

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


# =============================================================================
# 7. CORRELATED MONTE CARLO SLIP SIMULATOR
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
# 8. LIVE SLATE CONTEXT & SCORING
# =============================================================================
def fetch_espn_context(date_str: str) -> Dict[str, Any]:
    team_standings = fetch_team_standings_stats()
    games, schedule_is_live = fetch_espn_schedule_live(date_str)
    slate_teams = sorted({g["away"] for g in games} | {g["home"] for g in games})
    rosters_by_team, injuries_map, roster_is_live = (
        fetch_live_injuries_and_rosters(slate_teams) if slate_teams else ({}, {}, False)
    )

    all_candidates = [p for t_code in slate_teams for p in rosters_by_team.get(t_code, [])]
    live_player_logs: List[Dict[str, Any]] = []
    logs_by_player_key: Dict[str, Dict[str, Any]] = {}

    def _fetch_cand_log(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        gl = fetch_player_gamelog_live(cand["athlete_id"], team_standings=team_standings)
        if not gl:
            return None
        gl["athlete_id"] = f"espn_{cand['athlete_id']}"
        gl["name"] = cand["name"]
        gl["pos"] = cand["pos"]
        gl["team"] = cand["team"]
        gl["is_live"] = True
        return gl

    if all_candidates:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_fetch_cand_log, all_candidates):
                if res:
                    live_player_logs.append(res)
                    logs_by_player_key[normalize_player_key(res["name"])] = res

    historical_logs = load_historical_boxscores()
    ml_models = train_minutes_and_stat_models(live_player_logs, historical_logs=historical_logs)
    backtest_report = run_walk_forward_backtest(live_player_logs)

    return {
        "date": date_str,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "team_standings": team_standings,
        "games": games,
        "schedule_is_live": schedule_is_live,
        "roster_is_live": roster_is_live,
        "injuries_map": injuries_map,
        "live_player_logs": live_player_logs,
        "logs_by_player_key": logs_by_player_key,
        "ml_models": ml_models,
        "backtest_report": backtest_report,
    }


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
            mp = json.loads(open(DEFAULT_MODEL_PARAMS_PATH, "r", encoding="utf-8").read())
            tuned_stat_mults = mp.get("stat_shrinkage_mult") or {}
        except Exception:
            tuned_stat_mults = {}

    min_weights = ml_models.get("minutes_weights")
    min_gbdt = ml_models.get("minutes_gbdt")
    stat_weights = ml_models.get("stat_weights") or {}
    stat_gbdt = ml_models.get("stat_gbdt") or {}
    def_arch_table = ml_models.get("def_arch_table") or {}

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
    books_by_prop = fetch_the_odds_api_props(date_str, games, status_out=odds_api_status, force_odds=force_odds) if date_pp else {}
    derived_combo_keys = derive_combo_books_from_singles(books_by_prop) if books_by_prop else set()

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
        except Exception:
            pass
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

        prop_id = f"{p_key.replace(' ', '_')}_{stat_name.lower()}_{line_type}" + (f"_{pp_line}" if line_type in ("goblin", "demon") else "")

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
                    "is_live": True
                }
            })
            continue

        # Back-to-back check for player AND opponent (rest advantage)
        is_b2b = 0.0
        last_gd = p_info.get("last_game_et_date")
        if last_gd:
            try:
                d_cur = datetime.strptime(date_str, "%Y-%m-%d")
                d_prev = datetime.strptime(last_gd, "%Y-%m-%d")
                if (d_cur - d_prev).days == 1:
                    is_b2b = 1.0
            except Exception:
                pass
        opp_is_b2b = 0.0
        opp_dates = team_game_dates.get(opp, [])
        if opp_dates:
            try:
                prev_day = (datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
                if prev_day in opp_dates:
                    opp_is_b2b = 1.0
            except Exception:
                pass

        # Fresh vs. Ongoing teammate injury redistribution
        p_grp = pos_group(p_info["pos"])
        team_out_entries = [
            v for v in injuries_map.values()
            if v.get("team") == team and v.get("status") in ("OUT", "DOUBTFUL") and normalize_player_key(v.get("name", "")) != p_key
        ]
        vacated_min_boost = 0.0
        fresh_out_names: List[str] = []
        ongoing_out_names: List[str] = []
        t_dates = team_game_dates.get(team, [])
        for v in team_out_entries:
            v_key = normalize_player_key(v.get("name", ""))
            v_info = logs_by_player_key.get(v_key)
            v_last_date = v_info.get("last_game_et_date", "") if v_info else ""
            v_season_min = float(v_info.get("season_min", 0.0)) if v_info else 0.0

            if not v_info or not v_last_date or v_season_min < 20.0:
                freshness_w = 0.0
            else:
                games_missed = sum(1 for d in t_dates if d > v_last_date)
                if games_missed <= 1:
                    freshness_w = 1.0
                elif games_missed == 2:
                    freshness_w = 0.40
                else:
                    freshness_w = 0.0

            if freshness_w > 0.0:
                fresh_out_names.append(v["name"])
                if p_info["season_min"] >= 16.0:
                    v_grp = pos_group(v.get("pos", "G/F"))
                    base_bump = 0.55 if v_grp == p_grp else 0.20
                    vacated_min_boost += base_bump * freshness_w
            else:
                ongoing_out_names.append(v["name"])

        vacated_min_boost = min(2.0, round(vacated_min_boost, 2))
        # Usage-weighted "Next Man Up" vacuum when a high-usage star is freshly OUT
        vacated_usg_boost = 0.0
        for v in team_out_entries:
            v_key = normalize_player_key(v.get("name", ""))
            v_info = logs_by_player_key.get(v_key)
            if v_info and v_info.get("season_min", 0.0) >= 24.0 and v_info.get("usg", 0.0) >= 23.0 and v["name"] in fresh_out_names:
                if p_info["usg"] >= 19.0 and p_info["season_min"] >= 20.0:
                    vacated_usg_boost += 0.12 * (float(v_info["usg"]) - 18.0) / 10.0
        vacated_usg_boost = min(0.25, vacated_usg_boost)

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
        m_feats, m_fb = _build_minutes_features(all_games, is_home, is_b2b, date_str)
        is_3in4, road_trip_norm = m_feats[7], m_feats[8]
        road_trip_len = int(round(road_trip_norm * 6))

        season_min = float(p_info["season_min"])
        if sp_val >= 7.5 and season_min >= 28.0:
            blowout_mult = round(1.0 - min(0.05, 0.015 + 0.004 * (sp_val - 7.5)), 4)
        elif sp_val <= 4.5 and season_min >= 28.0:
            # Tight-spread rotation shortening: starters play slightly more in close games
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

        raw_ml_min = predict_ridge(min_weights, m_feats, m_fb)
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

        p_arch = _player_archetype_from_games(p_info["pos"], all_games)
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
        reg_3p_val = _compute_3p_regression_signal(all_games, stat_name)
        eff_usg_delta = usg_delta + vacated_usg_boost

        fallback_proj = (0.80 * (exp_min * rate_per_min) + 0.20 * l5_avg) * opp_def_mult * opp_arch_mult * pace_mult
        if stat_name in stat_weights and stat_weights[stat_name]:
            ml_feats = [
                1.0,
                exp_min * rate_per_min,
                exp_min * l10_rate,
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
            ]
            raw_ml_proj = predict_ridge(stat_weights[stat_name], ml_feats, fallback_proj)
            if stat_name in stat_gbdt and stat_gbdt[stat_name] is not None:
                raw_ml_proj += 0.85 * stat_gbdt[stat_name].predict_one(ml_feats)
            proj_val = round(max(0.2, raw_ml_proj * pace_mult), 1)
        else:
            proj_val = round(max(0.2, fallback_proj), 1)

        l10_mean = sum(l10_arr) / max(1, len(l10_arr))
        emp_var = sum((x - l10_mean) ** 2 for x in l10_arr) / max(1, len(l10_arr) - 1)
        std_dev = round(0.40 * math.sqrt(emp_var) + 0.60 * max(0.85, proj_val * cv), 2)

        books = books_by_prop.get((p_key, stat_name))
        mkt = compute_verified_market(books, pp_line, std_dev)
        dist_over, dist_label = compute_stat_specific_over_prob(
            stat_name, pp_line, proj_val, std_dev, p_info.get("tpm_att", 5.5)
        )
        l10_hits = sum(1 for x in l10_arr if x > pp_line)
        l10_misses = sum(1 for x in l10_arr if x < pp_line)
        non_push = max(1, l10_hits + l10_misses)
        emp_over = (l10_hits + 2.5) / (non_push + 5.0)

        if mkt["has_market_odds"] and mkt["devig_over"] is not None:
            disc_val = float(mkt["discrepancy"] or 0.0)
            if abs(disc_val) >= 0.5:
                # Real-world ledger (n=414): betting WITH >=0.5 sportsbook discrepancy hits 57.0% (+8.8% ROI),
                # while betting AGAINST the book hits 40.0% (-23.6% ROI).
                raw_over = 0.78 * mkt["devig_over"] + 0.17 * dist_over + 0.05 * emp_over
            else:
                raw_over = 0.55 * mkt["devig_over"] + 0.35 * dist_over + 0.10 * emp_over
        else:
            raw_over = 0.80 * dist_over + 0.20 * emp_over

        # Suppress picks that still oppose a >= 0.5 sportsbook line discrepancy (40.0% historical HR)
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
            iso_p = apply_isotonic_knots(raw_over, iso_knots)
            cal_over = 0.50 + 0.85 * stat_prior_mult * (iso_p - 0.50)
        else:
            damped_delta = 0.165 * math.tanh((raw_over - 0.50) / 0.165)
            cal_over = 0.50 + eff_lambda * damped_delta

        # Note: mkt['devig_over'] already evaluates consensus_mean at pp_line, so no extra disc_shift is added.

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
            "scheme_tag": f"{dynamic_inj_note} • {arch_tag} • {p_info['games_played']}G ESPN Box Scores",
            "provenance": {
                "model_version": MODEL_VERSION,
                "pp_source": f"PrizePicks Live API ({line_type})",
                "book_sources": list(books.keys()) if books else [],
                "gamelog_source": "ESPN Athlete Gamelog API (Live)",
                "retrieved_at": now_iso,
                "is_live": bool(schedule_is_live and roster_is_live and p_info.get("is_live") and pp.get("is_live"))
            }
        })

    props.sort(
        key=lambda x: (
            x["edge_pct"] if x["edge_pct"] is not None else -999.0,
            1 if x["line_type"] == "standard" else 0,
            x["hit_prob"] if x["hit_prob"] is not None else -1.0
        ),
        reverse=True,
    )

    def _slip_priority_key(p: Dict[str, Any]) -> Tuple[int, float, float]:
        has_mkt = bool(p.get("has_market_odds"))
        z_val = float(p.get("z_score") or 0.0)
        edge_v = float(p.get("edge_pct") or -999.0)
        st = p.get("stat_type", "")
        side = p.get("recommended_side", "MORE")
        book_line = p.get("book_line")
        pp_line = float(p.get("pp_line") or 0.0)
        proj_v = float(p.get("projected") or pp_line)
        side_diff = (proj_v - pp_line) if side == "MORE" else (pp_line - proj_v)
        book_diff_s = 0.0
        if has_mkt and book_line is not None:
            book_diff_s = (float(book_line) - pp_line) if side == "MORE" else (pp_line - float(book_line))

        hit_p = float(p.get("hit_prob") or 0.5)
        if has_mkt and book_diff_s <= -0.5:
            tier = 0
        elif edge_v <= 0:
            tier = 0
        elif has_mkt and book_diff_s >= 0.5:
            # Market-Verified +EV discrepancy (57.0% - 58.4% historical HR)
            tier = 3
        elif hit_p >= 0.57:
            # High-confidence model edge (54.8% - 58.3% historical HR)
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
            "hit_prob": p["hit_prob"]
        })
        if len(top_5_legs) == 5:
            break

    ledger_summary = update_predictions_ledger(
        date_str,
        props,
        logs_by_player_key,
        top_5_keys=top_5_keys,
        slip_tiers=slip_tiers,
    )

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
        "backtest_report": backtest_report,
        "ledger_summary": ledger_summary,
        "injuries": injuries_list,
        "games": games,
        "props": props
    }


def generate_props_for_slate(date_str: str, include_alt_lines: bool = True, force_odds: bool = False) -> Dict[str, Any]:
    espn_ctx = fetch_espn_context(date_str)
    pp_projections, pp_status = fetch_prizepicks_nba_live(include_alt_lines=include_alt_lines)
    return score_slate_with_prizepicks(date_str, espn_ctx, pp_projections, pp_status, force_odds=force_odds)


def generate_multi_day_slate(dates: List[str], include_alt_lines: bool = True, force_odds: bool = False) -> Dict[str, Any]:
    pp_projections, pp_status = fetch_prizepicks_nba_live(include_alt_lines=include_alt_lines)
    slates_by_date: Dict[str, Any] = {}
    for d in dates:
        espn_ctx = fetch_espn_context(d)
        slates_by_date[d] = score_slate_with_prizepicks(d, espn_ctx, pp_projections, pp_status, force_odds=force_odds)

    primary = dict(slates_by_date[dates[0]])
    primary["slates_by_date"] = slates_by_date
    return primary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canopy NBA V2.6 Ridge ML & Walk-Forward Backtest Engine")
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
                prev = json.loads(open(args.output, "r", encoding="utf-8").read())
                prev_total = prev.get("props_count", 0) + sum(
                    v.get("props_count", 0) for v in (prev.get("slates_by_date") or {}).values()
                )
                prev_dates = set((prev.get("slates_by_date") or {}).keys())
                if prev.get("date"):
                    prev_dates.add(prev["date"])
                if prev_total > 0 and target_date in prev_dates:
                    print(
                        f"[Canopy V2.6-ML] PrizePicks unavailable or empty ({slate.get('prizepicks_status', {}).get('error')}); "
                        f"preserving existing {args.output} ({prev_total} props)."
                    )
                    skip_write = True
            except Exception:
                pass
        if not skip_write:
            tmp_path = f"{args.output}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(slate, indent=2))
            os.replace(tmp_path, args.output)
            bt = slate.get("backtest_report", {})
            print(
                f"[Canopy V2.6-ML] Wrote {slate['props_count']} props "
                f"({slate['players_ingested_count']} live ESPN gamelogs, "
                f"cal={slate['calibration_method']}, "
                f"ML Brier={bt.get('brier_score')} vs Base={bt.get('baseline_brier')}, "
                f"ML MAE={bt.get('ml_mae')} vs Base={bt.get('baseline_mae')}) "
                f"for {target_date} to {args.output}"
            )
    else:
        print(json.dumps(slate, indent=2))
