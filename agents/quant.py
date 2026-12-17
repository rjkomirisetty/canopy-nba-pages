"""
Quant Agent — Pure-Python Ridge + HistGBDT Models, Isotonic PAVA Calibration,
Archetype Defense, NBA Tracking Priors, Walk-Forward Backtest & Correlated MC Simulator.
"""

import gzip
import json
import math
import os
import random
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from agents.common import (
    ARCHETYPE_NAMES,
    DEFAULT_HIST_BOXSCORES_PATH,
    DEFAULT_TRACKING_PRIORS_PATH,
    DEFAULT_TRACKING_STATS_PATH,
    normal_cdf,
)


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
    (opp_abbr, archetype_id, stat_field) -> mult in [0.80, 1.20].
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
        prior_w = 60.0 if k[2] in ("pts", "pra", "pr", "pa") else 22.0
        mult = (s_act + prior_w) / (s_exp + prior_w)
        table[k] = round(max(0.80, min(1.20, mult)), 4)
    return table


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
    blocks: List[List[float]] = []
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


def compute_stat_specific_over_prob(
    stat_type: str,
    line: float,
    projected: float,
    std_dev: float,
    tpm_att: float = 6.0,
) -> Tuple[float, str]:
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


def _compute_schedule_density(history: List[Dict[str, Any]], target_date_str: str, is_home: float) -> Tuple[float, float]:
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
        except Exception as _exc:
            if os.environ.get("CANOPY_DEBUG"):
                print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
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


def load_nba_tracking_data(
    stats_path: str = DEFAULT_TRACKING_STATS_PATH,
    priors_path: str = DEFAULT_TRACKING_PRIORS_PATH,
) -> Dict[str, Any]:
    """
    Loads both:
    1. Live NBA.com Second Spectrum tracking (`tracking_stats.json.gz`)
    2. 2025-26 Game Pulse spatial/shot-quality priors (`tracking_priors.json.gz`)
    """
    live_players: Dict[str, Dict[str, Any]] = {}
    spatial_players: Dict[str, Dict[str, Any]] = {}
    spatial_teams: Dict[str, Dict[str, Any]] = {}

    if os.path.isfile(stats_path):
        try:
            with gzip.open(stats_path, "rt", encoding="utf-8") as f:
                raw = json.loads(f.read())
            live_players = raw.get("players") or {}
        except Exception:
            live_players = {}

    if os.path.isfile(priors_path):
        try:
            with gzip.open(priors_path, "rt", encoding="utf-8") as f:
                raw = json.loads(f.read())
            spatial_players = raw.get("players") or {}
            spatial_teams = raw.get("teams") or {}
        except Exception:
            spatial_players = {}
            spatial_teams = {}

    return {
        "live_players": live_players,
        "spatial_players": spatial_players,
        "spatial_teams": spatial_teams,
    }


def compute_tracking_adjustment(
    stat_name: str,
    season_avg: float,
    p_tracking: Optional[Dict[str, Any]],
    p_spatial: Optional[Dict[str, Any]],
    opp_spatial: Optional[Dict[str, Any]],
) -> Tuple[float, List[str], Dict[str, Any]]:
    """
    Computes a bounded multiplicative projection adjustment [0.955, 1.045] from:
      - Live NBA.com Second Spectrum tracking (potential assists, rebound chances,
        drives, touches, catch-and-shoot vs pull-up 3s)
      - 2025-26 Game Pulse spatial priors (shot quality over-expected, open-shot
        share vs opponent open-shot allowance & nearest defender distance)
    """
    adj = 1.0
    notes: List[str] = []
    profile: Dict[str, Any] = {}

    if p_tracking:
        pot_ast = float(p_tracking.get("potential_ast") or 0.0)
        reb_ch = float(p_tracking.get("reb_chances") or 0.0)
        touches = float(p_tracking.get("touches") or 0.0)
        drives = float(p_tracking.get("drives") or 0.0)
        cs_fg3a = float(p_tracking.get("cs_fg3a") or 0.0)
        pu_fg3a = float(p_tracking.get("pu_fg3a") or 0.0)

        if touches > 0:
            profile["touches"] = round(touches, 1)
        if pot_ast > 0:
            profile["potential_ast"] = round(pot_ast, 1)
        if reb_ch > 0:
            profile["reb_chances"] = round(reb_ch, 1)
        if drives > 0:
            profile["drives"] = round(drives, 1)

        if stat_name in ("Assists", "Pts+Asts", "Rebs+Asts", "Pts+Rebs+Asts") and pot_ast >= 3.0 and season_avg >= 2.0:
            exp_ast = 0.53 * pot_ast
            if stat_name == "Assists":
                gap_ratio = max(-0.08, min(0.08, (exp_ast - season_avg) / max(3.0, season_avg)))
                w = 0.35
            else:
                gap_ratio = max(-0.04, min(0.04, (exp_ast - season_avg * 0.25) / max(8.0, season_avg)))
                w = 0.20
            adj *= (1.0 + w * gap_ratio)
            notes.append(f"PotAST {pot_ast:.1f}")

        if stat_name in ("Rebounds", "Pts+Rebs", "Rebs+Asts", "Pts+Rebs+Asts") and reb_ch >= 4.0 and season_avg >= 2.5:
            exp_reb = 0.56 * reb_ch
            if stat_name == "Rebounds":
                gap_ratio = max(-0.08, min(0.08, (exp_reb - season_avg) / max(3.5, season_avg)))
                w = 0.32
            else:
                gap_ratio = max(-0.04, min(0.04, (exp_reb - season_avg * 0.30) / max(8.0, season_avg)))
                w = 0.18
            adj *= (1.0 + w * gap_ratio)
            notes.append(f"RebCh {reb_ch:.1f}")

        if stat_name in ("Points", "Pts+Rebs", "Pts+Asts", "Pts+Rebs+Asts") and drives >= 6.0:
            drive_fta = float(p_tracking.get("drive_fta") or 0.0)
            if drive_fta >= 2.0:
                adj *= 1.008
            notes.append(f"Drives {drives:.1f}")

        if stat_name == "3-PT Made" and (cs_fg3a + pu_fg3a) >= 2.5:
            cs_share = cs_fg3a / max(0.5, cs_fg3a + pu_fg3a)
            profile["catch_shoot_3_share"] = round(cs_share, 3)
            adj *= (1.0 + 0.018 * (cs_share - 0.55))
            notes.append(f"C&S3 {int(round(cs_share * 100))}%")

    if p_spatial:
        sq_oe = p_spatial.get("shot_quality_oe")
        open_sh = p_spatial.get("open_shot_share")
        def_dist = p_spatial.get("avg_defender_dist_ft")
        if def_dist is not None:
            profile["avg_defender_dist_ft"] = def_dist
        if open_sh is not None:
            profile["open_shot_share"] = open_sh
        if sq_oe is not None:
            profile["shot_quality_oe"] = sq_oe

        if stat_name in ("Points", "3-PT Made", "Pts+Rebs", "Pts+Asts", "Pts+Rebs+Asts"):
            if sq_oe is not None and abs(float(sq_oe)) >= 0.02:
                adj *= (1.0 - max(-0.015, min(0.015, 0.22 * float(sq_oe))))
            if opp_spatial and opp_spatial.get("opp_open_shot_allowed_share") is not None:
                opp_open = float(opp_spatial["opp_open_shot_allowed_share"])
                p_open = float(open_sh) if open_sh is not None else 0.30
                open_edge = (opp_open - 0.30) * (0.6 + p_open)
                adj *= (1.0 + max(-0.018, min(0.018, 0.20 * open_edge)))
                notes.append(f"OppOpen {int(round(opp_open * 100))}%")
            elif def_dist is not None:
                notes.append(f"DefDist {def_dist:.1f}ft")

    adj = round(max(0.955, min(1.045, adj)), 4)
    return adj, notes, profile


def _compute_opp_player_delta(
    history: List[Dict[str, Any]],
    opp_abbr: str,
    field: str,
    mean_val: float,
) -> float:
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
    if not history:
        return s_rate, 0.0, 0.0, 0.5

    stat_w_sum = 0.0
    min_w_sum = 0.0
    decay = 0.85
    w = 1.0
    for g in reversed(history[-15:]):
        g_min = max(1.0, float(g.get("min", 0.0)))
        g_val = float(g.get(field, 0.0))
        stat_w_sum += w * g_val
        min_w_sum += w * g_min
        w *= decay
    ewma_rate = (stat_w_sum / min_w_sum) if min_w_sum > 0 else s_rate

    s_usg = sum(float(g.get("usg", 20.0)) for g in history) / len(history)
    l5_usg = sum(float(g.get("usg", 20.0)) for g in history[-5:]) / min(5, len(history))
    usg_delta = (l5_usg - s_usg) / 10.0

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

    days_rest_norm = 0.5
    last_date = history[-1].get("et_date", "")
    if target_date_str and last_date:
        try:
            d_cur = datetime.strptime(target_date_str, "%Y-%m-%d")
            d_prev = datetime.strptime(last_date, "%Y-%m-%d")
            diff = max(1, (d_cur - d_prev).days)
            days_rest_norm = min(4.0, float(diff)) / 4.0
        except Exception as _exc:
            if os.environ.get("CANOPY_DEBUG"):
                print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
    return ewma_rate, usg_delta, home_away_delta, days_rest_norm


def enrich_logs_with_context(logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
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
                except Exception as _exc:
                    if os.environ.get("CANOPY_DEBUG"):
                        print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
            gc["opp_is_b2b"] = opp_b2b
            gc["pace_up"] = paces.get(opp, 1.0) - paces.get(tm, 1.0)
            new_games.append(gc)
        pc = dict(p)
        pc["all_games"] = new_games
        out.append(pc)
    return out


def _compute_3p_regression_signal(history: List[Dict[str, Any]], stat_name: str) -> float:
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

    logs_by_season: Dict[Any, List[Dict[str, Any]]] = {}
    for p_entry in all_training_logs:
        logs_by_season.setdefault(p_entry.get("season", 2026), []).append(p_entry)
    def_arch_by_season: Dict[Any, Dict[Tuple[str, int, str], float]] = {
        s_key: compute_defense_vs_archetype_table(s_logs)
        for s_key, s_logs in logs_by_season.items()
    }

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
                ewma_rate, _, ha_delta, rest_norm = _compute_advanced_stat_signals(
                    history, field, is_h, t_date, mean_val, s_rate
                )
                opp_p_delta = _compute_opp_player_delta(history, opp_abbr, field, mean_val)

                s_feats = [
                    1.0,
                    exp_min * s_rate,
                    exp_min * l10_rate,
                    exp_min * ewma_rate,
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
                    ha_delta,
                    rest_norm,
                    opp_p_delta,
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
            n_trees=35, lr=0.055, reg_lambda=max(80.0, 0.02 * n_s), min_child_weight=max(60, n_s // 40)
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
            "recent_settled_log": [],
        }

    obs_list.sort(key=lambda r: r["sort_key"])
    split_idx = int(len(obs_list) * 0.60)
    train_obs = obs_list[:split_idx]
    test_obs = obs_list[split_idx:]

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
            ewma_rate, _, ha_delta, rest_norm = _compute_advanced_stat_signals(
                history, field, target.get("is_home", 0.5), target.get("et_date", ""), mean_val, s_rate
            )
            opp_p_delta = _compute_opp_player_delta(history, opp_abbr, field, mean_val)

            stat_X_tr[s_name].append([
                1.0, exp_min * s_rate, exp_min * l10_rate, exp_min * ewma_rate, l5_mean,
                target.get("is_home", 0.5), target.get("is_b2b", 0.0),
                is_3in4, road_trip_norm,
                (opp_mult - 1.0) * mean_val, (opp_arch_mult - 1.0) * mean_val,
                usg_delta * mean_val, opp_b2b, pace_up, reg_3p,
                ha_delta, rest_norm, opp_p_delta,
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
            n_trees=35, lr=0.055, reg_lambda=max(80.0, 0.02 * n_s), min_child_weight=max(60, n_s // 40)
        ).fit(X_s, res_s)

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
            ewma_rate, _, ha_delta, rest_norm = _compute_advanced_stat_signals(
                history, field, target.get("is_home", 0.5), target.get("et_date", ""), mean_val, s_rate
            )
            opp_p_delta = _compute_opp_player_delta(history, opp_abbr, field, mean_val)
            ml_feats = [
                1.0, exp_min * s_rate, exp_min * l10_rate, exp_min * ewma_rate, l5_mean,
                target.get("is_home", 0.5), target.get("is_b2b", 0.0),
                is_3in4, road_trip_norm,
                (opp_mult - 1.0) * mean_val, (opp_arch_mult - 1.0) * mean_val,
                usg_delta * mean_val, opp_b2b, pace_up, reg_3p,
                ha_delta, rest_norm, opp_p_delta,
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
            "recent_settled_log": [],
        }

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
    use_isotonic = bool(iso_knots and iso_eval_brier < (lin_eval_brier - (0.0005 if len(cal_eval) >= 500 else 0.003)))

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
            won=(r["raw_over"] >= 0.50 and r["outcome_over"] == 1.0) or (r["raw_over"] < 0.50 and r["outcome_over"] == 0.0),
        )
        for r in cal_eval
    ]

    total_n = len(eval_pool)
    total_hits = sum(1 for r in eval_pool if r["won"])
    hit_rate = round((total_hits / max(1, total_n)) * 100.0, 2)
    brier_all = round(sum((r["hit_prob"] - (1.0 if r["won"] else 0.0)) ** 2 for r in eval_pool) / max(1, total_n), 4)
    log_loss = round(
        -sum((math.log(max(1e-6, r["hit_prob"])) if r["won"] else math.log(max(1e-6, 1.0 - r["hit_prob"]))) for r in eval_pool) / max(1, total_n),
        4,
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
            "brier": round(sum((r["hit_prob"] - (1.0 if r["won"] else 0.0)) ** 2 for r in sub) / len(sub), 4),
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
            "diff": round(act_rate - pred_avg, 1),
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
            "result": "HIT" if r["won"] else "MISS",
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
        "recent_settled_log": settled_log,
    }


def simulate_correlated_slip_mc(
    legs: List[Dict[str, Any]],
    payouts: Dict[int, float],
    n_sims: int = 10000,
) -> Dict[str, Any]:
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
        "expected_roi": round((expected_return - 1.0) * 100.0, 2),
    }


def _tool_run_quant_backtest(max_players: int = 120) -> Dict[str, Any]:
    hist = load_historical_boxscores()
    if not hist:
        return {"error": "historical_boxscores.json.gz not found or empty"}
    subset = hist[:max(20, int(max_players))]
    res = run_walk_forward_backtest(subset)
    return {
        "player_seasons_evaluated": len(subset),
        "calibration_method": res.get("calibration_method"),
        "fitted_shrinkage_lambda": res.get("fitted_shrinkage_lambda"),
        "total_predictions": res.get("total_predictions"),
        "hit_rate": res.get("hit_rate"),
        "brier_score": res.get("brier_score"),
        "baseline_brier": res.get("baseline_brier"),
        "ml_mae": res.get("ml_mae"),
        "baseline_mae": res.get("baseline_mae"),
        "flat_stake_roi": res.get("flat_stake_roi"),
        "by_category": res.get("by_category"),
    }


def _tool_simulate_slip(
    legs: List[Dict[str, Any]],
    payouts: Optional[Dict[str, float]] = None,
    n_sims: int = 10000,
) -> Dict[str, Any]:
    parsed_payouts: Dict[int, float] = {5: 10.0, 4: 2.0, 3: 0.4}
    if isinstance(payouts, dict):
        parsed_payouts = {int(k): float(v) for k, v in payouts.items()}
    return simulate_correlated_slip_mc(legs, parsed_payouts, n_sims=int(n_sims))


AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "run_quant_backtest",
        "description": "Run chronological walk-forward backtest on historical NBA box scores and return Brier, MAE, hit rate, and ROI.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "max_players": {
                    "type": "INTEGER",
                    "description": "Number of player-seasons to include in the fast backtest (default 120).",
                }
            },
        },
        "fn": _tool_run_quant_backtest,
    },
    {
        "name": "simulate_slip",
        "description": "Run correlated Monte Carlo simulation for a multi-leg PrizePicks slip.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "legs": {
                    "type": "ARRAY",
                    "description": "List of leg objects with matchup, team, stat_type, side, hit_prob.",
                    "items": {"type": "OBJECT"},
                },
                "n_sims": {
                    "type": "INTEGER",
                    "description": "Number of Monte Carlo draws (default 10000).",
                },
            },
            "required": ["legs"],
        },
        "fn": _tool_simulate_slip,
    },
]
