"""
Shared constants, normalization helpers, resilient HTTP client, and core odds math
used across all Canopy NBA agents (pure Python stdlib).
"""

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

MODEL_VERSION = "Canopy-Argon-v2.7-ML"
ET_ZONE = ZoneInfo("America/New_York")

# Repo root (parent of agents/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LEDGER_PATH = os.path.join(BASE_DIR, "predictions_ledger.json")
DEFAULT_ODDS_CACHE_PATH = os.path.join(BASE_DIR, "odds_cache.json")
DEFAULT_MODEL_PARAMS_PATH = os.path.join(BASE_DIR, "model_params.json")
DEFAULT_HIST_BOXSCORES_PATH = os.path.join(BASE_DIR, "historical_boxscores.json.gz")
DEFAULT_TRACKING_STATS_PATH = os.path.join(BASE_DIR, "tracking_stats.json.gz")
DEFAULT_TRACKING_PRIORS_PATH = os.path.join(BASE_DIR, "tracking_priors.json.gz")
ODDS_CACHE_TTL_SECONDS = 14400  # 4h on healthy quota (8h when <150 credits)

CANONICAL_TEAM_MAP = {
    "GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA",
    "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX", "BRK": "BKN", "CHO": "CHA",
}

ESPN_SLUG_MAP = {
    "GS": "gs", "NO": "no", "NY": "ny", "SA": "sa", "UTAH": "utah", "WSH": "wsh",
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

ARCHETYPE_NAMES = [
    "Offensive Engine",     # 0: High-usage creator (scorer + passer)
    "Volume 3PT Scorer",    # 1: High-usage perimeter shooter
    "Slasher / Creator",    # 2: Rim/mid-range scorer
    "3-and-D Spacer",       # 3: Low-usage perimeter floor spacer
    "Stretch / Play Big",   # 4: Floor-spacing or playmaking big
    "Interior Anchor",      # 5: Rim-running / rebounding big
    "Glue / Role Player",   # 6: Balanced low-usage rotation
]

COMBO_COMPONENT_MAP: Dict[str, Tuple[str, ...]] = {
    "Pts+Rebs+Asts": ("Points", "Rebounds", "Assists"),
    "Pts+Rebs": ("Points", "Rebounds"),
    "Pts+Asts": ("Points", "Assists"),
    "Rebs+Asts": ("Rebounds", "Assists"),
}

SHARP_BOOK_WEIGHTS: Dict[str, float] = {
    "pinnacle": 2.5,
    "fanduel": 1.6,
    "draftkings": 1.5,
    "betmgm": 1.2,
    "caesars": 1.2,
    "william hill (us)": 1.2,
    "espnbet": 1.1,
    "espn bet": 1.1,
    "fanatics": 1.1,
    "betrivers": 1.0,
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
    "generativelanguage.googleapis.com": 4.00,  # Respect Gemini free-tier 15 RPM cap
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
