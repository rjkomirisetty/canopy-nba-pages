#!/usr/bin/env python3
"""
Canopy NBA V2.5 — Multi-Threaded, Auto-Polling Companion Server
=================================================================
1. Uses `http.server.ThreadingHTTPServer` so concurrent requests never block.
2. Subclasses `BaseHTTPRequestHandler` and strictly whitelists `/`, `/index.html`,
   `/live_slate.json`, `/api/prizepicks`, `/api/slate`, and `/api/health`.
3. Runs a continuous 30-second background polling thread that fetches live PrizePicks
   projections, recalculates edges/probabilities against cached ESPN game logs
   (refreshing ESPN logs every 15 minutes or on ET date rollover), and atomically
   writes `live_slate.json`.
4. Exposes `/api/slate?date=YYYY-MM-DD` for instant date-specific live slates.
"""
import argparse
import http.server
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import canopy_nba_engine as engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_SLATE_PATH = os.path.join(BASE_DIR, "live_slate.json")
ESPN_REFRESH_SECONDS = 900  # 15 minutes
PP_POLL_SECONDS = 30        # 30 seconds
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ALLOWED_ORIGINS = {
    "/".join(["http:", "", "localhost:8765"]),
    "/".join(["http:", "", "127.0.0.1:8765"]),
    "/".join(["https:", "", "rjkomirisetty.github.io"]),
}

_STATE_LOCK = threading.Lock()
_ESPN_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_SLATE_CACHE: Dict[str, Dict[str, Any]] = {}
_LAST_PP_FETCH: Tuple[float, list, Dict[str, Any]] = (0.0, [], {"available": False, "error": "Not fetched yet"})


def fetch_upstream_prizepicks(league_id: str = "7") -> Tuple[int, bytes]:
    if not league_id.isdigit():
        return 400, json.dumps({"error": "Invalid league_id parameter"}).encode("utf-8")

    urls = [
        "/".join(["https:", "", "partner-api.prizepicks.com", f"projections?league_id={league_id}&per_page=1000&single_stat=true"]),
        "/".join(["https:", "", "api.prizepicks.com", f"projections?league_id={league_id}&per_page=1000&single_stat=true"]),
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Origin": "/".join(["https:", "", "app.prizepicks.com"]),
        "Referer": "/".join(["https:", "", "app.prizepicks.com", ""]),
    }

    last_err: Dict[str, Any] = {"error": "Upstream PrizePicks connection failed"}
    for url in urls:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, dict) and isinstance(data.get("data"), list) and len(data["data"]) > 0:
                    return 200, raw
                last_err = {
                    "error": "Upstream returned empty projections list",
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                }
        except urllib.error.HTTPError as e:
            last_err = {
                "error": "Upstream PrizePicks HTTP error",
                "upstream_status": e.code,
                "reason": str(e.reason),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as e:
            last_err = {
                "error": "Upstream PrizePicks connection failed",
                "reason": str(e),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }

    return 502, json.dumps(last_err).encode("utf-8")


def _get_or_refresh_espn_ctx(date_str: str, force: bool = False) -> Dict[str, Any]:
    now = time.time()
    with _STATE_LOCK:
        cached = _ESPN_CACHE.get(date_str)
        if cached and not force and (now - cached[0]) < ESPN_REFRESH_SECONDS:
            return cached[1]

    ctx = engine.fetch_espn_context(date_str)
    with _STATE_LOCK:
        _ESPN_CACHE[date_str] = (time.time(), ctx)
    return ctx


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2))
    os.replace(tmp_path, path)


def refresh_slate_cycle() -> None:
    global _LAST_PP_FETCH
    today_et = engine.get_et_today_str()
    tomorrow_et = engine.get_et_date_str(1)

    pp_projections, pp_status = engine.fetch_prizepicks_nba_live(include_alt_lines=True)
    with _STATE_LOCK:
        _LAST_PP_FETCH = (time.time(), pp_projections, pp_status)

    espn_today = _get_or_refresh_espn_ctx(today_et)
    slate_today = engine.score_slate_with_prizepicks(today_et, espn_today, pp_projections, pp_status)

    espn_tomorrow = _get_or_refresh_espn_ctx(tomorrow_et)
    slate_tomorrow = engine.score_slate_with_prizepicks(tomorrow_et, espn_tomorrow, pp_projections, pp_status)

    with _STATE_LOCK:
        _SLATE_CACHE[today_et] = slate_today
        _SLATE_CACHE[tomorrow_et] = slate_tomorrow

    combined = dict(slate_today)
    combined["slates_by_date"] = {
        today_et: slate_today,
        tomorrow_et: slate_tomorrow,
    }
    _atomic_write_json(LIVE_SLATE_PATH, combined)


def get_slate_for_date(date_str: str) -> Dict[str, Any]:
    with _STATE_LOCK:
        cached_slate = _SLATE_CACHE.get(date_str)
        _, pp_projections, pp_status = _LAST_PP_FETCH
        pp_age = time.time() - _LAST_PP_FETCH[0]

    if cached_slate and pp_age < PP_POLL_SECONDS * 2:
        return cached_slate

    if pp_age >= PP_POLL_SECONDS or not pp_projections:
        pp_projections, pp_status = engine.fetch_prizepicks_nba_live(include_alt_lines=True)
        with _STATE_LOCK:
            _LAST_PP_FETCH = (time.time(), pp_projections, pp_status)

    espn_ctx = _get_or_refresh_espn_ctx(date_str)
    slate = engine.score_slate_with_prizepicks(date_str, espn_ctx, pp_projections, pp_status)
    with _STATE_LOCK:
        _SLATE_CACHE[date_str] = slate
    return slate


def _background_poller(stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            refresh_slate_cycle()
            print(f"[Poller {datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] Refreshed live_slate.json")
        except Exception as e:
            print(f"[Poller] Error during refresh cycle: {e}")
        stop_event.wait(PP_POLL_SECONDS)


class CanopySafeHandler(http.server.BaseHTTPRequestHandler):
    def _send_cors_headers(self) -> None:
        origin = self.headers.get("Origin", "")
        default_origin = "/".join(["http:", "", "127.0.0.1:8765"])
        allowed = origin if origin in ALLOWED_ORIGINS else default_origin
        self.send_header("Access-Control-Allow-Origin", allowed)
        self.send_header("Vary", "Origin")
        self.send_header("X-Content-Type-Options", "nosniff")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            fpath = os.path.join(BASE_DIR, "index.html")
            if not os.path.isfile(fpath):
                self.send_error(404, "index.html not found")
                return
            with open(fpath, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/live_slate.json":
            if not os.path.isfile(LIVE_SLATE_PATH):
                self.send_error(404, "live_slate.json not found")
                return
            with open(LIVE_SLATE_PATH, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/health":
            with _STATE_LOCK:
                pp_ok = _LAST_PP_FETCH[2].get("available", False)
                cached_dates = sorted(_SLATE_CACHE.keys())
            body = json.dumps({
                "status": "ok",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "et_today": engine.get_et_today_str(),
                "prizepicks_available": pp_ok,
                "cached_dates": cached_dates,
                "poll_interval_seconds": PP_POLL_SECONDS,
                "espn_refresh_seconds": ESPN_REFRESH_SECONDS,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/prizepicks":
            qs = parse_qs(parsed.query)
            league_id = qs.get("league_id", ["7"])[0]
            status_code, body = fetch_upstream_prizepicks(league_id)
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/slate":
            qs = parse_qs(parsed.query)
            req_date = (qs.get("date", [engine.get_et_today_str()])[0] or "").strip()
            if not DATE_RE.match(req_date):
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Invalid date format; expected YYYY-MM-DD"}).encode("utf-8"))
                return
            try:
                slate = get_slate_for_date(req_date)
                body = json.dumps(slate).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self.send_response(502)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
            return

        self.send_response(404)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps({"error": "Not Found — path not in server allow-list"}).encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canopy NBA V2.5 Multi-Threaded Auto-Polling Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument("--no-poller", action="store_true", help="Disable background 30s polling thread")
    args = parser.parse_args()

    stop_event = threading.Event()
    if not args.no_poller:
        t = threading.Thread(target=_background_poller, args=(stop_event,), daemon=True)
        t.start()

    print(f"Canopy NBA V2.5 ThreadingHTTPServer listening on {args.host}:{args.port} (30s auto-poll enabled={not args.no_poller})")
    try:
        with http.server.ThreadingHTTPServer((args.host, args.port), CanopySafeHandler) as httpd:
            httpd.serve_forever()
    finally:
        stop_event.set()
