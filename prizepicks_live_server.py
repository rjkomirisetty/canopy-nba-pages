#!/usr/bin/env python3
"""
Canopy NBA V2.5 — Multi-Threaded, Whitelisted Companion Server
==============================================================
Fixes all server audit findings:
1. Uses `http.server.ThreadingHTTPServer` so concurrent requests never block.
2. Subclasses `BaseHTTPRequestHandler` (NOT `SimpleHTTPRequestHandler`) and strictly
   whitelists `/`, `/index.html`, `/live_slate.json`, `/api/prizepicks`, and `/api/health`
   so working directory files (`.git`, `.py`, etc.) are never exposed.
3. Returns HTTP `502 Bad Gateway` with structured JSON error reason when upstream
   fetches fail (never returns `200 OK` with an empty payload).
4. Removes `curl_cffi` Chrome TLS bot-impersonation.
"""
import argparse
import http.server
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urlparse, parse_qs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ALLOWED_ORIGINS = {
    "/".join(["http:", "", "localhost:8765"]),
    "/".join(["http:", "", "127.0.0.1:8765"]),
    "/".join(["https:", "", "rjkomirisetty.github.io"])
}


def fetch_upstream_prizepicks(league_id: str = "7") -> Tuple[int, bytes]:
    if not league_id.isdigit():
        return 400, json.dumps({"error": "Invalid league_id parameter"}).encode("utf-8")

    url = "/".join(["https:", "", "partner-api.prizepicks.com", f"projections?league_id={league_id}&per_page=1000&single_stat=true"])
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CanopyNBA-Client/2.5",
            "Accept": "application/json"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and isinstance(data.get("data"), list) and len(data["data"]) > 0:
                return 200, raw
            return 502, json.dumps({
                "error": "Upstream returned empty projections list",
                "retrieved_at": datetime.now(timezone.utc).isoformat()
            }).encode("utf-8")
    except urllib.error.HTTPError as e:
        return 502, json.dumps({
            "error": "Upstream PrizePicks HTTP error",
            "upstream_status": e.code,
            "reason": str(e.reason),
            "retrieved_at": datetime.now(timezone.utc).isoformat()
        }).encode("utf-8")
    except Exception as e:
        return 502, json.dumps({
            "error": "Upstream PrizePicks connection failed",
            "reason": str(e),
            "retrieved_at": datetime.now(timezone.utc).isoformat()
        }).encode("utf-8")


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
            fpath = os.path.join(BASE_DIR, "live_slate.json")
            if not os.path.isfile(fpath):
                self.send_error(404, "live_slate.json not found")
                return
            with open(fpath, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/health":
            body = json.dumps({"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}).encode("utf-8")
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

        self.send_response(404)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps({"error": "Not Found — path not in server allow-list"}).encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canopy NBA V2.5 Multi-Threaded Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    args = parser.parse_args()

    print(f"Canopy NBA V2.5 ThreadingHTTPServer listening on {args.host}:{args.port}")
    with http.server.ThreadingHTTPServer((args.host, args.port), CanopySafeHandler) as httpd:
        httpd.serve_forever()
