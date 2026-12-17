#!/usr/bin/env python3
"""
Canopy NBA — 2025-26 Game Pulse Spatial Tracking Archive Processor (Stdlib Only)
================================================================================
Streams `NBA-2025-26-All-Games.zip` directly without unpacking the 4.8 GB archive
and distills per-player and per-team spatial & shot-quality priors into a compact
`tracking_priors.json.gz` file for `canopy_nba_engine.py`:
  - Per-player: average nearest-defender distance, tightly-contested (<4 ft) vs
    open (>=6 ft) shot shares, expected eFG% (`expFieldGoalPct`), shot-quality
    over-expected (`actual_efg - exp_efg`), and average `pressureScore`.
  - Per-team defense: opponent open-shot share allowed, avg defender distance
    allowed, and expected eFG% allowed.
"""

import argparse
import gzip
import json
import math
import os
import unicodedata
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_PATH = os.path.join(BASE_DIR, "tracking_priors.json.gz")

CANONICAL_TEAM_MAP = {
    "GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA",
    "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX", "BRK": "BKN", "CHO": "CHA",
}


def normalize_team_abbr(abbr: str) -> str:
    clean = str(abbr or "").upper().strip()
    return CANONICAL_TEAM_MAP.get(clean, clean)


def normalize_player_key(name: str) -> str:
    s = unicodedata.normalize("NFD", str(name or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    cleaned = s.lower().strip()
    for suffix in (" jr.", " sr.", " iii", " ii", " iv"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned


def _read_zip_json(archive: zipfile.ZipFile, member: str) -> Optional[Any]:
    try:
        with archive.open(member) as f:
            if member.endswith(".gz"):
                with gzip.open(f, "rt", encoding="utf-8", errors="replace") as gf:
                    return json.loads(gf.read())
            return json.loads(f.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _iter_zip_jsonl(archive: zipfile.ZipFile, member: str):
    try:
        with archive.open(member) as f:
            if member.endswith(".gz"):
                with gzip.open(f, "rt", encoding="utf-8", errors="replace") as gf:
                    for line in gf:
                        line = line.strip()
                        if line:
                            try:
                                yield json.loads(line)
                            except Exception:
                                continue
            else:
                for raw_line in f:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except Exception:
                            continue
    except Exception:
        return


def process_archive(zip_path: str, out_path: str = DEFAULT_OUT_PATH, max_games: Optional[int] = None) -> Dict[str, Any]:
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"Tracking archive not found: {zip_path}")

    player_acc: Dict[str, Dict[str, Any]] = {}
    team_def_acc: Dict[str, Dict[str, Any]] = {}
    games_processed = 0

    with zipfile.ZipFile(zip_path, "r") as archive:
        names = archive.namelist()
        tracking_members = sorted(n for n in names if n.endswith("/tracking.jsonl.gz"))
        if max_games is not None:
            tracking_members = tracking_members[:max_games]

        name_set = set(names)
        for tr_member in tracking_members:
            game_dir = tr_member.rsplit("/", 1)[0]
            meta = _read_zip_json(archive, f"{game_dir}/metadata.json") or {}

            # Map player_id -> (player_key, team_abbr, opp_abbr)
            home_team = normalize_team_abbr((meta.get("home_team") or {}).get("abbreviation") or meta.get("home_abbr") or "")
            away_team = normalize_team_abbr((meta.get("away_team") or {}).get("abbreviation") or meta.get("away_abbr") or "")
            pid_map: Dict[str, Tuple[str, str, str]] = {}

            for side_key, tm, opp in (("home_players", home_team, away_team), ("away_players", away_team, home_team)):
                for p in (meta.get(side_key) or (meta.get("rosters") or {}).get(side_key) or []):
                    pid = str(p.get("player_id") or p.get("personId") or p.get("id") or "")
                    pname = p.get("name") or p.get("display_name") or p.get("player_name") or ""
                    if pid and pname:
                        pid_map[pid] = (normalize_player_key(pname), tm, opp)

            # 1. Read ShotDetails & PlayByPlay from raw/ if available
            shot_member = next(
                (m for m in (f"{game_dir}/raw/ShotDetails.jsonl.gz", f"{game_dir}/raw/shot_details.jsonl.gz") if m in name_set),
                None,
            )
            pbp_member = next(
                (m for m in (f"{game_dir}/raw/PlayByPlay.jsonl.gz", f"{game_dir}/raw/play_by_play.jsonl.gz") if m in name_set),
                None,
            )

            pbp_by_id: Dict[str, Dict[str, Any]] = {}
            if pbp_member:
                for ev in _iter_zip_jsonl(archive, pbp_member):
                    eid = str(ev.get("id") or ev.get("playId") or "")
                    if eid:
                        pbp_by_id[eid] = ev

            if shot_member:
                for sd in _iter_zip_jsonl(archive, shot_member):
                    pid = str(sd.get("playerId") or sd.get("personId") or "")
                    if pid not in pid_map:
                        continue
                    pk, tm, opp = pid_map[pid]
                    exp_efg = sd.get("expFieldGoalPct")
                    pressure = sd.get("pressureScore")
                    play_ev = pbp_by_id.get(str(sd.get("playId") or "")) or {}
                    made = sd.get("shotMade")
                    if made is None:
                        made = play_ev.get("shotResult") == "Made" or play_ev.get("isFieldGoalMade")
                    is_three = bool(sd.get("isThree") or play_ev.get("shotValue") == 3 or "3PT" in str(play_ev.get("description", "")).upper())
                    act_efg = (1.5 if is_three else 1.0) if made else 0.0

                    p_rec = player_acc.setdefault(pk, {
                        "shots": 0, "exp_efg_sum": 0.0, "exp_efg_n": 0,
                        "act_efg_sum": 0.0, "pressure_sum": 0.0, "pressure_n": 0,
                        "def_dist_sum": 0.0, "def_dist_n": 0, "tight_n": 0, "open_n": 0,
                    })
                    p_rec["shots"] += 1
                    p_rec["act_efg_sum"] += act_efg
                    if exp_efg is not None:
                        p_rec["exp_efg_sum"] += float(exp_efg)
                        p_rec["exp_efg_n"] += 1
                    if pressure is not None:
                        p_rec["pressure_sum"] += float(pressure)
                        p_rec["pressure_n"] += 1

                    if opp:
                        t_rec = team_def_acc.setdefault(opp, {
                            "shots": 0, "exp_efg_sum": 0.0, "exp_efg_n": 0,
                            "def_dist_sum": 0.0, "def_dist_n": 0, "open_n": 0,
                        })
                        t_rec["shots"] += 1
                        if exp_efg is not None:
                            t_rec["exp_efg_sum"] += float(exp_efg)
                            t_rec["exp_efg_n"] += 1

            # 2. Sample 5 Hz tracking frames (1 frame per second = stride 5) for nearest-defender spacing
            frame_idx = 0
            for frame in _iter_zip_jsonl(archive, tr_member):
                frame_idx += 1
                if frame_idx % 5 != 1:
                    continue
                q = frame.get("quality") or {}
                if not q.get("all_ten_and_ball_observed") or frame.get("period") not in (1, 2, 3, 4):
                    continue
                ball = frame.get("ball")
                if not ball or ball.get("xyz") is None:
                    continue
                bx, by = float(ball["xyz"][0]), float(ball["xyz"][1])
                home_on = [p for p in (frame.get("home_players") or []) if p.get("on_court") and p.get("xyz")]
                away_on = [p for p in (frame.get("away_players") or []) if p.get("on_court") and p.get("xyz")]
                if len(home_on) < 5 or len(away_on) < 5:
                    continue

                # Identify ball-handler (closest player to ball within 3.5 ft)
                all_on = [(p, away_on) for p in home_on] + [(p, home_on) for p in away_on]
                handler_pair = min(
                    all_on,
                    key=lambda item: math.hypot(float(item[0]["xyz"][0]) - bx, float(item[0]["xyz"][1]) - by),
                )
                handler, defenders = handler_pair
                h_dist_ball = math.hypot(float(handler["xyz"][0]) - bx, float(handler["xyz"][1]) - by)
                if h_dist_ball > 3.5:
                    continue
                pid = str(handler.get("player_id") or "")
                if pid not in pid_map:
                    continue
                pk, tm, opp = pid_map[pid]
                nearest_def = min(
                    math.hypot(float(handler["xyz"][0]) - float(d["xyz"][0]), float(handler["xyz"][1]) - float(d["xyz"][1]))
                    for d in defenders
                )
                p_rec = player_acc.setdefault(pk, {
                    "shots": 0, "exp_efg_sum": 0.0, "exp_efg_n": 0,
                    "act_efg_sum": 0.0, "pressure_sum": 0.0, "pressure_n": 0,
                    "def_dist_sum": 0.0, "def_dist_n": 0, "tight_n": 0, "open_n": 0,
                })
                p_rec["def_dist_sum"] += nearest_def
                p_rec["def_dist_n"] += 1
                if nearest_def < 4.0:
                    p_rec["tight_n"] += 1
                elif nearest_def >= 6.0:
                    p_rec["open_n"] += 1

                if opp:
                    t_rec = team_def_acc.setdefault(opp, {
                        "shots": 0, "exp_efg_sum": 0.0, "exp_efg_n": 0,
                        "def_dist_sum": 0.0, "def_dist_n": 0, "open_n": 0,
                    })
                    t_rec["def_dist_sum"] += nearest_def
                    t_rec["def_dist_n"] += 1
                    if nearest_def >= 6.0:
                        t_rec["open_n"] += 1

            games_processed += 1

    players_out: Dict[str, Dict[str, Any]] = {}
    for pk, r in player_acc.items():
        if r["shots"] < 15 and r["def_dist_n"] < 25:
            continue
        exp_efg = (r["exp_efg_sum"] / r["exp_efg_n"]) if r["exp_efg_n"] > 0 else None
        act_efg = (r["act_efg_sum"] / r["shots"]) if r["shots"] > 0 else None
        players_out[pk] = {
            "shots_tracked": r["shots"],
            "avg_exp_efg": round(exp_efg, 4) if exp_efg is not None else None,
            "actual_efg": round(act_efg, 4) if act_efg is not None else None,
            "shot_quality_oe": round(act_efg - exp_efg, 4) if (act_efg is not None and exp_efg is not None) else None,
            "avg_pressure_score": round(r["pressure_sum"] / r["pressure_n"], 3) if r["pressure_n"] > 0 else None,
            "avg_defender_dist_ft": round(r["def_dist_sum"] / r["def_dist_n"], 2) if r["def_dist_n"] > 0 else None,
            "tightly_contested_share": round(r["tight_n"] / r["def_dist_n"], 3) if r["def_dist_n"] > 0 else None,
            "open_shot_share": round(r["open_n"] / r["def_dist_n"], 3) if r["def_dist_n"] > 0 else None,
        }

    teams_out: Dict[str, Dict[str, Any]] = {}
    for tm, r in team_def_acc.items():
        teams_out[tm] = {
            "opp_shots_tracked": r["shots"],
            "opp_exp_efg_allowed": round(r["exp_efg_sum"] / r["exp_efg_n"], 4) if r["exp_efg_n"] > 0 else None,
            "opp_avg_defender_dist_ft": round(r["def_dist_sum"] / r["def_dist_n"], 2) if r["def_dist_n"] > 0 else None,
            "opp_open_shot_allowed_share": round(r["open_n"] / r["def_dist_n"], 3) if r["def_dist_n"] > 0 else None,
        }

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "2025-26 NBA Game Pulse Spatial Tracking Archive",
        "games_processed": games_processed,
        "players_count": len(players_out),
        "teams_count": len(teams_out),
        "players": players_out,
        "teams": teams_out,
    }
    tmp_path = f"{out_path}.tmp"
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(payload, separators=(",", ":")))
    os.replace(tmp_path, out_path)
    print(f"[Game Pulse Processor] Processed {games_processed} games -> {len(players_out)} players, {len(teams_out)} teams -> {out_path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distill 2025-26 NBA-2025-26-All-Games.zip into compact tracking_priors.json.gz")
    parser.add_argument("zip_path", help="Path to NBA-2025-26-All-Games.zip")
    parser.add_argument("--output", default=DEFAULT_OUT_PATH, help="Output .json.gz path")
    parser.add_argument("--max-games", type=int, default=None, help="Optional limit on number of games to process")
    args = parser.parse_args()
    process_archive(args.zip_path, out_path=args.output, max_games=args.max_games)
