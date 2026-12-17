"""
Sentinel Agent — Continuous Debugging, Code Quality, Efficiency & Pipeline
Health Auditor (100% pure-Python stdlib, 0 external dependencies).
"""

import argparse
import ast
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agents import critic, market, picker, quant
from agents.common import BASE_DIR, DEFAULT_HIST_BOXSCORES_PATH, DEFAULT_MODEL_PARAMS_PATH


def _iter_python_files(root_dir: str) -> List[str]:
    py_files: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d not in ("__pycache__", "node_modules", "venv", ".venv")
        ]
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                py_files.append(os.path.join(dirpath, fn))
    return sorted(py_files)


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    branch_types = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
    best = depth
    for child in ast.iter_child_nodes(node):
        next_d = depth + 1 if isinstance(child, branch_types) else depth
        best = max(best, _max_nesting(child, next_d))
    return best


def _collect_with_open_ids(tree: ast.AST) -> set:
    safe_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                ctx = item.context_expr
                if isinstance(ctx, ast.Call) and isinstance(ctx.func, ast.Name) and ctx.func.id == "open":
                    safe_ids.add(id(ctx))
    return safe_ids


def scan_codebase(root_dir: str = BASE_DIR) -> Dict[str, Any]:
    """
    Statically compiles and AST-scans all Python files for bugs, resource leaks,
    silent exception swallowing, and efficiency/complexity hotspots.
    """
    findings: List[Dict[str, Any]] = []
    files_scanned = 0

    for full_path in _iter_python_files(root_dir):
        rel_path = os.path.relpath(full_path, root_dir)
        files_scanned += 1
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                src = f.read()
        except Exception as e:
            findings.append({
                "severity": "high",
                "kind": "read_error",
                "file": rel_path,
                "line": 1,
                "message": f"Failed to read file: {e}",
            })
            continue

        try:
            compile(src, full_path, "exec")
            tree = ast.parse(src, filename=full_path)
        except SyntaxError as e:
            findings.append({
                "severity": "high",
                "kind": "syntax_error",
                "file": rel_path,
                "line": int(e.lineno or 1),
                "message": f"SyntaxError: {e.msg}",
            })
            continue

        safe_open_ids = _collect_with_open_ids(tree)

        # Parent-aware walk for loops and function complexity
        def _walk(node: ast.AST, in_loop: bool = False) -> None:
            now_loop = in_loop or isinstance(node, (ast.For, ast.AsyncFor, ast.While))

            if isinstance(node, ast.ExceptHandler):
                is_bare = node.type is None
                is_broad = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                if is_bare:
                    findings.append({
                        "severity": "high",
                        "kind": "bare_except",
                        "file": rel_path,
                        "line": node.lineno,
                        "message": "Bare `except:` catches SystemExit/KeyboardInterrupt; use a specific exception.",
                    })
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass) and (is_bare or is_broad):
                    findings.append({
                        "severity": "medium",
                        "kind": "silent_except_pass",
                        "file": rel_path,
                        "line": node.lineno,
                        "message": "Silent `except Exception: pass` can mask runtime bugs.",
                    })

            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    if id(node) not in safe_open_ids:
                        findings.append({
                            "severity": "medium",
                            "kind": "unclosed_open",
                            "file": rel_path,
                            "line": node.lineno,
                            "message": "`open(...)` called outside a `with` context manager (potential FD leak).",
                        })
                    if now_loop:
                        findings.append({
                            "severity": "medium",
                            "kind": "loop_file_io",
                            "file": rel_path,
                            "line": node.lineno,
                            "message": "File `open(...)` inside loop; consider hoisting or caching outside loop.",
                        })

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d_node in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                    if isinstance(d_node, (ast.List, ast.Dict, ast.Set)):
                        findings.append({
                            "severity": "high",
                            "kind": "mutable_default",
                            "file": rel_path,
                            "line": node.lineno,
                            "message": f"Function `{node.name}` uses a mutable default argument.",
                        })
                end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                span = end_ln - node.lineno + 1
                if span > 180:
                    findings.append({
                        "severity": "low",
                        "kind": "large_function",
                        "file": rel_path,
                        "line": node.lineno,
                        "message": f"Function `{node.name}` is {span} lines long; candidate for modular split.",
                    })
                nest = _max_nesting(node)
                if nest >= 6:
                    findings.append({
                        "severity": "low",
                        "kind": "deep_nesting",
                        "file": rel_path,
                        "line": node.lineno,
                        "message": f"Function `{node.name}` has nesting depth {nest}; consider early returns.",
                    })

            for child in ast.iter_child_nodes(node):
                _walk(child, now_loop)

        _walk(tree, False)

    counts = {"high": 0, "medium": 0, "low": 0}
    for f in findings:
        sev = f["severity"]
        counts[sev] = counts.get(sev, 0) + 1

    return {
        "files_scanned": files_scanned,
        "total_findings": len(findings),
        "counts_by_severity": counts,
        "findings": findings,
    }


def check_pipeline_health(root_dir: str = BASE_DIR) -> Dict[str, Any]:
    """
    Read-only health check across live_slate.json, predictions_ledger.json,
    odds_cache.json, model_params.json, and historical_boxscores.json.gz.
    """
    issues: List[Dict[str, str]] = []
    slate_summary: Dict[str, Any] = {"present": False}

    live_slate_path = os.path.join(root_dir, "live_slate.json")
    if os.path.isfile(live_slate_path):
        try:
            with open(live_slate_path, "r", encoding="utf-8") as f:
                sl = json.load(f)
            props = sl.get("props") or []
            seen_ids = set()
            dup_ids = 0
            no_gamelog = 0
            with_odds = 0
            promos = 0
            for p in props:
                pid = p.get("id")
                if pid in seen_ids:
                    dup_ids += 1
                elif pid:
                    seen_ids.add(pid)
                if not p.get("gamelog_available"):
                    no_gamelog += 1
                if p.get("has_market_odds"):
                    with_odds += 1
                if p.get("is_promo") or p.get("line_type") == "promo":
                    promos += 1

            slate_summary = {
                "present": True,
                "date": sl.get("date"),
                "generated_at_utc": sl.get("generated_at_utc"),
                "props_count": len(props),
                "missing_gamelog_count": no_gamelog,
                "verified_market_count": with_odds,
                "promo_count": promos,
                "duplicate_prop_ids": dup_ids,
                "has_recommended_slips": "recommended_slips" in sl,
            }
            if dup_ids > 0:
                issues.append({"severity": "high", "area": "live_slate", "message": f"{dup_ids} duplicate prop IDs in live_slate.json"})
            if len(props) > 0 and (no_gamelog / len(props)) > 0.25:
                issues.append({"severity": "medium", "area": "live_slate", "message": f"High missing-gamelog rate: {no_gamelog}/{len(props)}"})
        except Exception as e:
            issues.append({"severity": "high", "area": "live_slate", "message": f"Failed to parse live_slate.json: {e}"})
    else:
        issues.append({"severity": "low", "area": "live_slate", "message": "live_slate.json not found"})

    audit = critic.audit_ledger()
    quota = market.check_odds_quota()
    rem = quota.get("quota", {}).get("remaining")
    if isinstance(rem, (int, float)) and rem < 50:
        issues.append({"severity": "medium", "area": "odds_quota", "message": f"Low Odds API quota remaining: {rem}"})

    hist_ok = os.path.isfile(DEFAULT_HIST_BOXSCORES_PATH) or os.path.isfile(DEFAULT_HIST_BOXSCORES_PATH + ".gz")
    params_ok = os.path.isfile(DEFAULT_MODEL_PARAMS_PATH)
    if not hist_ok:
        issues.append({"severity": "medium", "area": "historical_data", "message": "historical_boxscores.json(.gz) missing"})
    if not params_ok:
        issues.append({"severity": "low", "area": "model_params", "message": "model_params.json missing"})

    return {
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "healthy": not any(i["severity"] == "high" for i in issues),
        "issues": issues,
        "live_slate": slate_summary,
        "ledger": {
            "total_logged": audit.get("total_logged", 0),
            "pending_count": audit.get("pending_count", 0),
            "overall": audit.get("overall"),
            "top5_slip": audit.get("top5_slip"),
        },
        "odds_quota": quota.get("quota") or {},
        "artifacts": {"historical_boxscores": hist_ok, "model_params": params_ok},
    }


def benchmark_hotspots(root_dir: str = BASE_DIR) -> Dict[str, Any]:
    """Benchmarks key offline pipeline stages in milliseconds."""
    timings_ms: Dict[str, float] = {}

    t0 = time.perf_counter()
    critic.audit_ledger()
    timings_ms["critic_audit_ledger"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    quant.load_nba_tracking_data()
    timings_ms["quant_load_tracking_data"] = round((time.perf_counter() - t0) * 1000.0, 2)

    live_slate_path = os.path.join(root_dir, "live_slate.json")
    if os.path.isfile(live_slate_path):
        try:
            with open(live_slate_path, "r", encoding="utf-8") as f:
                sl = json.load(f)
            t0 = time.perf_counter()
            picker.build_optimal_slips(sl.get("props") or [])
            timings_ms["picker_build_optimal_slips"] = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as _exc:
            if os.environ.get("CANOPY_DEBUG"):
                print(f"[DEBUG] {__name__}: {_exc}", file=__import__("sys").stderr)
    slow_ops = [k for k, v in timings_ms.items() if v > 500.0]
    return {"timings_ms": timings_ms, "slow_ops": slow_ops}


def run_full_audit(root_dir: str = BASE_DIR, include_benchmarks: bool = True) -> Dict[str, Any]:
    code = scan_codebase(root_dir)
    health = check_pipeline_health(root_dir)
    bench = benchmark_hotspots(root_dir) if include_benchmarks else {"timings_ms": {}, "slow_ops": []}
    return {
        "checked_at_utc": health["checked_at_utc"],
        "code_audit": code,
        "pipeline_health": health,
        "benchmarks": bench,
    }


def _format_sentinel_report(report: Dict[str, Any], max_findings: int = 12) -> str:
    code = report["code_audit"]
    health = report["pipeline_health"]
    bench = report["benchmarks"]
    counts = code["counts_by_severity"]
    lines = [
        f"Canopy NBA Sentinel Report ({report['checked_at_utc']})",
        f"- Code Scan: {code['files_scanned']} files | "
        f"high={counts['high']}, medium={counts['medium']}, low={counts['low']} (total {code['total_findings']})",
        f"- Pipeline Health: {'HEALTHY' if health['healthy'] else 'ATTENTION NEEDED'} | "
        f"issues={len(health['issues'])}",
    ]
    sl = health.get("live_slate") or {}
    if sl.get("present"):
        lines.append(
            f"  * Slate {sl.get('date')}: {sl.get('props_count')} props "
            f"(market={sl.get('verified_market_count')}, promos={sl.get('promo_count')}, "
            f"missing_gamelog={sl.get('missing_gamelog_count')})"
        )
    if bench.get("timings_ms"):
        t_str = ", ".join(f"{k}={v}ms" for k, v in bench["timings_ms"].items())
        lines.append(f"- Benchmarks: {t_str}")

    if health["issues"]:
        lines.append("\nPipeline Issues:")
        for iss in health["issues"]:
            lines.append(f"  [{iss['severity'].upper()}] {iss['area']}: {iss['message']}")

    if code["findings"]:
        # Show high -> medium -> low first
        order = {"high": 0, "medium": 1, "low": 2}
        sorted_f = sorted(code["findings"], key=lambda x: (order.get(x["severity"], 9), x["file"], x["line"]))
        lines.append(f"\nTop Code/Efficiency Findings (showing up to {max_findings}):")
        for fnd in sorted_f[:max_findings]:
            lines.append(
                f"  [{fnd['severity'].upper()}] {fnd['file']}:{fnd['line']} ({fnd['kind']}): {fnd['message']}"
            )
    return "\n".join(lines)



def auto_fix(
    root_dir: str = BASE_DIR,
    dry_run: bool = False,
    target_prefix: str = "agents/",
) -> Dict[str, Any]:
    """
    Safely auto-fixes deterministic code issues across Python files:
      1. Wraps `var = json.loads(open(...).read())` in a `with open(...) as _f:` block.
      2. Upgrades bare `except:` to `except Exception:`.
      3. Replaces silent `except Exception: pass` with `CANOPY_DEBUG=1` stderr logging.
    Every modified file is syntax-verified with `compile()` before atomic write.
    """
    re_json_open = re.compile(
        r"^([ \t]*)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*json\.loads\(open\(([^\n]+?)\)\.read\(\)\)\s*$",
        re.MULTILINE,
    )
    re_bare_except = re.compile(r"^([ \t]*)except:\s*$", re.MULTILINE)
    re_silent_pass = re.compile(
        r"^([ \t]*)except Exception:\s*\n\1([ \t]+)pass\s*$",
        re.MULTILINE,
    )

    details: List[Dict[str, Any]] = []
    total_fixes = 0

    for full_path in _iter_python_files(root_dir):
        rel_path = os.path.relpath(full_path, root_dir)
        if target_prefix and not (rel_path.startswith(target_prefix) or rel_path == "canopy_nba_engine.py"):
            continue
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                orig = f.read()
        except Exception:
            continue

        updated = orig
        file_fixes: Dict[str, int] = {}

        def _repl_open(m: re.Match) -> str:
            indent, var_name, open_args = m.group(1), m.group(2), m.group(3)
            return f"{indent}with open({open_args}) as _f:\n{indent}    {var_name} = json.load(_f)"

        updated, n1 = re_json_open.subn(_repl_open, updated)
        if n1:
            file_fixes["unclosed_open"] = n1

        updated, n2 = re_bare_except.subn(r"\1except Exception:", updated)
        if n2:
            file_fixes["bare_except"] = n2

        if "import os" in updated:
            def _repl_pass(m: re.Match) -> str:
                indent, inner = m.group(1), m.group(2)
                return (
                    f"{indent}except Exception as _exc:\n"
                    f"{indent}{inner}if os.environ.get(\"CANOPY_DEBUG\"):\n"
                    f"{indent}{inner}    print(f\"[DEBUG] {{__name__}}: {{_exc}}\", file=__import__(\"sys\").stderr)"
                )

            updated, n3 = re_silent_pass.subn(_repl_pass, updated)
            if n3:
                file_fixes["silent_except_pass"] = n3

        if not file_fixes or updated == orig:
            continue

        try:
            compile(updated, full_path, "exec")
        except SyntaxError as e:
            details.append({"file": rel_path, "status": "skipped_syntax_error", "error": str(e)})
            continue

        if not dry_run:
            tmp_p = f"{full_path}.tmp"
            with open(tmp_p, "w", encoding="utf-8") as f:
                f.write(updated)
            os.replace(tmp_p, full_path)

        total_fixes += sum(file_fixes.values())
        details.append({"file": rel_path, "status": "would_fix" if dry_run else "fixed", "fixes": file_fixes})

    return {
        "dry_run": dry_run,
        "files_modified": len([d for d in details if d["status"] in ("fixed", "would_fix")]),
        "fixes_applied": total_fixes,
        "details": details,
    }


def _tool_run_code_audit(max_findings: int = 15) -> Dict[str, Any]:
    res = scan_codebase(BASE_DIR)
    order = {"high": 0, "medium": 1, "low": 2}
    sorted_f = sorted(res["findings"], key=lambda x: (order.get(x["severity"], 9), x["file"], x["line"]))
    return {
        "files_scanned": res["files_scanned"],
        "total_findings": res["total_findings"],
        "counts_by_severity": res["counts_by_severity"],
        "top_findings": sorted_f[: int(max_findings)],
    }


def _tool_check_pipeline_health() -> Dict[str, Any]:
    return check_pipeline_health(BASE_DIR)


def _tool_apply_code_fixes(dry_run: bool = False) -> Dict[str, Any]:
    return auto_fix(BASE_DIR, dry_run=dry_run)


AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "run_code_audit",
        "description": "Scan the Canopy NBA Python codebase for bugs, unclosed files, silent exceptions, and efficiency/complexity hotspots.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "max_findings": {
                    "type": "INTEGER",
                    "description": "Maximum number of prioritized findings to return (default 15).",
                }
            },
        },
        "fn": _tool_run_code_audit,
    },
    {
        "name": "check_pipeline_health",
        "description": "Check live_slate.json, predictions_ledger.json, odds_cache.json quota, and model artifact health (read-only).",
        "parameters": {
            "type": "OBJECT",
            "properties": {},
        },
        "fn": _tool_check_pipeline_health,
    },
    {
        "name": "apply_code_fixes",
        "description": "Safely auto-fix unclosed open() calls, bare excepts, and silent except-pass blocks in agents/ with compile verification.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "dry_run": {
                    "type": "BOOLEAN",
                    "description": "Preview fixes without modifying files (default false).",
                }
            },
        },
        "fn": _tool_apply_code_fixes,
    },
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canopy NBA Sentinel — Continuous Debugger & Efficiency Auditor")
    parser.add_argument("--json", action="store_true", help="Output full audit report as JSON")
    parser.add_argument("--no-bench", action="store_true", help="Skip runtime micro-benchmarks")
    parser.add_argument("--fix", action="store_true", help="Auto-fix safe code issues (unclosed open(), bare/silent excepts)")
    parser.add_argument("--dry-run", action="store_true", help="Preview --fix changes without writing files")
    parser.add_argument("--watch", action="store_true", help="Continuously monitor codebase & pipeline health on an interval")
    parser.add_argument("--interval", type=int, default=60, help="Watch interval in seconds (default 60)")
    args = parser.parse_args()

    if args.fix or args.dry_run:
        fix_res = auto_fix(BASE_DIR, dry_run=args.dry_run)
        print(json.dumps(fix_res, indent=2))
    elif args.watch:
        try:
            while True:
                rep = run_full_audit(BASE_DIR, include_benchmarks=not args.no_bench)
                print(_format_sentinel_report(rep))
                print("-" * 60)
                time.sleep(max(5, args.interval))
        except KeyboardInterrupt:
            pass
    else:
        rep = run_full_audit(BASE_DIR, include_benchmarks=not args.no_bench)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(_format_sentinel_report(rep))
