"""Diagnostic: run optimizer at every SCIENCE_LEVEL (0..max) with and without
--epsilon, for one or more data files in parallel.  For each (file, level, mode):
  - LP status (must be OPTIMAL or FEASIBLE)
  - Research production (must equal PRODUCTION_TARGETS["research"])
  - ε-inflation % when --epsilon is used (should be <1%)
  - Whether HIGHS fallback was triggered

Per-file detailed log: out/level_check_logs/<tag>.log
Per-file optimizer output: out/level_check/<tag>/ (factory_summary.json, …)

Usage:
  python _check_all_levels.py                                # default data file, all levels, both modes
  python _check_all_levels.py --levels 5 7 8                 # specific levels only
  python _check_all_levels.py --no-eps                       # skip --epsilon mode
  python _check_all_levels.py --eps-only                     # --epsilon mode only
  python _check_all_levels.py --data-file A.json B.json      # multiple files, parallel
  python _check_all_levels.py --parallel 2                   # cap parallelism
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import threading
import time
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Science packs in order (must match SCIENCE_PACK_ORDER in pyano_optimizer.py)
SCIENCE_PACK_ORDER = [
    "automation-science-pack",
    "py-science-pack-1",
    "logistic-science-pack",
    "military-science-pack",
    "py-science-pack-2",
    "chemical-science-pack",
    "py-science-pack-3",
    "production-science-pack",
    "py-science-pack-4",
    "utility-science-pack",
    "space-science-pack",
]
MAX_LEVEL = len(SCIENCE_PACK_ORDER)  # 11; level=11 → endgame (None milestone)

_print_lock = threading.Lock()


def _tprint(msg: str) -> None:
    """Thread-safe print to console."""
    with _print_lock:
        print(msg)
        sys.stdout.flush()


def derive_tag(data_file: str | None) -> str:
    """Short identifier for a data file, used for log/out-dir names.

    factorio_data.json                       → base
    factorio_data_pyblock.json               → pyblock
    factorio_data_hardmode_pyblock.json      → hardmode_pyblock
    None / built-in default                  → default
    """
    if not data_file:
        return "default"
    name = os.path.splitext(os.path.basename(data_file))[0]
    stripped = re.sub(r"^factorio_data_?", "", name)
    return stripped or "base"


def run_one_solve(level: int, epsilon: bool, data_file: str | None,
                  out_dir: str, timeout: int = 600):
    """Invoke pyano_optimizer.py for one (level, epsilon, data_file, out_dir) combo.
    Returns (stdout+stderr text, elapsed seconds, returncode, parsed lp_relaxations.json or None).
    """
    cmd = [
        sys.executable, "pyano_optimizer.py",
        "--science-level", str(level),
        "--out-dir", out_dir,
    ]
    if epsilon:
        cmd.append("--epsilon")
    if data_file:
        cmd.extend(["--data-file", data_file])

    t0 = time.time()
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        cwd=SCRIPT_DIR,
    )
    elapsed = time.time() - t0

    relax_path = os.path.join(SCRIPT_DIR, out_dir, "lp_relaxations.json")
    relaxations = None
    if os.path.exists(relax_path):
        try:
            with open(relax_path, encoding="utf-8") as f:
                relaxations = json.load(f)
        except (OSError, json.JSONDecodeError):
            relaxations = None
    return result.stdout + result.stderr, elapsed, result.returncode, relaxations


def parse_output(text: str) -> dict:
    """Extract key metrics from optimizer stdout/stderr."""
    r: dict = {}

    final = re.findall(r"Final status:\s+(\w+)\s+Objective:\s+([\d.eE+\-]+)", text)
    if final:
        r["status"] = final[-1][0]
        r["obj"]    = float(final[-1][1])
    else:
        matches  = re.findall(r"Status:\s+(\w+)\s+Objective:\s+([\d.eE+\-]+)", text)
        matches += re.findall(r"\[HIGHS fallback\] result:\s+(\w+)\s+Objective:\s+([\d.eE+\-]+)", text)
        if matches:
            r["status"] = matches[-1][0]
            r["obj"]    = float(matches[-1][1])
        else:
            r["status"] = "UNKNOWN"
            r["obj"]    = None

    m = re.search(r"Research production:\s+([\d.eE+\-]+)\s+\(target:\s+([\d.eE+\-]+)\)", text)
    if m:
        r["research_prod"]   = float(m.group(1))
        r["research_target"] = float(m.group(2))
    else:
        m = re.search(r"Research production:\s+([\d.eE+\-]+)", text)
        r["research_prod"]   = float(m.group(1)) if m else None
        r["research_target"] = None

    m = re.search(r"\(([+\-][\d.eE+\-]+)%\)", text)
    r["eps_inflation_pct"] = abs(float(m.group(1))) if m else None

    r["highs_used"]      = "[HIGHS fallback]" in text
    r["pass2_fallback"]  = "falling back to Pass 1 result" in text
    r["orphan_consumed"] = "orphan goods consumed despite penalty" in text

    m = re.search(r"Lab variants:\s+(\d+)", text)
    r["lab_variants"] = int(m.group(1)) if m else None
    m = re.search(r"Orphan filter: dropped\s+(\d+)", text)
    r["orphans_dropped"] = int(m.group(1)) if m else 0

    # Layer-1 invariant findings (only printed by the optimizer when ≥1 fires).
    m = re.search(r"Invariant checks:\s+(\d+)\s+FAIL,\s+(\d+)\s+WARN", text)
    r["invariant_fail"] = int(m.group(1)) if m else 0
    r["invariant_warn"] = int(m.group(2)) if m else 0
    r["invariant_fail_codes"] = re.findall(r"\[FAIL\]\s+(\w+):", text)
    r["invariant_warn_codes"] = re.findall(r"\[WARN\]\s+(\w+):", text)

    return r


def check_result(r: dict, _level: int, epsilon: bool, research_target: float = 10000):
    """Return (ok, list of (tag, message)) for one solve."""
    checks = []
    ok = True

    if r.get("status") in ("OPTIMAL", "FEASIBLE"):
        checks.append(("OK", f"status={r['status']}"))
    else:
        checks.append(("FAIL", f"status={r.get('status', 'MISSING')}"))
        ok = False

    rp = r.get("research_prod")
    target = r.get("research_target") or research_target
    if rp is None:
        checks.append(("FAIL", "research_prod=MISSING"))
        ok = False
    elif abs(rp - target) > max(1.0, 1e-4 * target):
        checks.append(("FAIL", f"research_prod={rp:.2f}  (expected {target})"))
        ok = False
    else:
        checks.append(("OK", f"research_prod={rp:.2f} / {target}"))

    if epsilon:
        inf_pct = r.get("eps_inflation_pct")
        if inf_pct is None:
            checks.append(("WARN", "eps_inflation=n/a (no data)"))
        elif inf_pct > 2.0:
            checks.append(("WARN", f"eps_inflation={inf_pct:.3f}%  (>2% — high)"))
        else:
            checks.append(("OK", f"eps_inflation={inf_pct:.3f}%"))

    if r.get("orphan_consumed"):
        checks.append(("WARN", "orphan goods consumed (paying penalty)"))
    if r.get("highs_used"):
        checks.append(("INFO", "HIGHS fallback was used"))
    if r.get("pass2_fallback"):
        checks.append(("INFO", "Pass 2 ABNORMAL → fell back to Pass 1 result"))

    # Layer-1 invariant findings — a FAIL (free-sink leak, deficit, missing target
    # producer, coverage gap, …) is a hard correctness regression and fails the solve.
    if r.get("invariant_fail", 0):
        codes = ", ".join(r.get("invariant_fail_codes") or []) or "?"
        checks.append(("FAIL", f"{r['invariant_fail']} invariant FAIL ({codes})"))
        ok = False
    if r.get("invariant_warn", 0):
        codes = ", ".join(r.get("invariant_warn_codes") or []) or "?"
        checks.append(("WARN", f"{r['invariant_warn']} invariant WARN ({codes})"))

    return ok, checks


def _write_summary_block(log, tag: str, results: list[dict]) -> None:
    """Append SUMMARY + RELAXATIONS sections to a per-file log."""
    log.write(f"\n{'='*80}\n")
    log.write(f"SUMMARY ({tag})\n")
    log.write(f"{'='*80}\n")
    hdr = f"{'Level':<6}{'Mode':<12}{'Status':<12}{'Research':>12}{'Obj':>14}{'Infl%':>8}{'Result':>8}\n"
    log.write(hdr)
    log.write("-" * 80 + "\n")
    for r in results:
        if "error" in r:
            log.write(f"  L{r['level']:<4}{r['tag_mode']:<12}ERROR        "
                      f"{'':>12}{'':>14}{'':>8}  FAIL  {r['error'][:20]}\n")
            continue
        inf_str = (f"{r['eps_inflation_pct']:.2f}" if r.get("eps_inflation_pct") is not None
                   else "  n/a")
        rp = r.get("research_prod")
        rp_str = f"{rp:.1f}" if rp is not None else "n/a"
        obj_str = f"{r.get('obj', 0):.0f}" if r.get("obj") is not None else "n/a"
        log.write(f"  L{r['level']:<4}{r['tag_mode']:<12}{r.get('status', '?'):<12}"
                  f"{rp_str:>12}{obj_str:>14}{inf_str:>8}"
                  f"{'  PASS' if r.get('ok') else '  FAIL'}\n")

    n_fail = sum(1 for r in results if not r.get("ok"))
    n_ok   = sum(1 for r in results if r.get("ok"))
    log.write(f"\nTotal: {len(results)} runs,  {n_ok} passed,  {n_fail} failed\n")

    has_any = any((r.get("relaxations") or {}).get("disposal_relaxed")
                  or (r.get("relaxations") or {}).get("disposal_slacks_used")
                  or (r.get("relaxations") or {}).get("eps_excluded")
                  or (r.get("relaxations") or {}).get("orphan_slacks_used")
                  for r in results)
    if has_any:
        log.write(f"\n{'='*80}\n")
        log.write("UNBALANCED GOODS — overproduced (disposed at DISPOSAL_PENALTY) and\n")
        log.write("under-supplied (orphan slack at ORPHAN_PENALTY); plus ε-exclusions\n")
        log.write(f"{'='*80}\n")
        for r in results:
            relax = r.get("relaxations") or {}
            disposal   = set(relax.get("disposal_relaxed") or [])
            eps_x      = relax.get("eps_excluded") or []
            orphan_u   = relax.get("orphan_slacks_used") or {}
            disposal_u = relax.get("disposal_slacks_used") or {}
            if not (disposal or eps_x or orphan_u or disposal_u):
                continue
            log.write(f"\n  L{r['level']:02d} {r['tag_mode']}:\n")
            if disposal_u:
                # ALL overproduced goods (no cap) — these are the unbalanced/dumped goods.
                log.write(f"    OVERPRODUCED — disposed at penalty [{len(disposal_u)}]:\n")
                for g, v in sorted(disposal_u.items(), key=lambda kv: -kv[1]):
                    tag = " (phase-1 balanced)" if g in disposal else " (no-consumer)"
                    log.write(f"      {v:14.4f}/s  {g}{tag}\n")
            elif disposal:
                log.write(f"    disposal-relaxed [{len(disposal)}] (none actually overproduced):\n")
                log.write(f"      {', '.join(sorted(disposal))}\n")
            if orphan_u:
                log.write(f"    UNDER-SUPPLIED — orphan slack [{len(orphan_u)}]:\n")
                for g, v in sorted(orphan_u.items(), key=lambda kv: -kv[1]):
                    log.write(f"      {v:14.4f}/s  {g}\n")
            if eps_x:
                log.write(f"    ε-excluded [{len(eps_x)}] (lb=ε → lb=0, no shadow-price pinning):\n")
                shown = ", ".join(eps_x[:20])
                more = f"  (+{len(eps_x) - 20} more)" if len(eps_x) > 20 else ""
                log.write(f"      {shown}{more}\n")


def run_for_data_file(data_file: str | None, levels: list[int], modes: list[bool],
                      timeout: int, log_path: str, out_dir_rel: str) -> tuple[str, list[dict]]:
    """Run every (level, epsilon) combination for one data file.

    Writes the verbose per-solve output to `log_path` and uses `out_dir_rel`
    (relative to SCRIPT_DIR) as the optimizer's --out-dir.  All output files
    from this worker land there; the next solve in the sequence overwrites them.
    """
    tag = derive_tag(data_file)
    os.makedirs(os.path.join(SCRIPT_DIR, out_dir_rel), exist_ok=True)

    results: list[dict] = []
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"Data file: {data_file or '(optimizer default)'}\n")
        log.write(f"Tag:       {tag}\n")
        log.write(f"Out dir:   {out_dir_rel}\n")
        log.write(f"Levels:    {levels}\n")
        log.write(f"Modes:     {['default','--epsilon'][:len(modes)] if len(modes)==1 else ['default','--epsilon']}\n\n")

        for level in levels:
            target_pack = (SCIENCE_PACK_ORDER[level] if level < MAX_LEVEL else "(endgame/None)")
            for epsilon in modes:
                tag_mode = "--epsilon" if epsilon else "default"
                label = f"L{level:02d} {tag_mode}"
                log.write(f"\n{'='*64}\n  {label}   target_pack={target_pack}\n{'='*64}\n")
                log.flush()
                try:
                    text, elapsed, rc, relaxations = run_one_solve(
                        level, epsilon, data_file, out_dir_rel, timeout=timeout)
                except subprocess.TimeoutExpired:
                    log.write(f"  ERROR: timeout after {timeout}s\n")
                    results.append({"level": level, "epsilon": epsilon, "tag_mode": tag_mode,
                                    "ok": False, "error": "timeout"})
                    _tprint(f"  [{tag}] L{level:02d} {tag_mode}: TIMEOUT")
                    continue
                except Exception as exc:
                    log.write(f"  ERROR: {exc}\n")
                    results.append({"level": level, "epsilon": epsilon, "tag_mode": tag_mode,
                                    "ok": False, "error": str(exc)})
                    _tprint(f"  [{tag}] L{level:02d} {tag_mode}: ERROR {exc}")
                    continue

                # Write only the interesting lines to the log to keep it readable.
                interesting_kw = (
                    "Status:", "Research production", "Lab variants",
                    "Orphan filter", "Objective:", "Pass ", "HIGHS fallback",
                    "WARNING:", "orphan goods consumed",
                    "Phase-1 found", "eps-Phase-1", "Epsilon excluded",
                    "ABNORMAL — retrying",
                )
                for ln in text.splitlines():
                    if any(kw in ln for kw in interesting_kw):
                        log.write(f"  > {ln.strip()}\n")

                r = parse_output(text)
                ok, checks = check_result(r, level, epsilon)
                overall = "PASS" if ok else "FAIL"
                log.write(f"\n  [{overall}] {label}  obj={r.get('obj', 'n/a')}  "
                          f"labs={r.get('lab_variants', '?')}  "
                          f"{'HIGHS' if r.get('highs_used') else 'GLOP'}  "
                          f"rc={rc}  t={elapsed:.1f}s\n")
                for status_tag, msg in checks:
                    marker = "✓" if status_tag == "OK" else ("✗" if status_tag == "FAIL" else "!")
                    log.write(f"    {marker} {status_tag:<4} {msg}\n")
                if relaxations:
                    n_disposal     = len(relaxations.get("disposal_relaxed", []))
                    n_disposal_use = len(relaxations.get("disposal_slacks_used", {}))
                    n_eps          = len(relaxations.get("eps_excluded", []))
                    n_orphan       = len(relaxations.get("orphan_slacks_used", {}))
                    if n_disposal or n_eps or n_orphan or n_disposal_use:
                        log.write(f"    relaxations: disposal={n_disposal}/{n_disposal_use}-used  "
                                  f"ε-excluded={n_eps}  orphan-slack-used={n_orphan}\n")
                log.flush()

                results.append({
                    "level": level, "epsilon": epsilon, "tag_mode": tag_mode,
                    "ok": ok, "rc": rc, "elapsed": elapsed,
                    "relaxations": relaxations, **r,
                })
                _tprint(f"  [{tag}] {label}: {overall}  obj={r.get('obj', 'n/a')}  "
                        f"t={elapsed:.1f}s")

        _write_summary_block(log, tag, results)

    return tag, results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", nargs="+", type=int,
                        help=f"SCIENCE_LEVEL values to test (0..{MAX_LEVEL}, default: all)")
    parser.add_argument("--no-eps", action="store_true", help="Skip --epsilon runs")
    parser.add_argument("--eps-only", action="store_true", help="Run --epsilon mode only")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Per-solve timeout in seconds (default: 600)")
    parser.add_argument("--data-file", nargs="+", default=[None], metavar="PATH",
                        help="One or more factorio_data*.json paths to pass via --data-file. "
                             "Default: optimizer's built-in path.  Multiple files run in parallel.")
    parser.add_argument("--parallel", type=int, default=4, metavar="N",
                        help="Max number of data files to run concurrently (default: 4).")
    args = parser.parse_args()

    levels = args.levels if args.levels else list(range(MAX_LEVEL + 1))
    modes: list[bool] = []
    if not args.eps_only: modes.append(False)
    if not args.no_eps:   modes.append(True)

    log_dir = os.path.join(SCRIPT_DIR, "out", "level_check_logs")
    os.makedirs(log_dir, exist_ok=True)

    data_files = args.data_file
    n_workers = max(1, min(args.parallel, len(data_files)))
    print(f"Running {len(data_files)} data file(s) across {n_workers} parallel worker(s)")
    print(f"Per-file: {len(levels)} levels × {len(modes)} mode(s) = "
          f"{len(levels) * len(modes)} solves")
    for df in data_files:
        tag = derive_tag(df)
        print(f"  → {tag:25s}  data={df or '(optimizer default)'}")
        print(f"    {'':27s}  log=out/level_check_logs/{tag}.log  "
              f"out=out/level_check/{tag}/")
    print()

    t_start = time.time()
    all_results: dict[str, list[dict]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        future_to_tag = {}
        for df in data_files:
            tag = derive_tag(df)
            log_path = os.path.join(log_dir, f"{tag}.log")
            out_dir_rel = os.path.join("out", "level_check", tag)
            fut = pool.submit(run_for_data_file, df, levels, modes,
                              args.timeout, log_path, out_dir_rel)
            future_to_tag[fut] = tag
        for fut in concurrent.futures.as_completed(future_to_tag):
            tag = future_to_tag[fut]
            try:
                _, results = fut.result()
                all_results[tag] = results
                n_fail = sum(1 for r in results if not r.get("ok"))
                n_ok   = len(results) - n_fail
                _tprint(f"  ✓ {tag}: {n_ok} passed, {n_fail} failed "
                        f"(see out/level_check_logs/{tag}.log)")
            except Exception as exc:
                all_results[tag] = []
                _tprint(f"  ✗ {tag}: ORCHESTRATOR ERROR {exc}")
    t_elapsed = time.time() - t_start

    # ── Combined summary across files ─────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"COMBINED SUMMARY  (wall time {t_elapsed:.1f}s)")
    print(f"{'='*80}")
    hdr = f"{'Tag':<25}{'Passed':>8}{'Failed':>8}{'Total':>8}"
    print(hdr)
    print("-" * 80)
    total_runs = total_fail = 0
    for tag, results in all_results.items():
        n_ok   = sum(1 for r in results if r.get("ok"))
        n_fail = sum(1 for r in results if not r.get("ok"))
        total_runs += len(results)
        total_fail += n_fail
        print(f"  {tag:<25}{n_ok:>8}{n_fail:>8}{len(results):>8}"
              + ("  PASS" if n_fail == 0 else "  FAIL"))
    print("-" * 80)
    print(f"  {'TOTAL':<25}{total_runs - total_fail:>8}{total_fail:>8}{total_runs:>8}")

    # ── Unbalanced-goods rollup (union across levels, per tag) ────────────────
    print(f"\n{'='*80}")
    print("UNBALANCED GOODS — overproduced (disposed at penalty) / under-supplied (orphan)")
    print(f"{'='*80}")
    any_unbal = False
    for tag, results in all_results.items():
        over: dict = {}    # good -> peak /s disposed across this tag's levels
        under: dict = {}   # good -> peak /s orphan-supplied
        for r in results:
            relax = r.get("relaxations") or {}
            for g, v in (relax.get("disposal_slacks_used") or {}).items():
                over[g] = max(over.get(g, 0.0), v)
            for g, v in (relax.get("orphan_slacks_used") or {}).items():
                under[g] = max(under.get(g, 0.0), v)
        if not (over or under):
            continue
        any_unbal = True
        print(f"  {tag}:")
        if over:
            print(f"    overproduced [{len(over)}]: "
                  + ", ".join(f"{g}({v:.3g}/s)" for g, v in sorted(over.items(), key=lambda kv: -kv[1])))
        if under:
            print(f"    under-supplied [{len(under)}]: "
                  + ", ".join(f"{g}({v:.3g}/s)" for g, v in sorted(under.items(), key=lambda kv: -kv[1])))
    if not any_unbal:
        print("  (none — every good balanced at every level/file)")

    sys.exit(1 if total_fail > 0 else 0)


if __name__ == "__main__":
    main()
