#!/usr/bin/env python3
"""
Coordinate-descent search over TURD selections in pyano_optimizer.

Strategy: start with all TURDs in NOT_SELECTED state.  For each TURD in
alphabetical order, evaluate every sub_tech (plus NOT_SELECTED) and pick
whichever lowers the LP objective the most.  Repeat passes until no TURD
changes.

Speed-ups in use:
  - run_optimizer(use_patched=True)       — reuses cached base variants and
                                             only regenerates the slice touched
                                             by the trial's TURD diff.
  - multiprocessing.Pool(workers)         — runs the alternative sub_techs of
                                             one TURD in parallel; each worker
                                             holds its own _RAW_DATA_CACHE and
                                             _BASE_VARIANTS_CACHE between trials.

Use --workers N to set the worker count (default 4); --workers 1 forces serial
mode for debugging.

Side outputs:
  out/turd_selections.json — best selection dict (saved on every improvement)
  out/turd_search_log.txt  — per-trial log
"""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

TURD_DEFS_PATH = os.path.join(os.path.dirname(__file__), "out", "turd_definitions.json")
RESULT_PATH    = os.path.join(os.path.dirname(__file__), "out", "turd_selections.json")
LOG_PATH       = os.path.join(os.path.dirname(__file__), "out", "turd_search_log.txt")

EPS = 1e-4   # objective improvements below this are treated as noise


def _worker_init(highs_fallback=False):
    """Pool initializer: enable the search-mode approximations in each worker.

    Always searches at the highest milestone (SCIENCE_LEVEL = len(SCIENCE_PACK_ORDER),
    i.e. all science packs accessible) so the chosen TURD set is the one that wins
    at the endgame factory size — where decisions actually matter.

    Setting RECIPES_HIGHEST_TIER_ONLY=True here means the BASE variant cache
    built in this worker (on its first trial) uses the highest-tier-only filter,
    and every subsequent patched generation reuses that smaller base.

    HIGHS_FALLBACK defaults False for search workers — HIGHS is ~60s/solve and
    search trials just need the objective; ABNORMAL trials are treated as inf
    (skipped) which is much faster than retrying with HIGHS.  Pass True to
    rescue genuinely-problematic configs at the cost of search wall time.
    """
    import pyano_optimizer as opt
    opt._apply_science_level(len(opt.SCIENCE_PACK_ORDER))   # highest milestone
    opt.RECIPES_HIGHEST_TIER_ONLY = True   # search-mode approximation (already True at L≥2 baseline)
    opt.VERBOSE = False   # silences GLOP log_search_progress (writes via fd-1 past redirect_stdout)
    opt.HIGHS_FALLBACK = highs_fallback


def _worker_trial(selections):
    """Worker entry point.  Quietly evaluates one TURD selection set.
    Returns (objective, status_name, err).  +inf objective on non-OPTIMAL/FEASIBLE
    so caller can rank trials directly; status_name lets us distinguish ABNORMAL
    (solver instability, worth fixing) from INFEASIBLE (genuinely infeasible)."""
    import pyano_optimizer as opt
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            obj, status = opt.run_optimizer(turd_selections=selections,
                                            write_files=False, use_patched=True)
        except Exception as e:
            return float("inf"), "EXCEPTION", f"{e}"
    status_name = opt.STATUS_MAP.get(status, f"STATUS_{status}")
    if obj is None or status not in (opt.pywraplp.Solver.OPTIMAL, opt.pywraplp.Solver.FEASIBLE):
        return float("inf"), status_name, ""
    return obj, status_name, ""


def _evaluate_serial(trials):
    """Fallback for --workers 1: run trials in the parent process."""
    return [_worker_trial(t) for t in trials]


def search(n_workers, max_passes=None, highs_fallback=False):
    if not os.path.exists(TURD_DEFS_PATH):
        sys.exit(f"Missing {TURD_DEFS_PATH}.  Run turd_parser.py first.")
    with open(TURD_DEFS_PATH, encoding="utf-8") as f:
        turd_defs = json.load(f)
    master_techs = sorted(turd_defs.keys())

    log_fh = open(LOG_PATH, "w", encoding="utf-8")
    def log(msg):
        print(msg)
        log_fh.write(msg + "\n")
        log_fh.flush()

    import pyano_optimizer as opt
    science_level = len(opt.SCIENCE_PACK_ORDER)
    log(f"Loaded {len(master_techs)} TURDs.  Workers: {n_workers}.  "
        f"SCIENCE_LEVEL: {science_level} (highest milestone).  "
        f"HIGHS fallback: {'ON' if highs_fallback else 'off'}.")

    pool = (mp.Pool(n_workers, initializer=_worker_init, initargs=(highs_fallback,))
            if n_workers > 1 else None)
    if pool is None:
        # Serial path still benefits from the search approximations.
        _worker_init(highs_fallback)
    def evaluate(trials):
        if pool is None:
            return _evaluate_serial(trials)
        return pool.map(_worker_trial, trials)

    try:
        selections = {}

        # Baseline (single trial; warms up at least one worker)
        log(f"Baseline (all NOT_SELECTED)")
        t = time.time()
        baseline = evaluate([{}])
        best_obj, base_status, _ = baseline[0]
        log(f"  baseline objective = {best_obj:.6f}  status={base_status}  ({time.time()-t:.1f}s)")

        pass_idx = 0
        while True:
            pass_idx += 1
            log(f"\n=== Pass {pass_idx} ===")
            improved = False
            for mt in master_techs:
                sub_techs = list(turd_defs[mt]["sub_techs"].keys())
                options = [None] + sub_techs   # None = NOT_SELECTED
                current = selections.get(mt)

                # Build trial list (skip the current selection — already known).
                trials, trial_choices = [], []
                for choice in options:
                    if choice == current:
                        continue
                    trial = dict(selections)
                    if choice is None:
                        trial.pop(mt, None)
                    else:
                        trial[mt] = choice
                    trials.append(trial)
                    trial_choices.append(choice)

                t_mt = time.time()
                results = evaluate(trials)
                best_local, best_choice = best_obj, current

                for choice, (obj, status_name, err) in zip(trial_choices, results):
                    marker = ""
                    if obj + EPS < best_local:
                        marker = "  *"
                        best_local, best_choice = obj, choice
                    log(f"  pass{pass_idx} {mt:35s} {(choice or 'NOT_SELECTED'):28s}"
                        f" obj={obj:12.6f}  {status_name:10s}{marker}  {err}")
                log(f"    -> best={best_choice or 'NOT_SELECTED'}  "
                    f"obj={best_local:.6f}  "
                    f"({time.time()-t_mt:.1f}s for {len(trials)} trials)")

                if best_choice != current:
                    if best_choice is None:
                        selections.pop(mt, None)
                    else:
                        selections[mt] = best_choice
                    best_obj = best_local
                    improved = True
                    with open(RESULT_PATH, "w", encoding="utf-8") as f:
                        json.dump(selections, f, indent=2, sort_keys=True)
            log(f"=== Pass {pass_idx} done: obj = {best_obj:.6f}, improved = {improved} ===")
            if not improved:
                break
            if max_passes is not None and pass_idx >= max_passes:
                log(f"=== Stopping at pass cap (--max-passes {max_passes}) ===")
                break

        log(f"\nFinal selections ({len(selections)} chosen):")
        for mt in sorted(selections):
            log(f"  {mt} = {selections[mt]}")
        with open(RESULT_PATH, "w", encoding="utf-8") as f:
            json.dump(selections, f, indent=2, sort_keys=True)
        log(f"Wrote {RESULT_PATH}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        log_fh.close()

    # # Final verbose pass in the parent process: full (non-patched) generation
    # # with the highest-tier-only approximation OFF, so the reported objective
    # # and recipe choices are exact.  Writes the usual factory_summary/diagnostics.
    # import pyano_optimizer as opt
    # opt.RECIPES_HIGHEST_TIER_ONLY = False    # in case serial fallback turned it on

    print(f"\n\n=== Final optimizer pass (full regen, highest milestone, ε-targets, write outputs) ===\n")
    import pyano_optimizer as opt
    opt._apply_science_level(len(opt.SCIENCE_PACK_ORDER))   # match the level the search ran at
    opt.EPSILON_TARGETS = True    # final pass writes shadow prices via two-pass per-good ε
    opt.HIGHS_FALLBACK = False    # globally disabled while the HIGHS crash path is investigated
    opt.run_optimizer(turd_selections=selections, write_files=True, use_patched=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of worker processes (default 4; 1 = serial)")
    parser.add_argument("--max-passes", type=int, default=None,
                        help="Stop after this many coordinate-descent passes "
                             "(default: run until no improvement). Use --max-passes 1 "
                             "for a quick smoke test.")
    parser.add_argument("--highs-fallback", action="store_true",
                        help="Enable HIGHS in-process retry for GLOP ABNORMAL trials. "
                             "Default OFF: ABNORMAL trials are treated as inf (skipped) — "
                             "much faster.  Enable when you suspect a particular sub_tech is "
                             "being unfairly dropped due to numerical instability rather than "
                             "true infeasibility.")
    args = parser.parse_args()
    search(args.workers, args.max_passes, args.highs_fallback)
