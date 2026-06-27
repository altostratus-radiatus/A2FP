"""Subprocess helper for HIGHS fallback.  Reads pickled LP inputs from argv[1],
solves with HIGHS as the primary solver (no GLOP first → no row-index conflict),
writes the result to argv[2].

Communication format (pickle):
  input  = {variants, lp_produced, lp_consumed, per_good_eps, default_eps,
            disposal_goods, critical_orphan_goods, production_targets}
  output = {status, obj, flows, duals, orphan_slacks}
"""
import sys, os, pickle
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYANO_LP_SOLVER"] = "HIGHS"

import pyano_optimizer as P
from ortools.linear_solver import pywraplp

# Variant pickles created in the parent (running pyano_optimizer.py as __main__)
# carry class refs like __main__.Variant.  Here __main__ is this helper, so make
# pyano_optimizer's symbols available under __main__ for pickle resolution.
import __main__
for _name in ("Variant",):
    setattr(__main__, _name, getattr(P, _name))

# Suppress OR-Tools / HIGHS C++ stdout chatter AFTER imports.  HIGHS can emit
# hundreds of MB of solution dumps that overflow the parent's pipe buffer.
# Done after imports so import errors propagate normally to the parent for
# debugging.  fd-2 (stderr) is kept open — caught exceptions write to .err file.
_devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull, 1)
os.close(_devnull)


def main():
    fin_path = sys.argv[1]
    fout_path = sys.argv[2]
    with open(fin_path, "rb") as f:
        payload = pickle.load(f)

    P.PRODUCTION_TARGETS = payload["production_targets"]

    result = P._do_build_and_solve(
        payload["variants"],
        set(payload["lp_produced"]),
        set(payload["lp_consumed"]),
        per_good_eps=payload["per_good_eps"],
        default_eps=payload["default_eps"],
        verbose=False,
        disposal_goods=frozenset(payload["disposal_goods"]),
        critical_orphan_goods=frozenset(payload["critical_orphan_goods"]),
        allow_highs_fallback=False,
    )
    solver, flow, cons, orph, status = result
    feasible = status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)

    out = {
        "status": int(status),
        "obj": float(solver.Objective().Value()) if feasible else None,
        "n_vars": solver.NumVariables(),
        "n_cons": solver.NumConstraints(),
        "flows": {vid: flow[vid].solution_value() for vid in flow} if feasible else {},
        # cons façade needs dual_value/lb/ub — pack all three even when infeasible
        # so downstream diagnostics that just inspect bounds (e.g. classifying
        # byproducts via c.ub() > 1e30) keep working.
        "cons_data": {g: {"dual": cons[g].dual_value() if feasible else 0.0,
                          "lb":   cons[g].lb(),
                          "ub":   cons[g].ub()}
                      for g in cons},
        "orphan_slacks": ({g: orph[g].solution_value() for g in orph}
                          if feasible else {}),
    }
    with open(fout_path, "wb") as f:
        pickle.dump(out, f)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Surface failures via exit code; stderr is redirected away.
        with open(sys.argv[2] + ".err", "w") as f:
            import traceback
            f.write(traceback.format_exc())
        sys.exit(1)
