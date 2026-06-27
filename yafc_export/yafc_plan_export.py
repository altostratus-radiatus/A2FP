"""yafc_plan_export.py — turn an optimizer/planner factory plan into a clean,
self-describing JSON that the C# YAFC importer (yafc-ce/CommandLineToolExample,
`import-plan` subcommand) deserializes into a viewable .yafc project.

This script lives in calculator/yafc_export/.  It READS the planner's output from
calculator/out/plan/ (shared with the optimizer/planner) and WRITES its own output to
calculator/yafc_export/out/ (alongside the importer's .yafc files + imbalance_report.txt).

Input  : ../out/plan/plan_level_<L>.json  (continuity plan; default)
         or ../out/plan/level_<L>.json     (--source level: the d=0 per-level optimum)
         These already carry, per active entry, the structured `build` loadout
         (crafter/modules/beacons/fuel) added to Variant.build in pyano_optimizer
         and threaded through pyano_planner._summarize_solution.

Output : yafc_export/out/yafc_project.json — one "page" per science level, one "row" per
         buildable recipe with its crafter, module/beacon loadout, pinned fuel, and
         physical building count (machines).  Non-buildable LP abstractions (lab,
         script-generators, tailings, fuel-group/temperature conversions) can't map
         to a Factorio recipe row, so they're listed under `unmapped` for visibility
         rather than silently dropped.

The C# side fixes each row's building count (fixedBuildings) and creates NO
production links, so YAFC shows the raw per-good surplus/deficit instead of trying
to force the optimizer's net=0 balance (which its own recipe data wouldn't reproduce
exactly).  See yafc_export/CLAUDE.md for the fuel + temperature handling rationale.

Paths are resolved relative to THIS file, so it works from any CWD.

Usage (from calculator/):
    python yafc_export/yafc_plan_export.py                 # ../out/plan/plan_level_*.json -> yafc_export/out/yafc_project.json
    python yafc_export/yafc_plan_export.py --source level  # use level_*.json (d=0 baseline) instead
    python yafc_export/yafc_plan_export.py --levels 2 5 8  # only these levels
    python yafc_export/yafc_plan_export.py --plan-dir DIR  # override the input plan dir
    python yafc_export/yafc_plan_export.py --out PATH      # explicit output JSON path
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

FORMAT = "yafc-plan-export"
VERSION = 1

# Paths relative to this file (calculator/yafc_export/), so CWD doesn't matter.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Planner output (shared with the optimizer/planner) — read-only here.
_DEFAULT_PLAN_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "out", "plan"))
# Exporter/importer output dir (yafc_export/out/) — yafc_project.json + .yafc + imbalance_report.txt.
_DEFAULT_OUT_DIR = os.path.join(_SCRIPT_DIR, "out")

# Matches pyano_optimizer._FUEL_GROUP_PREFIX (the abstract fuel-group good name prefix).
_FUEL_GROUP_PREFIX = "_fuel_group_"

# When splitting a fuel-group burner into one row per blend fuel, drop fuels below this energy
# share.  Keep it SMALL: a dropped fuel is NOT "absorbed by the rescale" (each kept split row is
# rescaled to its OWN share of the output), so dropping a member shorts the burner's primary output
# AND leaves the dropped fuel as a surplus.  At 0.01 this injected ~0.6%/burner errors across dozens
# of goods (the bulk of the small per-good imbalances in the export); 1e-4 keeps every meaningful
# blend member (residual <0.01%) at negligible row cost (max blend = 10 fuels, most are 1).
_MIN_FUEL_SHARE = 1e-4

# Same for temperature splits (drop produced-temperature shares below this).  Small for the same
# reason — a dropped temperature share shorts the consumer's output and leaves that temperature
# unconsumed.  (Temperature splits are rare, so this mostly never triggers.)
_MIN_TEMP_SHARE = 1e-4

# Mirrors pyano_optimizer.FLUID_TEMP_NO_SUBSTITUTE: fluids whose @T encodes enrichment/energy,
# not thermal temperature, so a higher temperature must NOT substitute for a lower one.  These
# consumers are pinned to their exact tagged temperature.
_NO_SUBSTITUTE = {"uf6"}

# Buildings below this many machines are rounding dust — keep them (a real row is a
# real row) but flag tiny ones so the C# side / user can prune if desired.
_TINY_MACHINES = 1e-6


def _representative_beacon(beacons):
    """Collapse the optimizer's diagonal AM/FM beacon set (one beacon per tier) to the
    single beacon TYPE that YAFC's ModuleTemplate supports.  `entities` is ordered
    strongest-first (AM5-FM5, AM4-FM4, ...), so [0] is the highest tier."""
    if not beacons:
        return None
    entities = beacons.get("entities") or []
    return {
        "count":  beacons.get("count", len(entities)),
        "module": beacons.get("module"),
        "entity": entities[0] if entities else None,
        # Total speed bonus from all beacons; importer matches it with one beacon type + N modules.
        "speed_bonus": beacons.get("speed_bonus"),
    }


def _split_temp(good):
    """'steam@250' -> ('steam', 250); non-temp goods -> None."""
    if "@" not in good:
        return None
    base, _, temp = good.rpartition("@")
    try:
        return base, int(temp)
    except ValueError:
        return None


def _allocate_temps(entries, fuel_temp_consumption=None):
    """Route produced fluid/heat temperatures to consumers to replicate the optimizer's FREE
    temperature downgrade (a higher temp satisfies a lower-min consumer).  A consumer whose demand
    spans more than one produced temperature is SPLIT across them (the caller turns the split into
    one row per temperature, ∝ that temperature's share — exactly like the fuel-blend split).

    Returns {var_id: {base: [(produced_temp_good, fraction), ...]}}, where the fractions are the
    portion of that base good's consumption in the row drawn from each produced temperature (they
    sum to 1, or to <1 in the rare case demand needs a hotter temperature than anything produced).

    This is what fixes steam/heat: the optimizer produces e.g. steam at 150/250/500/2000 and
    downgrades freely; YAFC tracks each temperature separately, so without routing the surplus-high /
    deficit-low split shows as an imbalance.  Routing each consumer to PRODUCED temperatures within
    the recipe's accepted range (`fluid_variants`), splitting when one temperature can't cover the
    demand, matches per-temperature consumption to production.

    `fuel_temp_consumption` ({fuel_good@temp: units/s}) is subtracted from supply first: goods burned
    via fuel groups (coke-oven-gas, steam, neutron) are consumed at the blend's exact temperatures by
    the fuel-split rows, so that supply isn't available to ingredient consumers."""
    supply = defaultdict(lambda: defaultdict(float))   # base -> temp -> produced rate
    # base -> [(var_id, min_temp, rate, accepted_temps|None)]; accepted=None => any produced >= min.
    consumers = defaultdict(list)
    for e in entries:
        vid = e.get("var_id")
        fv = e.get("fluid_variants") or {}
        for g, v in e.get("outputs", {}).items():
            bt = _split_temp(g)
            if bt and v > 0:
                supply[bt[0]][bt[1]] += v
        # Aggregate this row's demand per base (one temperature input per base in practice).
        per_base = {}                                  # base -> [min_temp, rate, accepted|None]
        for g, v in e.get("inputs", {}).items():
            bt = _split_temp(g)
            if not bt or v <= 0:
                continue
            base, t = bt
            variants = fv.get(g)
            if variants:                               # explicit recipe-ingredient variant list
                acc = {bt2[1] for bt2 in (_split_temp(x) for x in variants) if bt2}
            elif base in _NO_SUBSTITUTE:               # uf6: exact temperature only
                acc = {t}
            else:                                      # heat (entity energy) / fallback: any >= min
                acc = None
            cur = per_base.get(base)
            if cur is None:
                per_base[base] = [t, v, acc]
            else:                                      # same base twice in one recipe (rare)
                cur[0] = min(cur[0], t)
                cur[1] += v
                cur[2] = None if (acc is None or cur[2] is None) else (cur[2] | acc)
        for base, (t, rate, acc) in per_base.items():
            consumers[base].append((vid, t, rate, acc))

    # Reserve the fuel-group consumption (it draws specific produced temperatures via the fuel split).
    for fuel_good, units in (fuel_temp_consumption or {}).items():
        bt = _split_temp(fuel_good)
        if bt and units > 0:
            supply[bt[0]][bt[1]] = supply[bt[0]].get(bt[1], 0.0) - units

    assign = defaultdict(dict)
    for base, cons in consumers.items():
        remaining = {t: a for t, a in supply.get(base, {}).items() if a > 1e-9}
        if not remaining:
            continue
        # Most-constrained first (highest min temp, then largest demand) so a high-min consumer
        # claims scarce hot supply before broad low-min demand soaks up everything.
        for vid, min_t, rate, acc in sorted(cons, key=lambda x: (-x[1], -x[2])):
            if rate <= 1e-12:
                continue
            cands = sorted(t for t in remaining
                           if remaining[t] > 1e-9 and (t in acc if acc is not None else t >= min_t))
            allocs, need = [], rate
            for t in cands:                            # coolest acceptable first (natural downgrade)
                if need <= 1e-9:
                    break
                take = min(remaining[t], need)
                allocs.append((t, take))
                remaining[t] -= take
                need -= take
            if allocs:
                assign[vid][base] = [(f"{base}@{t}", take / rate) for t, take in allocs]
    return assign


def _primary_output(entry):
    """The largest-rate output good of this row, as {good, rate}, or None.  The importer rescales
    each row's fixedBuildings so YAFC reproduces this rate."""
    outs = entry.get("outputs") or {}
    g = max(outs, key=outs.get) if outs else None
    if g is None or outs[g] <= 0:
        return None
    return {"good": g, "rate": outs[g]}


def _rows_from_entry(entry, fuel_group_blend, turd_effects, temp_assign):
    """Map one plan active-entry to one or more YAFC rows, or None if it isn't a buildable recipe.

    A row is split into the CROSS PRODUCT of its independent "axes", each axis a way the optimizer's
    single abstract machine must be realised as several real YAFC machines (one fuel / one
    temperature per machine), with buildings ∝ the product of the per-axis shares:
      • fuel axis  — a burner drawing from a fuel GROUP becomes one row per fuel in the blend,
        ∝ that fuel's energy share (YAFC takes one fuel per machine).
      • temperature axes — a fluid/heat consumer whose demand spans several produced temperatures
        becomes one row per temperature, ∝ that temperature's share (YAFC takes one temperature
        variant per ingredient / one heat-fuel temperature per machine).
    This reproduces the optimizer's fuel MIX and free temperature DOWNGRADE exactly with real
    fuels/temperatures, so every fuel/temperature good is consumed at the optimizer's rate and the
    goods balance — no synthetic fuels, no blend-average, no surplus-high/deficit-low temperature."""
    build = entry.get("build")
    if not build:
        return None
    primary = _primary_output(entry)
    common = {
        "recipe":      entry["recipe"],
        "crafter":     build.get("crafter"),
        "modules":     build.get("modules") or [],
        "beacon":      _representative_beacon(build.get("beacons")),
        # Net hidden-TURD-beacon bonus, matched to the real module by the importer.
        "turd_effect": turd_effects.get(build.get("crafter")),
        "var_id":      entry.get("var_id"),
    }
    machines = entry.get("machines", 0.0)

    # --- Build the split axes.  Each axis is a list of (apply_fn, share); apply_fn mutates a row. ---
    axes = []   # list of [ (share, fuel_or_None, {base: temp_good}_or_{}), ... ]

    # Fuel axis (only for fuel-GROUP burners; a generator with a pinned fuel keeps build.fuel).
    grp = next((g for g in entry.get("inputs", {}) if g.startswith(_FUEL_GROUP_PREFIX)), None)
    blend = fuel_group_blend.get(grp) if grp else None
    total = sum(v for v in blend.values() if v > 0) if blend else 0.0
    if total > 0 and not build.get("fuel"):
        fuel_axis = [(energy / total, fuel, {})
                     for fuel, energy in sorted(blend.items(), key=lambda x: -x[1])
                     if energy / total >= _MIN_FUEL_SHARE]
        if fuel_axis:
            axes.append(fuel_axis)

    # Temperature axes — one per base good the allocator routed (each may be one or several temps).
    for base, parts in (temp_assign.get(entry.get("var_id")) or {}).items():
        temp_axis = [(frac, None, {base: temp_good})
                     for temp_good, frac in parts if frac >= _MIN_TEMP_SHARE]
        if temp_axis:
            axes.append(temp_axis)

    # --- Cross-product the axes into concrete rows. ---
    combos = [(1.0, None, {})]   # (share, fuel, fluids)
    for axis in axes:
        combos = [(s * a_s, a_fuel if a_fuel is not None else fuel, {**fluids, **a_fl})
                  for (s, fuel, fluids) in combos for (a_s, a_fuel, a_fl) in axis]

    default_fuel = build.get("fuel")
    rows = []
    for share, fuel, fluids in combos:
        rows.append({**common,
                     "fuel":      fuel if fuel is not None else default_fuel,
                     "fluids":    fluids,
                     "buildings": machines * share,
                     "target":    ({"good": primary["good"], "rate": primary["rate"] * share}
                                   if primary else None)})
    return rows


def _page_from_record(rec, level):
    """Build one export page (= one ProductionTable) from a plan_level/level record."""
    fuel_group_blend = rec.get("fuel_group_blend") or {}
    turd_effects = rec.get("turd_effects") or {}
    temp_assign = _allocate_temps(rec.get("active", []), rec.get("fuel_temp_consumption"))
    rows, unmapped = [], []
    for entry in rec.get("active", []):
        emitted = _rows_from_entry(entry, fuel_group_blend, turd_effects, temp_assign)
        if emitted is None:
            unmapped.append({
                "var_id":   entry.get("var_id"),
                "recipe":   entry.get("recipe"),
                "machines": entry.get("machines", 0.0),
                "reason":   "no build info (lab / script-generator / tailings / abstraction)",
            })
            continue
        for row in emitted:
            if row["buildings"] <= _TINY_MACHINES:
                row["tiny"] = True
            rows.append(row)
    rows.sort(key=lambda r: -r["buildings"])
    return {
        "name":          f"L{level}",
        "level":         level,
        "research_rate": rec.get("research_rate"),
        # Real goods burned as fuel (the importer flags these so fuel-driven imbalances are
        # distinguishable from genuine ones — see notes on fuel handling).
        "fuel_goods":    rec.get("fuel_goods") or [],
        # Project-wide productivity to reproduce what the optimizer baked into outputs; the
        # importer applies these to each per-level .yafc file's project settings so mined /
        # tech-productivity goods (sand, soil, ...) balance instead of showing huge surplus.
        "mining_productivity":      rec.get("yafc_mining_productivity") or 0.0,
        "productivity_tech_levels": rec.get("yafc_productivity_tech_levels") or {},
        "rows":          rows,
        "unmapped":      unmapped,
    }


def _discover_levels(plan_dir, prefix):
    levels = []
    for path in glob.glob(os.path.join(plan_dir, f"{prefix}_*.json")):
        m = re.search(rf"{re.escape(prefix)}_(\d+)\.json$", os.path.basename(path))
        if m:
            levels.append(int(m.group(1)))
    return sorted(levels)


def build_export(plan_dir, source="plan_level", levels=None):
    prefix = source  # "plan_level" or "level"
    if levels is None:
        levels = _discover_levels(plan_dir, prefix)
    if not levels:
        raise SystemExit(
            f"No {prefix}_*.json found in {plan_dir}. "
            f"Run pyano_planner.py first (or pass --source level / --levels)."
        )

    pages, missing = [], []
    for L in levels:
        path = os.path.join(plan_dir, f"{prefix}_{L}.json")
        if not os.path.exists(path):
            missing.append(L)
            continue
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
        if rec.get("status") not in (None, "OK"):
            missing.append(L)
            continue
        pages.append(_page_from_record(rec, L))

    return {
        "format":  FORMAT,
        "version": VERSION,
        "source":  prefix,
        "pages":   pages,
        "missing": missing,
    }


def main():
    ap = argparse.ArgumentParser(description="Export an optimizer factory plan as a YAFC-importable JSON.")
    ap.add_argument("--plan-dir", default=_DEFAULT_PLAN_DIR,
                    help="planner output dir holding plan_level_*.json / level_*.json "
                         "(default: calculator/out/plan, relative to this script)")
    ap.add_argument("--source", choices=("plan_level", "level"), default="plan_level",
                    help="which per-level files to read (default plan_level = continuity plan)")
    ap.add_argument("--levels", type=int, nargs="+", default=None,
                    help="only export these science levels (default: all found)")
    ap.add_argument("--out", default=None,
                    help="output JSON path (default: calculator/yafc_export/out/yafc_project.json)")
    args = ap.parse_args()

    export = build_export(args.plan_dir, source=args.source, levels=args.levels)
    out_path = args.out or os.path.join(_DEFAULT_OUT_DIR, "yafc_project.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(export, fh, indent=1)

    n_rows = sum(len(p["rows"]) for p in export["pages"])
    n_unmapped = sum(len(p["unmapped"]) for p in export["pages"])
    print(f"Wrote {out_path}")
    print(f"  pages={len(export['pages'])}  rows={n_rows}  unmapped={n_unmapped}"
          + (f"  missing-levels={export['missing']}" if export["missing"] else ""))


if __name__ == "__main__":
    main()
