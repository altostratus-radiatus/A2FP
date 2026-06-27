"""Multi-milestone factory planner — turns the per-level LP optima into a single
build plan that minimises *player time*, trading build/rebuild effort against
time spent waiting for research.

Model (see factorio/calculator/CLAUDE.md and the design discussion):
  - The factory is a DAG of per-good "build blocks".  Each block produces one good
    via a structure sigma.  For now sigma = the RECIPE alone (see structure_key):
    crafter mk-tier and module choice are free / plannable, and beacons are pre-picked
    per level by the optimizer, so the only planner-visible rebuild is a recipe change.
  - Cost split (per Variant.cost_* fields): capital = logistics+size+mods+port
    (one-time build effort); operating = raw (ongoing, but rate-invariant — total
    raw to clear a milestone is fixed, and ~0 under PyBlock).
  - Research rate R_L is a decision, not a constant.  Player time at a level =
    effort (~ capital, grows with R_L) + wait (= W_L / R_L).  Minimising
    alpha*capital*R + beta*W/R gives the EOQ optimum
        R_L* = sqrt( GAMMA * W_L / c_L^eff ),     GAMMA = beta/alpha
    so R_L differs per level (small early, large late), made monotonic by the
    expand-only capacity constraint.

This file currently implements stage 1: the per-level precompute/archive plus a
churn report that quantifies how much *real* recipe/structure change there is
between milestones (the thing a rebuild-minimising plan must target).
"""
import io
import os
import re
import sys
import json
import tempfile
import subprocess
import contextlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyano_optimizer as po

# Silence all optimizer output when called from the planner.
# VERBOSE=False prevents GLOP from enabling log_search_progress (C-level stdout).
# _run_silent captures the remaining Python print() calls via redirect_stdout.
po.VERBOSE = False

# P5 lab-layout frontier path (None => legacy single density).  Set in main()
# from --lab-frontier; carried into the subprocess workers via each req dict so
# the proactive path's fresh processes load it too.
_LAB_FRONTIER_PATH = None


def _run_silent(*args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return po.run_optimizer(*args, **kwargs)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "plan")

# --- planner configuration -------------------------------------------------
GAMMA    = 0.0125    # time-vs-effort weight (beta/alpha): higher => bigger/faster builds
W_CAP    = 5.0    # endgame: count this many "levels" of infinite research as W_L
N_LEVELS = 12     # science levels 0..N_LEVELS-1

_FLOW_EPS = 1e-12

# var_id prefixes for LP abstractions that are not buildable machines and whose
# auto-generated names are not stable across milestones — excluded from the
# structure analysis (but still solved in the LP).
_ABSTRACT_PREFIXES = ("_fuel_conv", "temp-conv")

# Level-independent globals cached lazily from the loaded data (see
# _ensure_data_globals); None = not yet known.
#   _PROD_MODULE_NAMES — module names with baseProductivity > 0 (the only modules
#       that count as a real structural change).
#   _ALL_CRAFTER_NAMES — every crafter name in the data, for stable tier-family
#       detection (so bare-name implicit-tier-1 crafters resolve consistently).
_PROD_MODULE_NAMES = None
_ALL_CRAFTER_NAMES = None


def crafter_family(name, crafter_names=None):
    """Collapse a crafter's tier so a free in-game tier upgrade is not seen as a
    rebuild.  Delegates to the optimizer's _crafter_tier_key, which recognizes
    -mkNN, -N dash tiers, and bare-name-implicit-tier-1 families; a name with no
    recognized tier pattern maps to itself (its own family).

    Uses the full, level-independent crafter set (_ALL_CRAFTER_NAMES) for tier
    detection so the implicit-tier-1 bare-name case (e.g. 'botanical-nursery', which
    has -mk02/03 siblings but no -mk01) resolves to the SAME family at every level —
    the per-level accessible set would miss the siblings early on and split it."""
    if not name:
        return name
    names = _ALL_CRAFTER_NAMES if _ALL_CRAFTER_NAMES is not None else crafter_names
    fam = po._crafter_tier_key(name, names)[0]
    return fam or name


_MODULE_TIER_RE = re.compile(r"-mk\d+$", re.IGNORECASE)
_DESC_SLOT_RE = re.compile(r"^(\d+x)(.+)$")

def _ensure_data_globals(data):
    """Cache the productivity-module names and the full crafter-name set from the
    loaded data.  Speed, efficiency, and the animal/plant modules (fawogae, moss,
    fish, vrauks, … — the creature/plant modules in plantations/paddocks/farms) all
    have baseProductivity == 0 and are therefore NOT structural — they only change
    crafter speed / fuel use, like a free tier swap.  The full crafter set is needed
    so _crafter_tier_key sees mk-siblings regardless of per-level accessibility."""
    global _PROD_MODULE_NAMES, _ALL_CRAFTER_NAMES
    if data is None:
        return
    if _PROD_MODULE_NAMES is None:
        _PROD_MODULE_NAMES = frozenset(
            m["name"] for m in data.get("modules", []) if (m.get("baseProductivity") or 0) > 0)
    if _ALL_CRAFTER_NAMES is None:
        _ALL_CRAFTER_NAMES = frozenset(c["name"] for c in data.get("crafters", []))


def _normalize_descriptor(descriptor):
    """DORMANT: structure_key currently normalizes to recipe-only, so this is not on
    the active path — kept (with crafter_family / _ensure_data_globals) as the re-enable
    hook for module/beacon structure.  See structure_key for why it is disabled for now.

    Reduce the var_id's module/beacon segment to its rebuild-relevant content.
    A '{slots}x{module}' segment is kept only if {module} is a PRODUCTIVITY module
    (productivity modules change the ratios of buildings within a chain, so they ARE
    structural); speed / efficiency / animal-plant modules are dropped (free, like a
    crafter-tier upgrade).  Beacon segments ('5Dbeacons', where D=diet beacon vs
    R=regular) are kept — beacons usually force a rebuild.  Before the module set is
    known, fall back to stripping just the -mkNN tier so behaviour stays sane."""
    if not descriptor:
        return descriptor
    prod = _PROD_MODULE_NAMES
    out = []
    for part in descriptor.split("|"):
        m = _DESC_SLOT_RE.match(part)
        if not m:
            out.append(part)                      # beacon segment — structural, keep
        elif prod is None:
            out.append(m.group(1) + _MODULE_TIER_RE.sub("", m.group(2)))   # fallback
        elif m.group(2) in prod:
            out.append(part)                      # productivity module — structural, keep
        # else: speed / efficiency / animal-plant module — drop the segment
    return "|".join(out)


def structure_key(v, crafter_names=None):
    """The rebuild-relevant identity of a variant.  For NOW this is the RECIPE ALONE,
    returned as a (recipe, "", "") tuple so the crafter/descriptor slots — and every
    downstream key built from them — keep their shape and can be re-populated later.

    Why recipe-only — i.e. what is deliberately NOT a distinct structure here:
      - Crafter mk-tier: a free in-game upgrade (always was excluded).
      - Crafter family: effectively fixed by the recipe's crafting category, so it
        adds no granularity over the recipe.
      - Productivity modules: they shift building ratios within a chain, but the
        planner already reports the max building count per step at every level, so the
        player can plan around the ratio shift — it is not a separate build.
      - Beacons: a beacon swap WOULD be a real rebuild, but variant generation only
        ever emits the single best beacon available at each science level, so the
        planner can never actually choose between (say) a no-beacon and a diet-beacon
        build — that choice is already made upstream in the optimizer.  Distinguishing
        beacon tiers here would therefore be meaningless.

    recipe comes from the typed field when present, else from the var_id."""
    parts = v.var_id.split("|")
    recipe = v.recipe_name or (parts[0] if parts else v.var_id)
    return (recipe, "", "")


def _make_continuity_hook(prev_keys, discount):
    """Build a pre_solve_hook that discounts the objective of variants whose
    structure was active at the previous milestone, so the LP breaks ties toward
    reusing the existing build instead of an equal-cost alternative (spurious
    churn).  The discount is tiny — it only flips near-tied choices, never
    overrides a real cost difference.  Cost-breakdown fields are untouched, so the
    reported capital/operating split is unaffected."""
    factor = 1.0 - discount

    def hook(variants):
        cnames = {v.crafter_name for v in variants if v.crafter_name}
        for v in variants:
            if structure_key(v, cnames) in prev_keys:
                v.obj *= factor

    return hook


def _rescale_record(rec, R_L):
    """Return a DISPLAY copy of a per-level record expressed at research production
    = R_L instead of the LP solve rate.  The LP is linear-homogeneous, so this is
    exact: flows / capital / operating scale by R_L / solve_rate.  Each active entry
    also gets:
      - `machines`: physical crafter count = flow * et;
      - `outputs` / `inputs` expressed as ACTUAL rates (per-run amount * flow,
        units/s), not per single recipe cycle.
    Per-unit quantities (c_per_research, W_L, R_eoq) are rate-invariant, left as-is.
    Only written to file — the planner's in-memory records keep per-cycle amounts."""
    if rec.get("status") != "OK":
        return rec
    sr = rec.get("research_rate") or 0.0
    f = (R_L / sr) if sr else 0.0
    active = []
    for e in rec.get("active", []):
        flow = e["flow"] * f
        active.append({
            **e,
            "flow": flow,
            "machines": flow * e.get("et", 1.0),
            "capital": e["capital"] * f,
            "operating": e["operating"] * f,
            "outputs": {g: amt * flow for g, amt in e["outputs"].items()},
            "inputs": {g: amt * flow for g, amt in e["inputs"].items()},
        })
    out = dict(rec)
    out["research_rate"] = R_L
    out["_scaled_from_rate"] = sr
    out["total_capital"] = rec.get("total_capital", 0.0) * f
    out["total_operating"] = rec.get("total_operating", 0.0) * f
    out["active"] = sorted(active, key=lambda e: -e["machines"])
    # fuel_temp_consumption is an absolute rate (units/s) the exporter subtracts from the
    # (also rate-scaled) per-temperature supply, so it must scale with R_L too.  (fuel_group_blend
    # is used only for energy RATIOS, which are scale-invariant, so it is left unscaled.)
    if rec.get("fuel_temp_consumption"):
        out["fuel_temp_consumption"] = {g: a * f for g, a in rec["fuel_temp_consumption"].items()}
    return out


def _build_goods_raw(sol):
    """Extract per-good supply/demand (at LP solve rate) and shadow prices from sol.
    Returns (goods_dict, shadow_dict) where:
      goods_dict[good] = {"supply": {var_id: rate}, "demand": {var_id: rate}}
      shadow_dict[good] = dual_value  (rate-invariant — see note in write call)
    """
    flow_vars = sol["flow_vars"]
    variants  = sol["variants"]
    var_by_id = {v.var_id: v for v in variants}
    goods: dict = defaultdict(lambda: {"supply": {}, "demand": {}})
    for var_id, fvar in flow_vars.items():
        f = fvar.solution_value()
        if f <= _FLOW_EPS:
            continue
        v = var_by_id[var_id]
        for g, a in v.outputs.items():
            goods[g]["supply"][var_id] = a * f
        for g, a in v.inputs.items():
            goods[g]["demand"][var_id] = a * f
    shadow = {g: c.dual_value() for g, c in sol["constraints"].items()
              if abs(c.dual_value()) > 1e-9}
    return dict(goods), shadow


def _write_goods_file(raw_item, R_L, path):
    """Write a goods_*.json file from a raw_item produced by _build_goods_raw.
    Rescales supply/demand rates by R_L / solve_rate.  Shadow prices are
    rate-invariant (∂cost/∂production — numerator and denominator both scale
    by R_L/solve_rate, so the ratio is unchanged) and written as-is."""
    solve_rate = raw_item.get("solve_rate") or 0.0
    f = (R_L / solve_rate) if solve_rate else 1.0
    goods_raw = raw_item["goods"]
    out_goods = {}
    for g, d in goods_raw.items():
        out_goods[g] = {
            "supply": {vid: rate * f for vid, rate in d["supply"].items()},
            "demand": {vid: rate * f for vid, rate in d["demand"].items()},
        }
    result: dict = {"research_rate": R_L, "goods": out_goods}
    shadow = raw_item.get("shadow")
    if shadow:
        result["shadow_prices"] = dict(sorted(shadow.items(), key=lambda x: -x[1]))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)




def _summarize_solution(sol, level, obj, gamma=GAMMA, w_cap=W_CAP):
    """Build a per-level record from a returned solver solution: active structures
    with the capital/operating split, research rate, W_L, the EOQ rate estimate,
    and any orphan-supplied goods (those the variant set fails to produce, covered
    by penalised phantom supply — non-empty signals a structurally incomplete set,
    e.g. a fixed-structure plan missing a producer)."""
    flow_vars = sol["flow_vars"]
    variants = sol["variants"]
    data = sol["data"]
    crafter_names = sol["accessible_crafters"]
    research_good = getattr(po, "RESEARCH_GOOD", "research")
    _ensure_data_globals(data)   # keeps the prod-module / crafter caches warm for the
                                 # dormant descriptor path (structure_key is recipe-only)

    rate = 0.0
    tot_cap = tot_op = 0.0
    active = []
    fuel_group_blend = defaultdict(lambda: defaultdict(float))  # _fuel_group_N -> {fuel_good: rate}
    # Real fuel consumed (UNITS/s, not MJ) per temperature-tagged fuel good, summed over the
    # active fuel-conversion abstractions.  The YAFC exporter subtracts this from per-temperature
    # supply before routing INGREDIENT temperatures, so a good consumed BOTH as a fuel-group fuel
    # and as a recipe ingredient (coke-oven-gas, steam, neutron) balances per temperature.
    fuel_temp_consumption = defaultdict(float)                  # fuel_good (e.g. 'coke-oven-gas@250') -> units/s
    # Acceptable produced temperature variants per fluid ingredient, looked up from the recipe
    # data by name — exactly YAFC's ingredient.variants (respects the recipe's temperatureMin/Max),
    # so the exporter can route each consumer only to a temperature the recipe actually accepts.
    recipes_by_name = {r["name"]: r for r in
                       ((data.get("recipes") or []) + (data.get("mechanics") or []))}
    for v in variants:
        fv = flow_vars.get(v.var_id)
        f = fv.solution_value() if fv is not None else 0.0
        if f <= _FLOW_EPS:
            continue
        rate += f * v.outputs.get(research_good, 0.0)
        # Record the fuel-group blend (which real goods are burned, and how much) from the
        # active fuel-conversion abstractions BEFORE they're skipped below.  The YAFC exporter
        # uses it to (a) flag fuel goods and (b) give each burner its dominant real fuel, since
        # YAFC can't mix fuels per the optimizer's fuel-group abstraction.
        if v.var_id.startswith("_fuel_conv"):
            grp = next((g for g in v.outputs if g.startswith(po._FUEL_GROUP_PREFIX)), None)
            if grp:
                energy = v.outputs[grp] * f      # MJ/s this conversion contributes to the group
                for fg in v.inputs:              # the real fuel burned (one input per conv)
                    fuel_group_blend[grp][fg] += energy
                    if "@" in fg:                # temperature-tagged fuel: track UNITS/s burned
                        fuel_temp_consumption[fg] += v.inputs[fg] * f
        # Skip LP abstractions: fuel-group conversions (_fuel_conv_N — the group
        # NUMBER is recomputed arbitrarily per level, so it is not a stable identity
        # and conflates solid/liquid fuels across levels) and temperature
        # downgrades (no-ops in game).  They stay in the LP solve (the optimizer
        # needs them) but are not buildable structures, so they are excluded from
        # the structure analysis and the capital totals.
        if v.var_id.startswith(_ABSTRACT_PREFIXES):
            continue
        # Capital/operating sum ONLY buildable-variant cost fields.  The DISPOSAL_PENALTY
        # and ORPHAN_PENALTY live on slack columns (not in `variants`), so they are
        # structurally excluded here — a good being dumped or phantom-supplied never adds
        # to the reported build cost.  (penalty_total below is reported separately so the
        # raw LP objective can be decomposed.)
        capital = f * (v.cost_logistics + v.cost_size + v.cost_mods + v.cost_port)
        operating = f * v.cost_raw
        tot_cap += capital
        tot_op += operating
        recipe, fam, descriptor = structure_key(v, crafter_names)
        # Per fluid INGREDIENT, the produced temperatures the recipe accepts (== YAFC's
        # ingredient.variants).  Lets the exporter route/split each consumer only to a
        # temperature within the recipe's range.  Heat (an entity energy source, not a recipe
        # ingredient) is absent here and routed by ">= min" in the exporter.
        rdef = recipes_by_name.get(v.recipe_name)
        fluid_variants = {}
        pool_to_real = {}      # tpool|... synthetic good -> the recipe's real fluid ingredient good
        if rdef:
            for ing in rdef.get("ingredients", []):
                g = ing.get("goods")
                if g and "@" in g and ing.get("goodsType") == "Fluid":
                    fluid_variants[g] = list(ing.get("variants") or [g])
                spec = po._fluid_pool_spec(ing)
                if spec:
                    pool_to_real[spec[0]] = ing["goods"]
        active.append({
            "var_id": v.var_id, "recipe": recipe, "crafter_family": fam,
            "descriptor": descriptor, "flow": f, "et": v.et,
            "capital": capital, "operating": operating,
            # Full crafter/module/beacon/fuel loadout for the YAFC project exporter
            # (None for lab / script-generator / tailings rows that aren't buildable recipes).
            "build": v.build,
            "outputs": {g: a for g, a in v.outputs.items()},
            # The LP routes multi-temperature fluid ingredients through synthetic acceptance
            # pools (tpool|...); map them back to the recipe's real ingredient good so the
            # exporter's temperature router (which keys on fluid_variants) sees real goods.
            "inputs": {pool_to_real.get(g, g): a for g, a in v.inputs.items()},
            "fluid_variants": fluid_variants,
        })

    finite_work, inf_per_level = po.milestone_research_work(data["technologies"])
    W = finite_work if finite_work > _FLOW_EPS else inf_per_level * w_cap
    # capital is homogeneous in the solve rate, so c_per_research is rate-invariant.
    c_per_research = tot_cap / rate if rate > _FLOW_EPS else None
    r_eoq = (gamma * W / c_per_research) ** 0.5 if (c_per_research and c_per_research > 0) else None

    # Slack penalties — surfaced and EXCLUDED from cost.  orphan_supplied = goods phantom-
    # supplied (no producer); disposal_dumped = goods overproduced/dumped at penalty.  Their
    # objective contribution (penalty_total) is computed so the raw LP objective can be split
    # into real cost (capital+operating) vs penalty; capital/operating already exclude it.
    orphan_supplied = {}
    orphan_penalty = 0.0
    for g, slk in (sol.get("orphan_slacks") or {}).items():
        val = slk.solution_value()
        if val > _FLOW_EPS:
            orphan_supplied[g] = val
            orphan_penalty += val * po.ORPHAN_PENALTY
    disposal_dumped = {}
    disposal_penalty = 0.0
    _solver = sol.get("solver")
    for g, slk in (getattr(_solver, "_disposal_slacks", {}) or {}).items():
        val = slk.solution_value()
        if val > _FLOW_EPS:
            disposal_dumped[g] = val
            disposal_penalty += val * po.DISPOSAL_PENALTY
    penalty_total = orphan_penalty + disposal_penalty
    objective_real = (obj - penalty_total) if obj is not None else None

    # Fuel summary for the YAFC exporter (rate-invariant — set membership + argmax — so it
    # survives _rescale_record unchanged).  fuel_goods = every real good burned as fuel;
    # fuel_group_dominant = the single fuel each _fuel_group_N consumed the most of.
    fuel_goods = sorted({fg for blend in fuel_group_blend.values() for fg in blend})
    fuel_group_dominant = {grp: max(blend, key=blend.get)
                           for grp, blend in fuel_group_blend.items() if blend}

    # YAFC productivity settings to reproduce the productivity the optimizer BAKES INTO OUTPUTS
    # (mining + finite-tech changeRecipeProductivity — see pyano_optimizer make_recipe_variant /
    # load_data).  These are project-WIDE in YAFC, so the exporter emits one .yafc per level.
    # Reproduced two ways, matching YAFC's RecipeParameters.CalculateParameters:
    #   • usesMiningProductivity recipes  → settings.miningProductivity (0.1 / reachable tier)
    #   • other recipes' technologyProductivity → settings.productivityTechnologyLevels (per tech)
    # Setting each reachable mining/pumping-productivity tier tech to level 1 sums to the same
    # total the optimizer applied (bonus x tier).  turd-* techs are excluded (the optimizer
    # handles TURD productivity as a hidden module bonus YAFC cannot represent — irreducible).
    reachable = po.compute_reachable_techs(data["technologies"])
    if po.RESEARCHED_TECHNOLOGIES:
        _all_tech = {t["name"] for t in data["technologies"]}
        reachable |= {t for t in po.RESEARCHED_TECHNOLOGIES if t in _all_tech}
    mining_tier = sum(1 for t in reachable if t.startswith("mining-productivity-"))
    yafc_mining_productivity = 0.1 * mining_tier
    yafc_productivity_tech_levels = {
        t["name"]: 1 for t in data["technologies"]
        if t["name"] in reachable and not t["name"].startswith("turd-")
        and t.get("changeRecipeProductivity")
    }

    return {
        "level": level, "status": "OK", "objective": obj,
        "objective_real": objective_real, "penalty_total": penalty_total,
        "research_rate": rate, "total_capital": tot_cap, "total_operating": tot_op,
        "c_per_research": c_per_research,
        "W_finite": finite_work, "W_infinite_per_level": inf_per_level, "W_L": W,
        "R_eoq": r_eoq, "n_active": len(active), "active": active,
        "orphan_supplied": orphan_supplied, "disposal_dumped": disposal_dumped,
        "fuel_goods": fuel_goods, "fuel_group_dominant": fuel_group_dominant,
        # Full per-group energy blend {group: {fuel: MJ/s}} so the exporter can SPLIT each fuel-group
        # burner into one row per fuel (proportional to energy share) — exactly reproducing the
        # optimizer's fuel mix with real temperatures, instead of approximating with one fuel.
        "fuel_group_blend": {g: dict(b) for g, b in fuel_group_blend.items()},
        # {fuel_good@temp: units/s} burned via fuel groups — exporter reserves this from
        # per-temperature supply before routing ingredient temperatures (co-consumed goods).
        "fuel_temp_consumption": dict(fuel_temp_consumption),
        "yafc_mining_productivity": yafc_mining_productivity,
        "yafc_productivity_tech_levels": yafc_productivity_tech_levels,
        # {crafter: [speed, prod, cons]} net hidden-TURD-beacon module bonus, so the exporter/
        # importer recreate module-effects TURDs via the hidden-beacon-turd (the importer matches
        # these values to the real module item).  Set by po.apply_turd_selections this solve.
        "turd_effects": {c: list(v) for c, v in (getattr(po, "_LAST_TURD_EFFECTS", {}) or {}).items()},
    }


def _make_fixed_structure_hook(allowed_structs):
    """pre_solve_hook that filters the variant list in place to the allowed set:
    every TURD-invariant infrastructure variant (lab, fuel-conv, fluid-temp,
    tailings-pond, script-gen — recipe_name is None, no recipe choice) is kept, plus
    any recipe variant whose structure_key is in allowed_structs.  This pins the
    LP to a fixed recipe/crafter/module choice per good, leaving only flow scaling
    and the free crafter/module tier choice within each structure."""
    def hook(variants):
        cnames = {v.crafter_name for v in variants if v.crafter_name}
        variants[:] = [v for v in variants
                       if v.recipe_name is None or structure_key(v, cnames) in allowed_structs]
    return hook


def fixed_structure_balance(allowed_structs, level, turds="auto",
                            gamma=GAMMA, w_cap=W_CAP):
    """Solve the LP at `level` restricted to the given structure set (plus free
    infrastructure variants), i.e. mass-balance with the recipe/crafter/module
    choice pinned.  Orphan-penalty mode is used (no orphan filtering) so a set that
    is missing a producer stays feasible via penalised slack — reported in the
    record's `orphan_supplied` — instead of cascade-dropping the chosen consumers.

    Returns a _summarize_solution record, or {'status': 'FAILED'} on LP failure.
    """
    allowed = set(allowed_structs)
    turd_selections = po._resolve_turd_selections(turds) if isinstance(turds, str) else turds
    po._RAW_DATA_CACHE = None
    po._TRULY_INFINITE_NAMES = None
    po._apply_science_level(level)
    saved_orphan = po.KEEP_ORPHAN_PENALTY
    po.KEEP_ORPHAN_PENALTY = True
    try:
        obj, status, sol = _run_silent(  # type: ignore[misc]
            turd_selections=turd_selections, write_files=False, return_solution=True,
            pre_solve_hook=_make_fixed_structure_hook(allowed))
    finally:
        po.KEEP_ORPHAN_PENALTY = saved_orphan
    if sol is None:
        return {"level": level, "status": "FAILED", "lp_status": status}
    return _summarize_solution(sol, level, obj, gamma, w_cap)


def precompute(levels=None, gamma=GAMMA, w_cap=W_CAP, write=True, turds="auto",
               continuity=False, continuity_discount=1e-3):
    """Solve the LP at each milestone and archive per-good/per-structure flows with
    the capital/operating cost split, plus W_L and the EOQ rate estimate.

    turds selects the TURD configuration to plan around (same semantics as the
    optimizer's --turds: 'auto'/'saved'/'none'/PATH).  Default 'auto' matches the
    validated CLI — without the saved selection the alien-life chains break and
    science packs collapse to orphan slack, so the plan must use the same TURDs.

    continuity adds a tiny objective discount (continuity_discount) on variants
    whose structure was active at the previous milestone, breaking LP ties toward
    reusing the existing build instead of swapping to an equal-cost alternative
    (spurious churn).  continuity=False reproduces the original independent-solve
    behaviour exactly.  Levels must be solved in ascending order for it to chain.

    Returns {level: record}; also writes out/plan/level_<L>.json when write=True.
    """
    if write:
        os.makedirs(OUT_DIR, exist_ok=True)
    levels = list(range(N_LEVELS)) if levels is None else list(levels)
    turd_selections = po._resolve_turd_selections(turds)
    print(f"Planner: {len(turd_selections)} TURD selections ({turds}); "
          f"continuity={'on' if continuity else 'off'}")
    archive = {}
    goods_raw_archive: dict = {}
    prev_keys = None

    for L in levels:
        # The optimizer caches the parsed data dict and mutates it during per-level
        # accessibility processing, so reusing it across levels corrupts later solves
        # (this is why _check_all_levels.py isolates levels in subprocesses).  Reset
        # the caches so each level loads fresh data — equivalent to a fresh process.
        po._RAW_DATA_CACHE = None
        po._TRULY_INFINITE_NAMES = None
        po._apply_science_level(L)
        hook = _make_continuity_hook(prev_keys, continuity_discount) \
            if (continuity and prev_keys) else None
        obj, status, sol = _run_silent(  # type: ignore[misc]
            turd_selections=turd_selections, write_files=False,
            return_solution=True, pre_solve_hook=hook)
        if sol is None:
            archive[L] = {"level": L, "status": "FAILED"}
            print(f"L{L}: FAILED (status={status})")
            continue

        rec = _summarize_solution(sol, L, obj, gamma, w_cap)
        archive[L] = rec
        # Collect per-good supply/demand + shadow prices while sol is still live.
        # Rstar is computed post-loop, so raw rates are stored here and rescaled later.
        raw_goods, shadow = _build_goods_raw(sol)
        goods_raw_archive[L] = {"goods": raw_goods, "shadow": shadow,
                                 "solve_rate": rec["research_rate"]}
        prev_keys = {(a["recipe"], a["crafter_family"], a["descriptor"])
                     for a in rec["active"]}
        c = rec["c_per_research"]
        c_str = f"{c:.4g}" if c else "n/a"
        r_str = f"{rec['R_eoq']:.4g}" if rec["R_eoq"] else "n/a"
        print(f"L{L:>2}: R={rec['research_rate']:<10.4g} cap={rec['total_capital']:<12.5g} "
              f"op={rec['total_operating']:<10.4g} W={rec['W_L']:<12.5g} "
              f"c/res={c_str:<12} R*={r_str:<12} active={rec['n_active']}")

    # Write level_*.json and goods_*.json rescaled to the (monotone, expand-only) EOQ
    # rate R_L.  Done after the loop because the monotone schedule needs every level's
    # c_per_research.  The returned in-memory archive stays at solve rate (all
    # downstream menu/effort math is rate-invariant via per-unit quantities).
    if write:
        ok = sorted(L for L, r in archive.items() if r.get("status") == "OK")
        Rstar = _eoq_schedule(archive, ok, gamma)
        for L in ok:
            with open(os.path.join(OUT_DIR, f"level_{L}.json"), "w", encoding="utf-8") as fh:
                json.dump(_rescale_record(archive[L], Rstar[L]), fh, indent=1)
            if L in goods_raw_archive:
                _write_goods_file(goods_raw_archive[L], Rstar[L],
                                  os.path.join(OUT_DIR, f"goods_{L}.json"))

    return archive, goods_raw_archive


def churn_report(archive):
    """Quantify real structure/recipe change between adjacent milestones."""
    levels = sorted(L for L, r in archive.items() if r.get("status") == "OK")

    def keysets(rec):
        structs, recipes = set(), set()
        for a in rec["active"]:
            structs.add((a["recipe"], a["crafter_family"], a["descriptor"]))
            recipes.add(a["recipe"])
        return structs, recipes

    print("\n=== churn report (adjacent milestones) ===")
    print(f"{'L->L+1':>8} {'struct+':>8} {'struct-':>8} {'recipe+':>8} {'recipe-':>8} "
          f"{'kept%':>7}")
    for a, b in zip(levels, levels[1:]):
        sa, ra = keysets(archive[a])
        sb, rb = keysets(archive[b])
        s_add, s_rem = len(sb - sa), len(sa - sb)
        r_add, r_rem = len(rb - ra), len(ra - rb)
        kept = 100.0 * len(sa & sb) / max(1, len(sa | sb))
        print(f"{a:>3}->{b:<3} {s_add:>8} {s_rem:>8} {r_add:>8} {r_rem:>8} {kept:>6.1f}%")


def load_archive(levels=None):
    """Load the per-level archive written by precompute() from out/plan/."""
    levels = list(range(N_LEVELS)) if levels is None else list(levels)
    archive = {}
    for L in levels:
        p = os.path.join(OUT_DIR, f"level_{L}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                archive[L] = json.load(fh)
    return archive


def _fmt_struct(key):
    """Compact label for a (recipe, crafter_family, descriptor) structure key."""
    recipe, fam, desc = key
    s = f"{recipe}@{fam}" if fam else recipe
    return f"{s}|{desc}" if desc else s


def build_good_menus(archive):
    """Per-good, per-level view of who produces each good.

    Returns {good: {level: {primary, primary_share, supply, capital,
    cap_per_unit, n_producers}}}.  `primary` is the structure key supplying the
    most of `good` at that level (its dedicated block, for non-byproduct goods).
    Capital is attributed to the producing variant in full — for joint-production
    variants this over-attributes to the primary good (a known caveat for the DP).
    """
    levels = sorted(L for L, r in archive.items() if r.get("status") == "OK")
    menus = defaultdict(dict)
    for L in levels:
        per_good = defaultdict(list)   # good -> [(supply, entry)]
        for a in archive[L]["active"]:
            for g, amt in a["outputs"].items():
                supply = a["flow"] * amt
                if supply > _FLOW_EPS:
                    per_good[g].append((supply, a))
        for g, lst in per_good.items():
            lst.sort(key=lambda x: -x[0])
            total = sum(s for s, _ in lst)
            p_supply, p_entry = lst[0]
            menus[g][L] = {
                "primary": (p_entry["recipe"], p_entry["crafter_family"], p_entry["descriptor"]),
                "primary_share": p_supply / total,
                "supply": total,
                "capital": p_entry["capital"],
                "cap_per_unit": p_entry["capital"] / p_supply if p_supply else None,
                "n_producers": len(lst),
            }
    return menus


def build_structure_menu(menus):
    """Per-good candidate-structure menu for the DP: each structure that is ever a
    good's primary producer, with the levels it covers, the first level it appears,
    and its best (min) per-unit capital.  Returns {good: {struct_key_str: {...}}}."""
    out = {}
    for g, by_level in menus.items():
        structs = {}
        for L, info in by_level.items():
            key = info["primary"]
            ks = _fmt_struct(key)
            cpu = info["cap_per_unit"]
            s = structs.setdefault(ks, {"first_level": L, "levels": [],
                                        "min_cap_per_unit": cpu})
            s["levels"].append(L)
            s["first_level"] = min(s["first_level"], L)
            if cpu is not None and (s["min_cap_per_unit"] is None or cpu < s["min_cap_per_unit"]):
                s["min_cap_per_unit"] = cpu
        out[g] = structs
    return out


def swap_report(archive, menus=None, top=40):
    """List goods whose PRIMARY production structure changes between adjacent
    milestones — the concrete, avoidable rebuild candidates (as opposed to the
    additions/removals that are forced by new science packs).  Ranked by the
    capital at stake in the new structure (a rebuild-effort proxy)."""
    if menus is None:
        menus = build_good_menus(archive)
    levels = sorted(L for L, r in archive.items() if r.get("status") == "OK")
    swaps = []
    n_goods_swapped = set()
    for g, by_level in menus.items():
        for a, b in zip(levels, levels[1:]):
            if a in by_level and b in by_level:
                ka, kb = by_level[a]["primary"], by_level[b]["primary"]
                if ka != kb:
                    swaps.append({
                        "good": g, "from_level": a, "to_level": b,
                        "from": ka, "to": kb,
                        "capital": by_level[b]["capital"],
                        "supply": by_level[b]["supply"],
                    })
                    n_goods_swapped.add(g)

    swaps.sort(key=lambda s: -s["capital"])
    print(f"\n=== swap report: {len(swaps)} primary-structure swaps across "
          f"{len(n_goods_swapped)} goods (top {top} by capital at stake) ===")
    print(f"{'L':>5}  {'capital':>12}  good / from -> to")
    for s in swaps[:top]:
        print(f"{s['from_level']:>2}->{s['to_level']:<2}  {s['capital']:>12.5g}  {s['good']}")
        print(f"{'':>7}{'':>14}  {_fmt_struct(s['from'])}")
        print(f"{'':>7}{'':>14}  -> {_fmt_struct(s['to'])}")
    return swaps


def _entry_key(e):
    return (e["recipe"], e["crafter_family"], e["descriptor"])


def _eoq_schedule(archive, levels, gamma):
    """EOQ research rate per level: R_L = sqrt(gamma * W_L / c_L).

    Each level's rate is independent.  Structures that persist across levels are
    already sized to the max R_L at which they appear, via _structure_effort's
    peak-capital accounting — so the expand-only constraint is enforced there,
    not here.  Forcing R monotone would overbuild new structures at levels where
    W_L drops (e.g. L11's synthetic W_CAP estimate), with no physical justification."""
    return {L: (gamma * archive[L]["W_L"] / archive[L]["c_per_research"]) ** 0.5
            if (archive[L].get("c_per_research") or 0) > 0 else 0.0
            for L in levels}


def _structure_effort(archive, levels, Rstar):
    """Expand-only player effort: each structure is built once to the peak capacity
    it ever needs (capital is homogeneous in the rate, so scale each level's
    structure capital to R_L and take the max over levels it is used).  Returns
    (total_effort, {struct: peak_capital}).  Reused structures count once; this is
    what shrinks when consecutive builds share structures."""
    solve_rate = {L: archive[L]["research_rate"] for L in levels}
    peak = defaultdict(float)
    for L in levels:
        sc = Rstar[L] / solve_rate[L] if solve_rate[L] else 0.0
        for e in archive[L]["active"]:
            sk = _entry_key(e)
            peak[sk] = max(peak[sk], e["capital"] * sc)
    return sum(peak.values()), peak


def _capacity_plan(archive, levels, Rstar):
    """Per-structure machine-count trajectory across the plan (machines = flow*et,
    scaled to R_L), with the expand-only build size (peak over the levels the
    structure is used) and the anticipatory overbuild at first use (peak minus
    first-level demand).

    Overbuilding a structure does NOT require its inputs satisfied at the early
    level: each milestone's LP is balanced at that level's own demand, so the
    surplus capacity is simply idle machines that fill up once upstream production
    catches up (or once a better upstream build is added) — exactly the "build 2x
    wood at L0 without yet feeding it all" case.
    """
    solve_rate = {L: archive[L]["research_rate"] for L in levels}
    traj = defaultdict(dict)
    for L in levels:
        sc = Rstar[L] / solve_rate[L] if solve_rate[L] else 0.0
        per = defaultdict(float)
        for e in archive[L]["active"]:
            per[_entry_key(e)] += e["flow"] * e.get("et", 1.0) * sc
        for sk, m in per.items():
            traj[sk][L] = m
    caps = []
    for sk, t in traj.items():
        Ls = sorted(t)
        caps.append({
            "struct": _fmt_struct(sk),
            "first_level": Ls[0], "last_level": Ls[-1], "peak_level": max(t, key=lambda L: t[L]),
            "build_machines": max(t.values()),          # expand-only build size
            "machines_at_first": t[Ls[0]],
            "overbuild_at_first": max(t.values()) - t[Ls[0]],
            "machines_by_level": {str(L): round(t[L], 4) for L in Ls},
        })
    caps.sort(key=lambda c: -c["build_machines"])
    return caps


def solve_plan(gamma=GAMMA, turds="auto", discounts=(0.0, 0.5), write=True,
               base_archive=None, base_goods=None):
    """Build the rebuild-minimising plan by continuity-penalised re-solves.

    Each milestone is solved as a real (feasible, balanced) LP — never a union of
    structures, which would break the forced-reprocessing balance — but biased to
    reuse the previous milestone's structures by discounting their objective by
    `discount`.  A larger discount accepts more real cost to reuse more structures.
    For each discount we report the expand-only player effort (build each distinct
    structure once to its peak) and the real factory cost, versus the naive
    rebuild-everything-each-level effort.  The per-level builds + install log for
    the largest discount are written to out/plan/plan.json.

    Wait time = sum W_L / R_L is identical across discounts (same EOQ schedule), so
    only effort and real-cost differ — that is the price/payoff of reuse.
    """
    base = None
    rows = []
    detail = None
    naive_effort = wait = 0.0
    archive, levels, Rstar = {}, [], {}
    goods_arch: dict = {}
    for d in discounts:
        # Reuse a supplied d=0 archive (e.g. the one __main__ already solved/wrote) to
        # avoid re-solving — keeps the per-process GLOP solve count down (Windows
        # OR-Tools occasionally crashes after many in-process solves).
        if d == 0.0 and base_archive is not None:
            archive = base_archive
            goods_arch = base_goods or {}
        else:
            archive, goods_arch = precompute(write=False, turds=turds, gamma=gamma,
                                             continuity=(d > 0),
                                             continuity_discount=max(d, 1e-9))
        levels = sorted(L for L, r in archive.items() if r.get("status") == "OK")
        Rstar = _eoq_schedule(archive, levels, gamma)
        effort, _ = _structure_effort(archive, levels, Rstar)
        real_cost = sum(archive[L]["total_capital"] for L in levels)  # rate-normalised proxy
        n_distinct = len({_entry_key(e) for L in levels for e in archive[L]["active"]})
        if base is None:
            base = archive
            naive_effort = sum(archive[L]["total_capital"] *
                               (Rstar[L] / archive[L]["research_rate"] if archive[L]["research_rate"] else 0.0)
                               for L in levels)
            last_L = max(levels, default=-1)
            wait = sum(archive[L]["W_L"] / Rstar[L] for L in levels if Rstar[L] and L != last_L)
        rows.append((d, n_distinct, effort, real_cost))
        # per-level build + install log for the largest discount
        plan_levels = {}
        prev = set()
        for L in levels:
            build = {_entry_key(e) for e in archive[L]["active"]}
            plan_levels[L] = {"R": Rstar[L], "n_structs": len(build),
                              "installs": sorted(_fmt_struct(s) for s in (build - prev))}
            prev = build
        detail = {"discount": d, "levels": plan_levels}

    # capacity / overbuild trajectory for the chosen (largest-discount) plan, using
    # the last loop's archive/levels/Rstar.
    capacity = _capacity_plan(archive, levels, Rstar)

    print(f"\n=== plan summary (gamma={gamma}) ===")
    print(f"naive effort (tear down + rebuild everything each level) = {naive_effort:.5g}")
    print(f"total wait (same for all discounts)                      = {wait:.5g}")
    print("saved% is vs the naive strawman; the d=0 row already reuses structures that")
    print("persist unchanged across levels (the bulk), each higher discount biases for more.")
    print(f"{'discount':>9} {'distinct_structs':>16} {'effort':>12} {'saved%':>8} {'real_cost':>12}")
    for d, n, effort, real in rows:
        print(f"{d:>9.2f} {n:>16} {effort:>12.5g} {(1-effort/naive_effort)*100:>7.1f}% {real:>12.5g}")

    plan_d = detail["discount"] if detail else None
    # Headline excludes spoil.*@spoilage: those are spoilage WAREHOUSES whose `et` is
    # storage-footprint-time (not a machine count), so flow*et dwarfs real production
    # builds.  They remain in plan.json's full capacity list.
    print(f"\n=== biggest anticipatory overbuilds (plan d={plan_d}, production machines) ===")
    print(f"{'build':>9} {'@first':>9} {'overbuild':>10} {'first':>5} {'peak':>5}  structure")
    prod = [c for c in capacity if not c["struct"].startswith("spoil.")]
    for c in sorted(prod, key=lambda c: -c["overbuild_at_first"])[:15]:
        print(f"{c['build_machines']:>9.3g} {c['machines_at_first']:>9.3g} "
              f"{c['overbuild_at_first']:>10.3g} {c['first_level']:>5} {c['peak_level']:>5}  {c['struct']}")

    # group the structures by the science level where they are first built.
    by_build_level = defaultdict(list)
    for c in capacity:
        by_build_level[c["first_level"]].append(c)
    capacity_by_build_level = {
        str(L): sorted(by_build_level[L], key=lambda c: -c["build_machines"])
        for L in sorted(by_build_level)
    }

    summary = {"gamma": gamma, "naive_effort": naive_effort, "total_wait": wait,
               "discount_sweep": [{"discount": d, "distinct_structs": n,
                                   "effort": e, "real_cost": r} for d, n, e, r in rows],
               "plan": detail,
               "plan_discount": detail["discount"] if detail else None,
               "capacity_by_build_level": capacity_by_build_level}
    if write:
        with open(os.path.join(OUT_DIR, "plan.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
        # Persist the full per-level factories the plan is actually built on (the
        # largest-discount continuity solves, = the last loop iteration's archive)
        # as plan_level_<L>.json / plan_goods_<L>.json — the buildable active-recipe
        # lists for the plan, as opposed to level_<L>.json which are the d=0 baseline.
        for L in levels:
            with open(os.path.join(OUT_DIR, f"plan_level_{L}.json"), "w", encoding="utf-8") as fh:
                json.dump(_rescale_record(archive[L], Rstar[L]), fh, indent=1)
            if L in goods_arch:
                _write_goods_file(goods_arch[L], Rstar[L],
                                  os.path.join(OUT_DIR, f"plan_goods_{L}.json"))
    # also return the (γ-independent) archives so a Pareto sweep can reuse them with
    # no extra solves: `base` = d=0 baseline, `archive` = largest-discount plan.
    return summary, base, archive


def _pareto_curve(arch, gamma_ref, span, n, label):
    """Sample the effort/wait front for one archive over a geometric γ grid centred
    on gamma_ref.  Uses the real _eoq_schedule/_structure_effort, so a flat
    effort*wait product is an *empirical* confirmation of the hyperbola."""
    levels = sorted(L for L, r in arch.items() if r.get("status") == "OK")
    gammas = [gamma_ref * 2.0 ** (span * (k / (n - 1) - 0.5)) for k in range(n)]
    rows = []
    for g in gammas:
        Rstar = _eoq_schedule(arch, levels, g)
        eff, _ = _structure_effort(arch, levels, Rstar)
        last_L = max(levels, default=-1)
        wt = sum(arch[L]["W_L"] / Rstar[L] for L in levels if Rstar[L] and L != last_L)
        rows.append({"gamma": g, "effort": eff, "wait": wt, "product": eff * wt,
                     "R_endgame": max(Rstar.values()) if Rstar else 0.0})
    Rs1 = _eoq_schedule(arch, levels, 1.0)
    e1, _ = _structure_effort(arch, levels, Rs1)
    last_L = max(levels, default=-1)
    w1 = sum(arch[L]["W_L"] / Rs1[L] for L in levels if Rs1[L] and L != last_L)
    prods = [r["product"] for r in rows]
    const = sum(prods) / len(prods)
    spread = (max(prods) - min(prods)) / const if const else 0.0
    return {"label": label, "rows": rows, "gamma1": {"effort": e1, "wait": w1},
            "constant_effort_x_wait": const, "product_spread": spread}


def pareto(plan_arch, base_arch=None, gamma=GAMMA, span=6.0, n=25, write=True, plot=True):
    """Effort-vs-wait Pareto front via a γ sweep — NO LP solves (γ only sets the
    post-hoc rate schedule).  Because R_L = √γ·M_L, effort = √γ·E₁ and wait = T₁/√γ,
    so the front is the hyperbola effort·wait = const; this samples it (and verifies
    the product is flat).  Writes out/plan/pareto.json + pareto.png."""
    curves = [_pareto_curve(plan_arch, gamma, span, n, "continuity plan (d=0.5)")]
    out = {"gamma_ref": gamma, "n": n, "span": span, "plan": curves[0]}
    if base_arch is not None:
        curves.append(_pareto_curve(base_arch, gamma, span, n, "baseline (d=0)"))
        out["baseline"] = curves[1]

    print(f"\n=== Pareto (γ sweep: {n} points over a x{2**span:g} γ range) ===")
    for c in curves:
        g1 = c["gamma1"]
        print(f"  {c['label']:26}  effort x wait = {c['constant_effort_x_wait']:.5g}  "
              f"(spread {c['product_spread']*100:.2g}% -> hyperbola confirmed)  |  "
              f"gamma=1: effort={g1['effort']:.4g} wait={g1['wait']:.4g}")
    t1 = curves[0]["gamma1"]["wait"]
    print(f"  pick gamma to hit a target wait T:  gamma = ({t1:.4g}/T)^2   "
          f"(2x gamma -> effort x1.41, wait /1.41)")
    if plot:
        _plot_pareto(curves, os.path.join(OUT_DIR, "pareto.png"))
        print(f"  graph written to {os.path.join(OUT_DIR, 'pareto.png')}")
    if write:
        with open(os.path.join(OUT_DIR, "pareto.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return out


def _plot_pareto(curves, path):
    import matplotlib
    matplotlib.use("Agg")           # headless
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for i, c in enumerate(curves):
        col = colors[i % len(colors)]
        eff = [r["effort"] for r in c["rows"]]
        wt = [r["wait"] for r in c["rows"]]
        ax.plot(eff, wt, "-", color=col, lw=2, label=c["label"])
        g1 = c["gamma1"]
        ax.plot(g1["effort"], g1["wait"], "o", color=col, ms=7)
        ax.annotate("γ=1", (g1["effort"], g1["wait"]), textcoords="offset points",
                    xytext=(6, 6), color=col, fontweight="bold")
        for r in c["rows"][::max(1, len(c["rows"]) // 5)]:
            ax.annotate(f"γ={r['gamma']:.2g}", (r["effort"], r["wait"]),
                        textcoords="offset points", xytext=(4, -11), fontsize=7,
                        color=col, alpha=0.75)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("player effort  (build capital, ∝ √γ)")
    ax.set_ylabel("player wait  (research time, ∝ 1/√γ)")
    ax.set_title("Effort vs Wait Pareto front (γ sweep)\nstraight line on log-log = hyperbola  effort × wait = const")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Subprocess-isolated solving (crash-safe): each level's LP runs in its own fresh
# process via the --worker CLI, so the orchestrator never accumulates the in-process
# GLOP state that crashes Windows OR-Tools after many solves.
# ---------------------------------------------------------------------------

def _worker_solve(req):
    """Run ONE level's LP in this (fresh) process and return its summary record.
    The solve is a real, feasible, balanced per-level LP, optionally biased toward a
    `recommended` structure set by `discount` (the continuity/guided hook) — never a
    restricted union, so it cannot become infeasible from byproduct mismatches."""
    po._RAW_DATA_CACHE = None
    po._TRULY_INFINITE_NAMES = None
    po._apply_science_level(req["level"])
    po.LAB_FRONTIER_PATH = req.get("lab_frontier")   # None disables -> legacy; lazy-loaded
    turds = po._resolve_turd_selections(req.get("turds", "auto"))
    discount = req.get("discount", 0.0)
    rec_set = {tuple(k) for k in req.get("recommended", [])}
    hook = _make_continuity_hook(rec_set, discount) if (discount and rec_set) else None
    obj, status, sol = _run_silent(  # type: ignore[misc]
        turd_selections=turds, write_files=False, return_solution=True, pre_solve_hook=hook)
    if sol is None:
        return {"level": req["level"], "status": "FAILED"}
    return _summarize_solution(sol, req["level"], obj, req.get("gamma", GAMMA), req.get("w_cap", W_CAP))


def _spawn_solve(req):
    """Run one _worker_solve in a subprocess; return its record dict."""
    here = os.path.dirname(os.path.abspath(__file__))
    fd, rf = tempfile.mkstemp(suffix="_req.json"); os.close(fd)
    fd, of = tempfile.mkstemp(suffix="_out.json"); os.close(fd)
    try:
        with open(rf, "w") as fh:
            json.dump(req, fh)
        subprocess.run([sys.executable, os.path.join(here, "pyano_planner.py"), "--worker", rf, of],
                       check=True, cwd=here, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(of) as fh:
            return json.load(fh)
    finally:
        for p in (rf, of):
            try:
                os.remove(p)
            except OSError:
                pass


def _spawn_many(reqs, parallel=4):
    """Solve many level-requests in parallel subprocesses (subprocesses release the
    GIL, so threads suffice).  Returns records in request order."""
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        return list(ex.map(_spawn_solve, reqs))


# ---------------------------------------------------------------------------
# Proactive capital-efficiency upgrades: per-good switch-timing DP + guided,
# coupling-accurate coordinate descent (all solves subprocess-isolated).
# ---------------------------------------------------------------------------

def _good_demands_candidates(archive, levels):
    """Per good g: (needed_levels, demand-per-research {L: d}, candidate structures
    {struct_key: {first_level, cap_per_unit}}) drawn from the primary producers in
    the per-level menus.  Demand is per-unit-research (rate-invariant) so it can be
    scaled to any R_L."""
    menus = build_good_menus(archive)
    out = {}
    for g, by in menus.items():
        needed = sorted(by)
        dem, cand = {}, {}
        for L in needed:
            info = by[L]
            sr = archive[L]["research_rate"]
            dem[L] = info["supply"] / sr if sr else 0.0
            cpu = info["cap_per_unit"]
            c = cand.setdefault(info["primary"], {"first": L, "cpu": cpu if cpu is not None else float("inf")})
            c["first"] = min(c["first"], L)
            if cpu is not None and cpu < c["cpu"]:
                c["cpu"] = cpu
        out[g] = (needed, dem, cand)
    return out


def _segment_dp(Ls, D, candidates):
    """Optimal switch schedule for one good: partition the needed levels Ls into
    contiguous segments, assign each the cheapest structure available by the
    segment's start, minimising Σ cap_per_unit · peak(demand in segment).  Building
    each segment to its own peak with a fresh structure means a switch implicitly
    pays for a second build, so the DP only switches to a newly-unlocked cheaper
    recipe when its full-demand cost beats expanding the incumbent over the demand
    growth — the proactive-upgrade economics.  Returns {L: struct_key}."""
    n = len(Ls)
    if n == 0:
        return {}
    INF = float("inf")
    dp = [INF] * (n + 1)
    dp[0] = 0.0
    back: list = [None] * (n + 1)
    for i in range(1, n + 1):
        peak = 0.0
        for j in range(i, 0, -1):                     # segment = Ls[j-1 .. i-1]
            peak = max(peak, D[Ls[j - 1]])
            start = Ls[j - 1]
            best, best_c = None, INF
            for sk, c in candidates.items():
                if c["first"] <= start and c["cpu"] < INF:
                    cost = c["cpu"] * peak
                    if cost < best_c:
                        best, best_c = sk, cost
            if best is not None and dp[j - 1] + best_c < dp[i]:
                dp[i] = dp[j - 1] + best_c
                back[i] = (j - 1, best)
    rec, i = {}, n
    while i > 0:
        j0, sk = back[i]
        for k in range(j0, i):
            rec[Ls[k]] = sk
        i = j0
    return rec


def solve_plan_proactive(gamma=GAMMA, turds="auto", discount=0.5, max_iter=4,
                         parallel=4, write=True):
    """Proactive rebuild-schedule plan via a guided, coupling-accurate coordinate
    descent.  Every LP solve runs in a subprocess (crash-safe).

    Loop: (1) from the current per-level solves, build each good's demand trajectory
    and candidate recipes; (2) run the per-good segment DP to choose an effort-
    optimal switch schedule (when to rebuild each good to a more capital-efficient
    recipe); (3) re-solve every milestone as a real balanced LP biased toward that
    schedule (discount on recommended structures) — feasibility guaranteed, demands
    updated for the coupling; repeat until the schedule stabilises.

    Emits out/plan/plan_proactive.json: the per-good rebuild events, per-level
    builds, and effort vs the no-bias baseline.
    """
    print(f"Proactive plan: gamma={gamma} discount={discount} max_iter={max_iter}")
    base_recs = _spawn_many([{"level": L, "turds": turds, "gamma": gamma,
                              "lab_frontier": _LAB_FRONTIER_PATH}
                             for L in range(N_LEVELS)], parallel)
    archive = {r["level"]: r for r in base_recs if r.get("status") == "OK"}
    levels = sorted(archive)
    Rstar = _eoq_schedule(archive, levels, gamma)
    base_effort, _ = _structure_effort(archive, levels, Rstar)

    schedule, prev_reco = {}, None
    for it in range(max_iter):
        gdc = _good_demands_candidates(archive, levels)
        reco_by_level = defaultdict(set)
        schedule = {}
        for g, (needed, dem, cand) in gdc.items():
            D = {L: dem[L] * Rstar[L] for L in needed}
            rec = _segment_dp(needed, D, cand)
            schedule[g] = rec
            for L, sk in rec.items():
                reco_by_level[L].add(sk)
        reco_now = {L: frozenset(reco_by_level[L]) for L in levels}
        if reco_now == prev_reco:
            print(f"  iter {it}: schedule converged")
            break
        prev_reco = reco_now
        # Bias toward the DP's switch schedule AND the previous level's structures
        # (cross-level reuse).  The factory is not separable per-good (joint
        # production), so the DP alone over-fragments; adding the carried-forward
        # build lets the LP keep shared structures while still taking the DP's
        # worthwhile upgrades.
        for L in levels:
            Lprev = max((x for x in levels if x < L), default=None)
            if Lprev is not None:
                reco_by_level[L] |= {_entry_key(e) for e in archive[Lprev]["active"]}
        recs = _spawn_many([{"level": L, "turds": turds, "gamma": gamma, "discount": discount,
                             "recommended": [list(sk) for sk in reco_by_level[L]],
                             "lab_frontier": _LAB_FRONTIER_PATH}
                            for L in levels], parallel)
        archive = {r["level"]: r for r in recs if r.get("status") == "OK"}
        levels = sorted(archive)
        Rstar = _eoq_schedule(archive, levels, gamma)
        eff, _ = _structure_effort(archive, levels, Rstar)
        print(f"  iter {it}: effort={eff:.5g}")

    # rebuild events from the converged schedule (where each good changes structure)
    events = []
    for g, rec in schedule.items():
        Ls = sorted(rec)
        for a, b in zip(Ls, Ls[1:]):
            if rec[a] != rec[b]:
                events.append({"good": g, "level": b,
                               "from": _fmt_struct(rec[a]), "to": _fmt_struct(rec[b])})
    events.sort(key=lambda e: (e["level"], e["good"]))
    final_effort, _ = _structure_effort(archive, levels, Rstar)

    print(f"\n=== proactive plan (gamma={gamma}) ===")
    print(f"baseline effort (no bias)  = {base_effort:.5g}")
    print(f"proactive effort           = {final_effort:.5g}  ({(1-final_effort/base_effort)*100:+.1f}%)")
    print(f"scheduled rebuild events   = {len(events)}")
    print(f"\n{'level':>6}  good : from -> to   (first 20 rebuild events)")
    for e in events[:20]:
        print(f"{e['level']:>6}  {e['good']}: {e['from']} -> {e['to']}")

    summary = {"gamma": gamma, "discount": discount,
               "baseline_effort": base_effort, "proactive_effort": final_effort,
               "rebuild_events": events,
               "schedule": {g: {str(L): _fmt_struct(sk) for L, sk in rec.items()}
                            for g, rec in schedule.items()}}
    if write:
        with open(os.path.join(OUT_DIR, "plan_proactive.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
    return summary


if __name__ == "__main__":
    # Internal subprocess protocol (positional): `--worker <req.json> <out.json>`.
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        with open(sys.argv[2]) as _fh:
            _req = json.load(_fh)
        _rec = _worker_solve(_req)
        with open(sys.argv[3], "w") as _fh:
            json.dump(_rec, _fh)
        sys.exit(0)

    import argparse
    ap = argparse.ArgumentParser(description="PyAnodons multi-milestone factory planner.")
    ap.add_argument("--proactive", action="store_true",
                    help="also generate plan_proactive.json (the DP rebuild-schedule plan, "
                         "subprocess-isolated; adds ~3-5 min)")
    ap.add_argument("--pareto", action="store_true",
                    help="also generate the effort-vs-wait Pareto curve (pareto.json + "
                         "pareto.png) by sweeping gamma; no extra solves")
    ap.add_argument("--gamma", type=float, default=GAMMA, help="time-vs-effort weight")
    ap.add_argument("--discount", type=float, default=0.5,
                    help="continuity / proactive reuse-bias discount")
    ap.add_argument("--max-iter", type=int, default=4,
                    help="max coordinate-descent iterations for --proactive")
    ap.add_argument("--lab-frontier", nargs="?", const=po.LAB_FRONTIER_DEFAULT,
                    default=po.LAB_FRONTIER_DEFAULT, metavar="PATH",
                    help="P5 lab-layout frontier file (default: %(default)s); the LP picks "
                         "the cheapest buildable vat-brain/lab layout at each level")
    ap.add_argument("--no-lab-frontier", action="store_true",
                    help="disable the P5 lab frontier (use the legacy single density)")
    args = ap.parse_args()

    # P5: the optimizer loads the lab-layout frontier lazily from
    # po.LAB_FRONTIER_PATH (default ON).  Point it at the requested file (or None
    # to disable) and remember the path so the proactive subprocess workers use it.
    _LAB_FRONTIER_PATH = None if args.no_lab_frontier else args.lab_frontier
    po.LAB_FRONTIER_PATH = _LAB_FRONTIER_PATH
    print(f"[lab-frontier] {'disabled' if _LAB_FRONTIER_PATH is None else _LAB_FRONTIER_PATH}")

    # Default: the baseline catalog (level_*.json, goods_*.json, structure_menu.json)
    # + the continuity plan (plan.json, plan_level_*.json, plan_goods_*.json).
    arch, base_goods = precompute(gamma=args.gamma)
    churn_report(arch)
    good_menus = build_good_menus(arch)
    structure_menu = build_structure_menu(good_menus)
    with open(os.path.join(OUT_DIR, "structure_menu.json"), "w", encoding="utf-8") as fh:
        json.dump(structure_menu, fh, indent=1)
    swap_report(arch, good_menus)
    _summary, base_arch, plan_arch = solve_plan(base_archive=arch, base_goods=base_goods,
                                                gamma=args.gamma)

    # Opt-in: the effort-vs-wait Pareto curve (reuses the archives; no extra solves).
    if args.pareto:
        pareto(plan_arch, base_arch=base_arch, gamma=args.gamma)

    # Opt-in: the proactive DP plan (plan_proactive.json).
    if args.proactive:
        solve_plan_proactive(gamma=args.gamma, discount=args.discount, max_iter=args.max_iter)
