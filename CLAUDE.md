# PyAnodons Factory LP Optimizer

## What this is
A linear-programming optimizer that finds the cheapest Factorio factory for the **PyAnodons modpack** (Pyanodon's base + PyHighTech + PyAlternativeEnergy + PyAlienLife + PyBlock + PyHardMode). The LP minimizes a weighted cost over recipe selection, crafter choice, module/beacon combos, and raw-resource extraction. Default objective: produce `research`/s, with a level-dependent rate (L0 → 1, L1 → 0.25, L≥2 → 10000) set by `_apply_science_level`.

Four data exports are tested in parallel by `_check_all_levels.py`: `factorio_data.json` (base), `factorio_data_pyblock.json`, `factorio_data_hardmode.json`, `factorio_data_hardmode_pyblock.json` (the default).  PyStarExpedition is NOT installed.

---

## Data flow

```
yafc-ce/CommandLineToolExample (C#)
  reads Factorio data + mods
  → factorio_data.json  (~16 MB)

turd_parser.py
  reads pyalienlife_*.zip/prototypes/upgrades/*.lua
  → out/turd_definitions.json

pyano_optimizer.py
  reads factorio_data.json + turd_definitions.json
  solves LP
  → out/factory_summary.json + diagnostics

pyano_turd_search.py
  orchestrates many optimizer runs (multiprocessing)
  → out/turd_selections.json

pyano_planner.py
  imports pyano_optimizer as a library, solves the LP at every SCIENCE_LEVEL,
  turns the per-level optima into a min-player-time build plan
  → out/plan/ (level_*/goods_*/plan*/pareto JSON + pareto.png)
```

Run scripts (from `factorio/`):
```
.\run_tools.ps1 -Export    # YAFC data export only
.\run_tools.ps1 -Optimize  # LP optimizer only
.\run_tools.ps1            # both in sequence
```

---

## Key files

| File | Role |
|---|---|
| `pyano_optimizer.py` | Main LP solver (~4200 lines) |
| `pyano_turd_search.py` | Coordinate-descent TURD search (~180 lines) |
| `turd_parser.py` | Extracts TURD defs from mod zip (~510 lines) |
| `pyano_planner.py` | Multi-milestone build planner: per-level LP optima → min-player-time plan (~1100 lines) |
| `yafc_export/yafc_plan_export.py` | YAFC project exporter (own subfolder): plan_level_*.json → `yafc_export/out/yafc_project.json`.  See `yafc_export/CLAUDE.md` |
| `_check_all_levels.py` | Parallel sweep: every SCIENCE_LEVEL × ε-mode × data-file (~375 lines) |
| `_highs_helper.py` | Subprocess HIGHS solver used by `_highs_subprocess` fallback |
| `pyrightconfig.json` | Type-check config (basic mode, suppresses solver-attribute access) |
| `out/factory_summary.json` | Main results — active recipe flows, per-good balances |
| `out/lp_relaxations.json` | Structured record of every Phase-1 relaxation / ε-exclusion / orphan slack used |
| `out/turd_selections.json` | Best TURD combination found by search |
| `out/turd_definitions.json` | Parsed TURD definitions (turd_parser output) |
| `out/all_variants.txt` | All LP variants with costs (debug) |
| `out/shadow_prices.json` | Dual values per good (cleared if HIGHS path was used — OR-Tools bridge bug) |
| `out/reduced_costs.json` | Reduced costs per variant (same HIGHS caveat) |
| `out/lp_model.lp` | Full LP for external solvers |
| `out/diagnostics.txt` | Solver stats and anomalies |
| `out/anomalies.txt` | Layer-2 diagnostic report (dominated variants, joint-production byproducts, row-split sanity) |
| `out/level_check_logs/<tag>.log` | Per-data-file `_check_all_levels.py` log |
| `out/level_check/<tag>/` | Per-data-file optimizer output dir used by `_check_all_levels.py` (so parallel workers don't clobber each other) |
| `out/plan/` | `pyano_planner.py` output dir: `level_<L>.json`/`goods_<L>.json` (d=0 baseline catalog), `plan.json`/`plan_level_<L>.json`/`plan_goods_<L>.json` (continuity plan), `structure_menu.json`, `plan_proactive.json`, `pareto.json` + `pareto.png` |

Utility/diagnostic scripts (`check_*.py`, `_check_*.py`, `_diag_*.py`, `_bench_*.py`, `_verify_*.py`): standalone scripts that load and inspect optimizer state. The underscore-prefixed ones are more experimental/internal.

---

## CLI usage

```bash
# Optimizer
python pyano_optimizer.py                       # --turds auto (loads out/turd_selections.json if present)
python pyano_optimizer.py --turds none          # force no TURDs
python pyano_optimizer.py --turds saved         # load turd_selections.json (error if missing)
python pyano_optimizer.py --turds path/to.json  # load specific file
python pyano_optimizer.py --quiet               # suppress extra diagnostic files; only factory_summary.json + lp_relaxations.json
python pyano_optimizer.py --epsilon             # two-pass per-good ε for shadow-price pinning (see Solver quirks).  Prices pure byproducts too (no-consumer goods are always kept in the LP now).
python pyano_optimizer.py --orphan              # restore ORPHAN_PENALTY slack instead of filtering orphan-consuming variants
python pyano_optimizer.py --keep-pure           # DEPRECATED no-op: keeping no-consumer goods is now always on (the dead-end prune was retired; forcing-risk disposal-slack scheme handles them in every mode).
python pyano_optimizer.py --science-level N     # override SCIENCE_LEVEL (0..11); re-derives MILESTONE/TARGET and L0/L1 bootstrap config
python pyano_optimizer.py --data-file PATH      # use a non-default factorio_data*.json export
python pyano_optimizer.py --max-creature-level N # cap PyAlienLife animal/plant module tiers at mkN (default 2; N>=1). See MAX_CREATURE_LEVEL in Global config.
python pyano_optimizer.py --out-dir PATH        # write all outputs to PATH instead of out/ (used by _check_all_levels.py for per-worker isolation)
python pyano_optimizer.py --consolidate         # tax low-usage recipes so production consolidates into fewer larger builds (default α=0.5; +1 LP solve). See "Consolidation penalty".
python pyano_optimizer.py --consolidate 2.0     # stronger consolidation (α as a fraction of mean recipe capital); higher ⇒ fewer builds, higher real-cost premium
python pyano_optimizer.py --consolidate-delta F # sliver/real threshold δ (fraction of mean capital, default 0.05); --consolidate-iters N for >1 reweight pass

# Full sweep — every level × ε-mode × data-file in parallel
python _check_all_levels.py                                  # default data file, all 12 levels, both modes
python _check_all_levels.py --levels 5 7 8                   # specific levels only
python _check_all_levels.py --no-eps                         # skip --epsilon mode
python _check_all_levels.py --eps-only                       # --epsilon mode only
python _check_all_levels.py --data-file A.json B.json …      # multiple data files, run in parallel
python _check_all_levels.py --parallel 2                     # cap parallel workers (default 4)

# TURD search
python pyano_turd_search.py                     # default 4 workers
python pyano_turd_search.py --workers 1         # serial (debug)
python pyano_turd_search.py --max-passes 1      # smoke test (1 pass)

# TURD parser
python turd_parser.py                           # regenerates if mod zip is newer
python turd_parser.py --force                   # always regenerate
```

---

## pyano_optimizer.py — architecture

### Global configuration (top of file)
Tune these to explore different factories:
- `SCIENCE_LEVEL` — drives every level-dependent global via `_apply_science_level(level)`.  Default 0; override via `--science-level N`.  The function resets RESEARCHED_TECHNOLOGIES, RECIPES_HIGHEST_TIER_ONLY, and PRODUCTION_TARGETS on every call so repeated calls don't leak state from a prior level.
- `PRODUCTION_TARGETS` — what to produce.  L0 → `{"research": 1}` + bootstrap-tech extensions, L1 → `{"research": 0.25}`, L≥2 → `{"research": 10000}` (default baseline).  Override after `_apply_science_level` for ad-hoc targets like `{"clay": 10}`.
- `SCIENCE_MILESTONE` — derived from `SCIENCE_LEVEL`: `SCIENCE_PACK_ORDER[:level]`.  `None` (level past the end) = full endgame (all YAFC-accessible techs).  Techs requiring only milestone packs are accessible (recipes unlocked, tech_prod bonuses applied).
- `SCIENCE_TARGET` — derived from `SCIENCE_LEVEL`: `SCIENCE_PACK_ORDER[level:level+1]`.  Lab weights are computed from techs whose ingredients ⊆ MILESTONE ∪ TARGET with at least one TARGET pack (i.e. techs not yet accessible).  `None` or empty → all non-accessible techs (or all techs if MILESTONE is also None).
- `RESEARCHED_TECHNOLOGIES` — individual tech names accessible regardless of milestone.  Baseline: `["hidden-mining-fluid-autounlock"]`.  L0 extends with `automation`, `wood-processing`, `moss-mk01`, `coal-processing-1`, `soil-washing`, `botany-mk01` so the LP can bootstrap automation-science-pack itself.
- `TURD_SELECTIONS` — loaded from file; set via `--turds` CLI arg
- Cost weights: `ITEM_LOGISTICS_COST`, `FLUID_LOGISTICS_COST`, `HEAT_LOGISTICS_COST`, `PORT_COST`, `SIZE_COST`, `MODULE_COST`, `RAW_RESOURCE_COST`
- `BEACON_COUNTS_TO_TRY = (1,)` — a SINGLE AM5-FM5 beacon, set for **YAFC-export fidelity** (the 5-beacon optimum isn't representable as YAFC's diminishing beacon profile; see `yafc_export/CLAUDE.md`).  Set `(5,)` for the true LP optimum if you don't need the export (LP is linear so the optimum per beacon is always 0 or max).
- `MAX_CREATURE_LEVEL` — dict-like cap (default `2`) on PyAlienLife **animal/plant** module tiers (mk01..mk04: the bred-up creature-as-module AND its functional add-on modules), since higher tiers need deep bootstrap loops in-game.  Does NOT touch regular speed/prod/efficiency modules, py-sawblade, or vatbrain.  Closed **allow-list** (`_CREATURE_MODULE_FAMILIES`, 42 families): a category not listed is never capped → forgetting one fails SAFE.  Override per creature, e.g. `MAX_CREATURE_LEVEL["dhilmos"] = 3`.  Applied in `load_data` (post-cache) by `_apply_creature_level_cap` (drops modules above cap; raises if a family is left empty).  Two encoding gotchas handled by `_module_tier`/`_creature_family`: **zipir** tiers are bare digits `zipir1..4` (not `-mkNN`); **sap** is split across categories `sap-mk01..04`.  sap's recipes tier-gate `allowedModuleCategories` (`sap-mk03` needs a sap-mk03/mk04 module), so capping orphans the sap-mk03/mk04 *recipes* — `_cap_orphaned_recipes` drops them from `accessible_recipes` (lower-tier sap recipes still make the good) so the recipe-coverage invariant stays clean.  Tests in `tests/test_creature_level_cap.py`.
- `RECIPES_HIGHEST_TIER_ONLY = True` (baseline).  L0 sets it `False` (allow all mk00 crafters for bootstrap).  TURD search workers also use `True` for speed.
- `MINING_PRODUCTIVITY_TIER`, `PUMPING_PRODUCTIVITY_TIER` — 0 = auto from milestone
- `OUT_DIR = "out"` — output directory; overridden by `--out-dir` (per-worker isolation in the parallel sweep).

### `Variant` dataclass
One LP flow variable: a (recipe × crafter × prod-module-level × beacon-count) combination.  
Fields: `var_id`, `inputs`, `outputs`, `obj` (objective coefficient), `et` (seconds/run), `recipe_name`, `crafter_name`, cost breakdown fields.

### Pipeline (`run_optimizer`)
```
load_data()
  → _load_raw_data()          parse + cache factorio_data.json (expensive; cached across trials)
  → apply_turd_selections()   modify accessible recipe/crafter sets per TURD choices
generate_all_variants()       or generate_variants_patched() in TURD search
  → make_recipe_variant()     for each recipe × crafter × modules × beacons
  → make_lab_variants()       synthesized from tech pack requirements + hardcoded lab-speed bonuses
  → _make_fuel_conversion_variants()  abstract fuel-group goods
  → generate_fluid_temp_conversions() heat downgrade chain + fluid acceptance pools
  → _make_script_generator_variants() geothermal, aerial turbines, etc.
  → _make_tailings_pond_void_variants() liquid overflow disposal
build_and_solve()
  → GLOP (OR-Tools) LP; on ABNORMAL retries with relaxed solution_feasibility_tolerance=1e-3,
    then Phase-1 disposal-relax retry; HIGHS subprocess only if HIGHS_FALLBACK=True or
    PYANO_LP_SOLVER=HIGHS env var is set (off by default — Windows in-process bridge crash risk)
validate_solution()
write_outputs()
```

### FluidHeat fuel model (energy-source fuel consumption in `make_recipe_variant`)
A machine with a `FluidHeat` energy source burns fluid for power.  How much it burns depends on whether it's a **generator** or a **crafter**, and the optimizer mirrors YAFC's `RecipeParameters.CalculateParameters` exactly: the discriminator is the recipe's **`scaleProductionWithPower`** flag (set on the synthetic `generator.electricity` recipes).
- **Generator** (gas/steam turbines, `mdh`, `py-turbine` — flag set): burns its full `fuelConsumptionLimit` (`et × fuel_limit`), and its electricity output scales to match (`power_scale = fuel_limit × effectivity`).
- **Crafter** with a FluidHeat source but a normal recipe (the only case: `neutron-absorber-mkNN`, running `plutonium-shuffle`/`neutron-absorbston`): burns only its **actual power** `et × basePower/effectivity` — `fuelConsumptionLimit` is just an upper cap, not the burn rate.  `neutron-absorber` has `basePower ≈ 1e-6`, so it burns ~0 fuel.
- **The generator/crafter bug that was here**: the fuel-input branch keyed on `fuel_limit > 0` alone (no flag check), so it charged `neutron-absorber` the *generator* rate (`et × fuel_limit`).  At boric-acid's `heatValue = 0.01 MJ/unit` that's ~200 boric-acid/machine/s of phantom demand, which forced the LP to **overproduce boric-acid** (522/s, ~7 real) with no in-game counterpart — surfaced as a large `boric-acid` surplus in the YAFC export.  Fixed by gating on `scaleProductionWithPower` (the same flag the output-side `power_scale` already used).  `solar-tower-building` (a FluidHeat boiler) is unaffected — it has `fuels: []`, so it never enters the branch.
- **Fuel-temperature cap (reactors)**: YAFC also caps a FluidHeat fuel's *temperature* at the consumer's `workingTempMax` and discards the excess heat — usable MJ/unit = `(min(fuelTemp, wtMax) − wtMin) × heatCapacity`, ≤ the fluid's full `heatValue`.  `_make_fuel_conversion_variants` now applies this cap for `FluidHeat-reactor` groups (and `_build_fuel_groups` puts `(wtMin, wtMax)` in the reactor key so different-`wtMax` tiers get distinct energies).  In practice only **`puo2`** hits it (temp 9999, but its temperature is a field, not an `@T` suffix, so it escapes the `_valid_fluid_heat_fuels` `@T`-filter that already keeps `uf6@T`/`steam@T`/etc. in range): a `wtMax=3000` MOX-mk03 uses only `0.24` of puo2's `0.80` heatValue, so the optimizer was under-producing puo2 ~3× (a real 0.21/s deficit shown in YAFC).  Now puo2 balances.  Generators keep `heatValue` (their `@T` fuels are already in-range, and capping would perturb the `power_scale` electricity model).  Sweep 96/96; boric-acid and puo2 balance at every level.

### Heat-energy fuel model (`energy_type == "Heat"` branch in `make_recipe_variant`)
A `Heat`-type crafter (heat-pipe consumers: incubator, electric-furnace, advanced-foundry, simik-den, cracker, …) draws `basePower` MW from a `heat@T` (or bare `heat`) good — each unit = 1 MJ.  Like every other energy branch, that draw must be scaled by the **module/beacon/TURD energy-consumption multiplier** — speed modules add ~+150% power each, amplified ~5× by an AM/FM beacon, so a moduled+beaconed heat crafter really draws ~20× its base power.
- **The bug that was here**: the Heat branch charged a flat `et × base_power` and **omitted the consumption multiplier** (unlike the Electric, SolidFuel/FluidFuel, and FluidHeat-reactor branches, which all apply `eff_factor`).  So a beaconed/moduled heat crafter was charged far too little heat — e.g. `zogna-bacteria` on `incubator-mk03` (basePower 9) with 3× productivity-module-3 + an AM5-FM5 beacon of speed-module-3 should draw `9 × 22 ≈ 199 MJ/s` per building (`22 = 1 + 3×2.0 prod + 5×2×1.5 beacon`), but was charged 9.  The LP therefore **under-provisioned heat** — the YAFC export's `imbalance_report.txt` showed `heat@T` deficits of ~45–72% relative at L5–L11 (e.g. L9 `heat@3000` prod 35.86 vs cons 89.29).  A real plan-correctness bug (the factory would be heat-starved in-game), not just an export cosmetic.
- **Fix**: the Heat branch now computes the same `eff_factor` as the FluidHeat-reactor branch (efficiency-module fill `max(MIN_ENERGY_CONSUMPTION, 1 − reduction)` for the base variant, else `max(MIN_ENERGY_CONSUMPTION, 1 + mod_consumption + beacon_consumption + turd_cons)`) and charges `et × base_power × eff_factor`.  Heat-energy crafters now include the module/beacon consumption penalty.  After the fix all `heat@T` goods balance (net ≈ 0) at every level; the only residual heat imbalance is the small (~1–3%) export-side speed/TURD reproduction effect.  Control cases that already balanced stay balanced: `bio-sample-icd` (incubator, no modules → ×1) and `simik-den` recipes (creature simik modules have `baseConsumption = 0` → ×1).  Sweep 96/96.

### LP structure
- Variables: one non-negative flow per Variant
- Production targets: `lb = target, ub = inf` for goods in `PRODUCTION_TARGETS`
- Pure byproducts (no consumer in LP): **never free disposal**.  **ONE unified scheme** for both default and `--epsilon` mode (the old `REMOVE_PURE_BYPRODUCTS` dead-end-prune mode was retired — see "Consolidation" note below).  Every no-consumer good stays in the LP, pinned at **`lb = ub = 0`** (or **`= ε`** under `--epsilon`, so it gets a shadow price).  A `-sd ≥ 0` disposal slack at `DISPOSAL_PENALTY = 100,000` is added **only to the "forcing-risk" goods** — those with ≥1 *joint* producer (a recipe that also NET-produces a consumed good), computed once by `_compute_forcing_risk(net, lp_produced, lp_consumed)` and shared by the main LP and both Phase-1 detectors.  Why: a strict pin caps **every** NET producer of a no-consumer good at ≤target/coeff, so a joint producer would be capped → its consumed co-product starved → genuine `PRIMAL_INFEASIBLE` (the `ForcingAndImpliedFreeConstraintPreprocessor` reports it, but it's real — confirmed infeasible with `use_preprocessing:false` and across every GLOP param; not numeric).  The slack lets that recipe overproduce the byproduct (disposed at penalty) while the pin still prices/closes it.  The ≈368 **dead-end-only** no-consumer goods (no joint producer) need NO slack — their dead-end producer satisfies the strict pin harmlessly (forced to **0 at net=0, exactly as the old prune did**, or to ε at net=ε).  `_compute_forcing_risk` uses **NET** coefficients, so a catalyst recipe that consumes==produces a good (dig-site creatures, `*-turd`) is correctly NOT counted as a producer.  Keeps the slack-column count at **≈4–7/solve instead of ≈375** (light on the basis).  The *symmetric* case — a consumed/balanced good in a joint recipe that needs disposal — is handled by `_find_phase1_surplus_goods_detailed` (balanced-surplus relaxation).  Result: deterministic, sweep **96/96**, 3300+ priced goods.  Closes the free-sink leak (overproduction always costs `DISPOSAL_PENALTY`).
  - **Consolidation (vs the old two-mode design)**: dropping the dead-end prune (`_filter_pure_byproduct_producers`, now defined-but-unused) is *optimum-preserving at most levels* (dead-end-only goods pinned at net=0 force their producers to 0, exactly as removing them did → base L11 etc. match to the digit) but at **food-chain levels** (base/hardmode L1, hmpb L2) the no-ε optimum drops a few % because keep-pure restores legitimate *penalized* disposal routes the prune had deleted (e.g. a real recipe that converts surplus brain → a forcing-risk byproduct disposed at 100k — cheaper than direct disposal, still penalised, **not** a free leak).  In `--epsilon` mode many more goods are now ε-pinned (fewer exclusions) → more shadow prices, at the cost of higher ε-inflation **only at tiny-target levels** (L1, where real cost ≈ ε·Σprice — a known scale artifact; negligible at L5–L11).
- Balanced goods (have both producers and consumers): `lb = 0, ub = 0` by default — **forced reprocessing**, matching Pyanodons design. Phase-1 LP (`_find_phase1_surplus_goods_detailed`) identifies goods where exact balance is mathematically impossible (joint-production output with no consumer scaling possible) and relaxes those on retry — keeping the `lb=ub=0` equality but adding a slack column `sd ≥ 0` with penalty `DISPOSAL_PENALTY = 100,000` so the LP only overproduces them when constraints actually require it (never gratuitously to skip a paid recycling chain).
- Orphan inputs (no accessible producer): `lb = 0, ub = inf` with slack column `+s ≥ 0` penalised at `ORPHAN_PENALTY = 100,000`. Critical-path exemption restores cascade-dropped variants when production targets become unreachable.
- **Slack semantics**: orphan-supply (`+s` phantom production) and disposal (`-sd` phantom disposal, on BOTH no-consumer byproducts and Phase-1-relaxed balanced goods) get slack columns, all penalised at 100,000/unit so they're truly last-resort. Non-relaxed balanced goods get *no* slack — strict net = 0.  `lp_relaxations.json` → `disposal_slacks_used` + `orphan_slacks_used` is the full list of unbalanced goods (also rolled up by `_check_all_levels.py`).
- Epsilon mode: `lb = ε, ub = ε` on every balanced good to pin shadow prices; eps-Phase-1 (uses both `sp + sn` slacks because *either* over- or under-production can prevent reaching exactly `net = ε`) detects goods where ε > 0 is infeasible and sets them to ε = 0.
- ABNORMAL retry: GLOP occasionally needs rhs perturbation larger than `solution_feasibility_tolerance` (1e-4 default). On ABNORMAL, retry with `solution_feasibility_tolerance: 1e-3` — the underlying solve is fine, just numerically tight; 1e-3 is just above the empirical worst-case (~8e-4), avoiding the masking risk of looser tolerances.

### Consolidation penalty (`--consolidate`, default OFF)
The bare LP minimises per-unit cost, so it happily spins up a *tiny* stand-alone build whenever it shaves any cost at the margin — fragmenting a good's production across many recipes.  For a real player each distinct recipe is a separate factory block to design/route/build, an overhead the per-unit objective ignores.  `--consolidate` adds a **soft per-recipe penalty** (`_solve_with_consolidation` + `_consolidation_extra_obj`) that pushes the LP toward fewer, larger builds.  Key design choices:
- **A fixed charge per recipe is non-linear (L0) ⇒ not directly LP-expressible**, and any *static* per-flow penalty taxes big builds more than small ones (backwards).  So the penalty is a **reweighted-L1 surrogate**: solve once (Pass 0, no penalty) to measure each recipe's build effort `a_r = Σ flow·capital` (capital = logistics+size+mods+port, same split as the planner; raw/operating excluded), then re-solve with an extra objective coefficient `w_r·capital_v` per variant where `w_r = α/(a_r+δ)`.  Low-usage recipe → small `a_r` → large `w_r` → taxed hard (≈α/δ per unit capital); heavily-used recipe → `w_r→0` → ~free to scale.  In the limit the per-recipe penalty → α (a fixed charge), so dropping a recipe saves ≈α and the LP consolidates only when the real-cost increase to do so is < α.
- **SOFT, not a hard prune.**  Disabling sliver producers (`ub=0`) can break the LP — alternative recipes exist precisely to balance byproducts (forced reprocessing), so a sliver is sometimes load-bearing.  The penalty only raises *cost*, never touches a constraint, so a balance-required recipe still runs (it just pays).  The LP never goes infeasible from consolidation; on any solve failure `_solve_with_consolidation` reverts to the clean Pass-0 result.
- **Mechanism = the mirror of `pyano_planner._make_continuity_hook`** (which *discounts* reused structures).  Here the penalty rides in the module global `_CONSOLIDATION_EXTRA_OBJ` (read by `_do_build_and_solve`'s objective loop) rather than mutating `v.obj`, so it flows through every internal ABNORMAL/Phase-1/ε re-solve automatically and leaves `v.obj` / `cost_*` / `obj_share` reporting pristine (real cost, penalty-free).  None on every non-consolidate path ⇒ planner / TURD-search / default runs are byte-identical (verified: plain L2 = `122,647,303.80`, same as the consolidation Pass-0).
- **Knobs**: `α = CONSOLIDATION_STRENGTH × mean active-recipe capital` (`--consolidate [α]`, default 0.5 — higher ⇒ more aggressive, higher premium); `δ = CONSOLIDATION_DELTA_FRAC × mean capital` (`--consolidate-delta`, default 0.05 — the sliver/real threshold); `CONSOLIDATION_ITERS` reweight passes (`--consolidate-iters`, default 1 = 2 solves total; reweighting recomputes `w_r` from the latest solve each pass).
- **Reporting**: a `[consolidate]` summary line (builds before→after, real-cost premium %, penalty total, recipes consolidated away) + a `consolidation` block in `lp_relaxations.json`.  The headline real cost is `objective − penalty_total` (penalty excluded, like disposal/orphan slacks).  Under `--epsilon` the reported real cost still carries the (sub-2%) ε-inflation, and shadow prices are mildly penalty-perturbed — `--consolidate` is primarily a *factory-shape* tool, not a shadow-price tool.  Sample: base L2 α=0.5 → 190→186 builds for +0.25%.

### Phase-1 detection LPs
Two separate Phase-1 LPs are used for different questions; both minimise `Σ slack` with uniform 1.0 coefficients:
- **`_find_phase1_surplus_goods_detailed`** — `sn`-only. Constraint: `net − sn = 0`. Question: "can the LP satisfy net=0 for every balanced good?" `sn[g] > 0` ⇒ unavoidable surplus, relax `g`. Phase-1 INFEASIBLE ⇒ real chain breakage (production targets unreachable, not maskable). The deficit-absorber `sp` was deliberately removed because allowing phantom supply would hide chain-breakage bugs. **Must mirror the main LP** (it's a relaxation of it): forcing-risk no-consumer goods get free disposal (`net ≥ 0`, they have a main-LP slack); **balanced AND dead-end-only no-consumer goods both get the `sn` detector** (`net ≥ 0` with `sn` penalised) — *not* a strict net=0 pin, because ~368 strict equality rows here destabilise GLOP's preprocessor after the ε-pass dual-simplex solve (false PRIMAL_INFEASIBLE → empty result → the food-chain surplus goes undetected and the main LP is then INFEASIBLE with nothing flagged). The `sn` relaxation lets a dead-end *consumer* (e.g. `meat→waste`) run only at a penalty, so the minimiser surfaces the food-chain surplus as either the balanced input or the waste byproduct — whichever it flags, the main LP's `disposal_goods` branch slacks it and becomes feasible. Synthetic `_`-prefixed goods are strict net=0 (mirror the main LP) with no detector (would let Phase-1 hide real surpluses via meaningless synthetic disposal).
- **`_find_eps_phase1_exclusions`** — `sp + sn`. Constraint: `net + sp − sn = ε`. Question: "can we force net=ε simultaneously on every balanced good?" A good can fail to reach ε from either direction (`sn > 0` = forced above ε, `sp > 0` = forced below ε); both are legitimate reasons to exclude `g` from ε pinning (set ε=0 for that good). Without `sp`, the algorithm would miss "forced below ε" cases, and Pass 1 would fail at LP solve time instead of getting a clean exclusion list.

### Layer-1 invariant checks (`_check_invariants`, in `validate_solution`)
Cheap (<100 ms) consistency checks over every solved LP; silent on PASS, print `[FAIL]`/`[WARN]` otherwise.  `_check_all_levels.py` parses the `Invariant checks: N FAIL` line and **fails the sweep on any FAIL**, so these are real correctness guards, not just diagnostics.  Tests in `tests/test_invariants.py` (35 cases) exercise each check's silent-on-clean and fire-on-broken behaviour.
- **Coverage (recipe/crafter)** is driven by a **generation ledger** (`_GENERATION_LEDGER`, populated by `_generate_recipe_variants` during the FULL generation; `_new_coverage_ledger()`).  It records the generator's OWN emit/skip decisions (`recipe_emitted`/`recipe_eligible`/`crafter_emitted`/`crafter_eligible`), so a FAIL = "a *functional* crafter (baseCraftingSpeed>0) was offered to `_make_crafter_variants` for an accessible recipe but produced nothing" (the wpu-turd / sawblades signature).  This is what stops the old false FAILs: tier-filtered crafters (`RECIPES_HIGHEST_TIER_ONLY`), placeholder recipes (empty I/O), dead zero-speed crafters, and variants later removed by dedupe / orphan-filter never enter the eligible sets.  The patched TURD-search path passes `coverage_ledger=None` → coverage skipped (base cache already validated).
- **Correctness FAILs**: `target_producer` (every PRODUCTION_TARGET has ≥1 producer variant — else LP silently solves at 0), `target_production` (realised output meets the lb), `free_sink` (a balanced good overproduced with **no** disposal slack = an unpenalised free-disposal leak — excludes goods in `disposal_slacks`, which are the forcing-risk + Phase-1-relaxed goods allowed a paid surplus), `balance_deficit` (net<0 on a non-orphan good = a masked chain break — gated by BOTH an absolute (`DEFICIT_ABS=1e-3`) AND a relative (`DEFICIT_REL=1e-5` of throughput) threshold, symmetric with `free_sink`, so GLOP's no-ε equality-tolerance noise on a high-flow good — e.g. `oxygen ≈ −0.001` on a 10 M/s flow = 1e-10 relative at hardmode L11 — is not a false FAIL), `objective` (positive + finite).
- **`shadow_price_sign`** (ε mode only) checks **production targets only** — their inequality `lb` constraint guarantees a positive dual.  It must NOT check balanced intermediates: their net=0 *equality* row leaves the dual sign free, so a large negative dual is legitimate joint-production / byproduct-credit economics (e.g. `brain-cartridge-04 ≈ -61700` at hmpb L7–L9 — a former false FAIL).
- **WARNs**: `fuel_group` (consumer-only = a crafter can't be fuelled; producer-only is benign tier-filter residue, not flagged), `lab_weights` (non-science-pack ingredient), `orphan_whitelist` (orphan ∉ `EXPECTED_ORPHAN_INPUTS`), `lab_construction_flow` (research leaking through a lab-building construction recipe; threshold is ε-aware — 0.05 under `--epsilon` since the lab item is ε-pinned and runs its construction recipe at ε-rate, 1e-4 otherwise).

### Mod-config detection (`_load_raw_data`)
- `ALLOW_MINING_RECIPES` is set automatically based on PyBlock presence: detection via signature recipe `automated-screener-mk00`. PyBlock removes ore from the map, so basic mining mechanics are non-functional; non-PyBlock configs (base, hardmode-only) need them as the canonical raw-resource path.

---

## TURD system

**TURD** = Technological Upgrade and Research Device (PyAlienLife mechanic).  
Each TURD is a permanent per-force choice between 2–3 sub_tech options for a building/creature/process category. The choice:
- Replaces some recipes with better/different ones (recipe-replacement effects)
- Unlocks new recipes (unlock-recipe effects)
- Adds hidden module bonuses to affected crafters (module-effects)

### Per-level integratability gate (`_gate_turds_by_integratability`)
TURD selections are picked once (endgame-optimal, by the search), but a TURD that's optimal at L11 can be **infeasible / not-yet-usable at lower levels** — a Pyanodons reality, not a bug.  Example: the `yaedols=duct` TURD replaces every `yaedols-X` recipe with a `yaedols-X-hot-air` recipe that co-produces **`cold-air`**, whose only consumers (`cold-air-barrel`, `cold-clean-air`, `cold-air-pyvoid-gas`, …) need `chemical-science`; below that, making the needed `yaedols` forces stranded `cold-air`.  So `run_optimizer` gates each selected TURD **per SCIENCE_LEVEL** before `apply_turd_selections`: a TURD with recipe effects is enabled iff
  1. **≥1 of its new recipes is usable now** (`requiresMilestones ⊆ SCIENCE_MILESTONE`), AND
  2. **for every NEEDED good G the TURD's usable recipes make, ≥1 of those recipes makes G CLEANLY** (no stranded byproduct).  Held iff some needed G is producible ONLY via stranding recipes — then making G via this TURD forces an unusable byproduct in.  (`consumed_now` = goods consumed by any recipe usable now (req ⊆ milestone), or a target; an output ∉ it is *stranded*.)

  **The granularity must be PER-NEEDED-GOOD** — neither "any recipe strands" nor "every recipe strands" is right.  *"any → hold"* OVER-holds: vrauks's newest paddock tier strands its building, but its lower `*-with-lamp` tiers make `small-lamp` cleanly → shouldn't hold (and "any" made the held set non-monotonic — held/free/held as each tier unlocked one milestone before its `*-pyvoid` disposal).  *"every → hold"* UNDER-holds: guar has a dead-end recipe so not-every-strands, yet `guar` is producible ONLY via `guar-1-guarpulse` which strands `zinc-nanocomplex` → must hold, else the LP force-disposes zinc-nanocomplex (~5M cheaper held at L7).  Per-needed-good gets both: holds **yaedols** (every `yaedols-X-hot-air` strands `cold-air`) and **guar** (only `guar` producer strands), NOT **vrauks/numal** (`small-lamp`/`barrel` have a clean producer recipe) or **cc** (`caravan-turd` is a dead-end — makes no needed good).  Held set is **monotonic per TURD**.  **Endgame-safety:** at endgame every good has a consumer (≥ a `*-pyvoid`) → nothing strands → 0 held → search pick preserved exactly (base L11 = 126,536,319).  *Conservative edge:* only the TURD's OWN recipes are inspected, so a needed good producible only-via-stranding WITHIN the TURD is held even if it has a clean NON-TURD producer (sap/tuuphra at L5 — `bulk-inserter`/`starch` from elsewhere); pessimistic but safe.  Checking non-TURD producers structurally is too fragile (barrel/spoilage inverse-pairs masquerade as clean sources — wrongly un-held yaedols in testing); airtight test = feasibility re-solve.  A held TURD reverts to NOT_SELECTED (old recipes — pre-research) until it integrates; module-only TURDs always on.  Held TURDs printed + in `lp_relaxations.json` → `turds_held_back`.  **`requiresMilestones` semantics** (confirmed): "this recipe can be **used** here" (ingredient chain accessible) — NOT "the TURD is researchable here"; `yaedols-1-hot-air` vs `yaedols-4-hot-air` differ only because the latter needs `bacteria-1-barrel` (→ `chemical-science`), same TURD/crafters.  `apply_turd_selections._milestone_ok` already drops a TURD's not-yet-usable recipes, so a mixed early/late TURD still turns on for its usable tiers.

### turd_parser.py
- Reads `pyalienlife_*.zip/prototypes/upgrades/*.lua`
- Outputs `out/turd_definitions.json`: `{master_tech: {module_category, affected_entities, sub_techs: {name: {effects: [...]}}}}`
- **Two files need hardcoded injection** (use imperative `table.insert` patterns the regex parser can't handle):
  - `creature.lua` → `_inject_creature_chamber_effects()` (respiratory + cc sub_techs)
  - `slaughterhouse.lua` → `_inject_slaughterhouse_effects()` (laser-cutting / mercy-killing / lard-machine)
- Regenerates only when mod zip is newer than output (or `--force`)

### TURD upgrades by mod gate
- `BASE_UPGRADES`: biofactory, compost, creature, incubator, slaughterhouse, arthurian, dhilmos, dingrits, korlex, fawogae, moss, scrondrix, vonix, yaedols
- `PYHIGHTECH_UPGRADES`: fwf, cadaveric, moondrop, auog, arqad, phadai, phagnot, sponge, tuuphra, ulric, vrauks, xyhiphoe, seaweed, wpu
- `PYALTENERGY_UPGRADES`: atomizer, bioreactor, zungror, numal, data-array, xeno, fish, cottongut, guar, kicalk, rennea, navens, antelope, bhoddos, genlab, grod, research, yotoi, cridren, kmauts, trits, ralesia, mukmoux, simikmetalMK01–06, sap, bioprinting, zipir

### Dig-site creatures (creature TURD)
`nexelit-from-<food>-<creature>` recipes: YAFC only exports mining time; optimizer patches in walking time.  
`cc` sub_tech: +35% creature movement speed → shorter walking time → `<recipe>-turd` parallel variants.  
Creatures: digosaurus (speed 0.076 t/tick), thikat (0.070), work-o-dile (0.070).

### pyano_turd_search.py
- Coordinate-descent: start all NOT_SELECTED; iterate over all master_techs, pick best sub_tech
- Workers: `use_patched=True` (reuse base variant cache) + `RECIPES_HIGHEST_TIER_ONLY=True` for speed
- Saves `out/turd_selections.json` on every improvement
- Logs to `out/turd_search_log.txt` and `out/turd_search_run.txt`
- Final pass: full non-patched generation with all tiers to get exact result

---

## Full sweep — `_check_all_levels.py`

Verification harness: runs `pyano_optimizer.py` at every `SCIENCE_LEVEL` (0..11) × both ε-modes (default + `--epsilon`) × every supplied data file, in parallel.  Used to confirm a change (annotation cleanup, solver tweak, new TURD heuristic, …) hasn't regressed any milestone tier or data-file variant.

**Per-solve invocation**: `python pyano_optimizer.py --science-level N --data-file PATH --out-dir <per-worker> [--epsilon]`.  No tempfile-patching; the optimizer's CLI exposes everything the sweep needs.

**Parallelism**: `concurrent.futures.ThreadPoolExecutor` with `--parallel N` workers (default 4).  Each worker = one data file = a sequential level/ε grid.  Subprocesses release the GIL, so threads suffice.

**Output isolation** (the key correctness requirement under concurrency):
- Per-worker optimizer dir: `out/level_check/<tag>/` — every LP-output file (`factory_summary.json`, `lp_relaxations.json`, `lp_model.lp`, …) lives here for the duration of that worker's runs.  Workers never share an `out/`.
- Per-worker log: `out/level_check_logs/<tag>.log` — concise per-solve summary lines (status, objective, research production, ε-inflation, relaxations).
- `<tag>` is derived from the data file basename: `factorio_data.json` → `base`, `factorio_data_hardmode_pyblock.json` → `hardmode_pyblock`, etc.

**Per-solve checks** (in `check_result`):
- LP status must be OPTIMAL or FEASIBLE
- Research production must equal the target (PRODUCTION_TARGETS["research"], read from the optimizer's stdout to handle L0/L1 bootstrap targets)
- ε-inflation < 2% under `--epsilon` (warn-only above)
- Orphan-slack consumption, HIGHS-fallback usage, Pass-2 fallback are reported as INFO

**Per-file SUMMARY + RELAXATIONS report** is appended to each `<tag>.log`; a combined cross-file summary prints on stdout.

**Timing baseline** (all 4 data files, all 12 levels, both modes — 96 solves):  ~2:45 wall-clock on 4 workers vs ~7:45 sequential.  Most levels solve in 2–5 s; L9–L11 with `--epsilon` are the slowest at 10–20 s each.

CLI summary:

```bash
python _check_all_levels.py                          # all levels × both modes × default data file
python _check_all_levels.py --levels 5 7 8           # specific levels only
python _check_all_levels.py --no-eps                 # skip --epsilon mode
python _check_all_levels.py --data-file A.json B.json  # parallel across multiple data files
python _check_all_levels.py --parallel 2             # limit parallelism
python _check_all_levels.py --timeout 1200           # raise per-solve timeout (default 600 s)
```

Exit code is 0 iff every solve passed.

---

## pyano_planner.py — multi-milestone build planner

The optimizer answers "what is the cheapest factory **at one science level?**"  The planner answers "what single factory should I **actually build and grow** across all 12 levels to minimise total **player time**?"  It imports `pyano_optimizer as po` and drives it as a library — `po.VERBOSE = False`, then `run_optimizer(..., write_files=False, return_solution=True, pre_solve_hook=…)` per level — so it never shells out to the optimizer or reads `factory_summary.json`; it works on the live solution object.  All output lives in `out/plan/`.

### The model (why it's not just "solve each level")
- **Structure σ = the recipe alone** (`structure_key`, recently normalized to recipe-only).  Crafter mk-tier/family, modules (incl. productivity), and beacons are all collapsed away: tier/module swaps are free or plannable via the per-step max-building counts, and beacons aren't a planner choice (variant generation emits only the single best beacon per level, so the optimizer already made that call).  The key keeps a `(recipe, "", "")` tuple shape so the crafter/descriptor slots can be re-populated if beacon/module choice ever becomes a planner decision.  A **rebuild** = a good's σ (recipe) changing between milestones.
- **Cost split** per `Variant`: `capital` = logistics+size+mods+port (one-time build effort); `operating` = raw (ongoing, rate-invariant).  Penalty slacks (disposal/orphan) are excluded from both — surfaced separately as `penalty_total`.
- **Research rate R_L is a decision, not a constant.**  Player time at a level = effort (∝ capital·R) + wait (= W_L / R).  Minimising gives the EOQ optimum `R_L* = √(GAMMA · W_L / c_L)`, so the rate is small early (cheap, low-stakes levels) and large late.  `GAMMA = beta/alpha` is the single time-vs-effort knob (`--gamma`, default 0.0125).  `W_L` = research work to clear the level (`po.milestone_research_work`); endgame's infinite research is approximated as `W_CAP` (=5) levels' worth.
- **Expand-only capacity**: a structure reused across levels is built **once to its peak** machine count (capital is homogeneous in the rate, so each level's capital is scaled to its R_L and the max is taken).  Reuse is exactly what shrinks total effort vs the naive "tear down and rebuild every level" strawman.

### Key entry points
- `precompute(levels, gamma, continuity, …)` — solve every milestone, archive per-good/per-structure flows + capital/operating split + W_L + EOQ estimate.  `continuity=True` adds a tiny objective discount (`_make_continuity_hook`) on variants whose σ was active at the previous milestone, breaking LP ties toward **reuse** instead of an equal-cost swap (spurious churn).  Writes `level_<L>.json` + `goods_<L>.json` rescaled to the EOQ schedule.
- `churn_report` / `swap_report` — quantify real recipe change between adjacent milestones; `swap_report` ranks per-good primary-structure swaps by capital at stake (the concrete avoidable rebuilds).
- `build_good_menus` / `build_structure_menu` — per-good, per-level "who produces this good" view + the candidate-structure menu the DP consumes.
- `solve_plan(discounts=(0, 0.5), …)` — the headline rebuild-minimising plan: re-solve every milestone as a **real, balanced LP** (never a union of structures, which would break forced reprocessing) biased toward reuse by a continuity discount; report expand-only effort + real cost vs the naive strawman across the discount sweep.  Writes `plan.json` + `plan_level_<L>.json` / `plan_goods_<L>.json`.
- `solve_plan_proactive(…)` — per-good switch-timing DP (`_segment_dp`) inside a coupling-accurate coordinate descent: decides *when* to rebuild each good to a more capital-efficient recipe.  Writes `plan_proactive.json`.
- `pareto(…)` — effort-vs-wait front by sweeping γ post-hoc (no extra solves; R_L = √γ·M_L ⇒ effort·wait = const, a hyperbola).  Writes `pareto.json` + `pareto.png`.

### Subprocess isolation (crash-safety)
Windows OR-Tools can crash after many in-process GLOP solves.  `precompute` resets `po._RAW_DATA_CACHE` / `po._TRULY_INFINITE_NAMES` and re-runs in-process for the default path, but the multi-solve `--proactive` path isolates **each level's LP in its own fresh process** via the internal `--worker <req.json> <out.json>` CLI (`_worker_solve` → `_spawn_solve` → `_spawn_many`, a `ThreadPoolExecutor`), so the orchestrator never accumulates the state that crashes.

### CLI
```bash
python pyano_planner.py                 # baseline catalog (level_*/goods_*/structure_menu.json)
                                        #   + continuity plan (plan*.json) + churn/swap reports
python pyano_planner.py --proactive     # also the DP rebuild-schedule plan (plan_proactive.json; +3-5 min)
python pyano_planner.py --pareto        # also the effort-vs-wait Pareto curve (pareto.json + pareto.png)
python pyano_planner.py --gamma 0.05    # time-vs-effort weight (higher ⇒ bigger/faster builds)
python pyano_planner.py --discount 0.5  # continuity / proactive reuse-bias strength
python pyano_planner.py --max-iter 4    # proactive coordinate-descent iterations
```
The planner always plans **around the saved TURDs** (`--turds auto`, same as the validated optimizer CLI) — without them the alien-life chains break and science packs collapse to orphan slack.

---

## YAFC project export (view a plan in the YAFC UI)

**Moved to its own subfolder — see [`yafc_export/CLAUDE.md`](yafc_export/CLAUDE.md).**  The Python exporter (`yafc_export/yafc_plan_export.py`) turns the planner's `out/plan/plan_level_*.json` into `yafc_export/out/yafc_project.json`; the C# `import-plan` subcommand (`../yafc-ce/CommandLineToolExample/PlanImporter.cs`) builds one viewable `.yafc` per level into `yafc_export/out/` (+ `imbalance_report.txt`).

Optimizer/planner touchpoints (the only parts that live in *this* code, not the exporter):
- `Variant.build` (in `make_recipe_variant`) carries the crafter/modules/beacons/fuel loadout the exporter needs; `pyano_planner._summarize_solution` threads it into active entries and also emits the export-only fields `fuel_group_blend`, `fuel_temp_consumption`, `fluid_variants`, `yafc_mining_productivity`, `yafc_productivity_tech_levels`, `turd_effects`.
- `BEACON_COUNTS_TO_TRY = (1,)` is set **for YAFC fidelity** (a single AM5-FM5 beacon imports exactly; the 5-beacon optimum isn't representable as YAFC's diminishing profile).  Set `(5,)` for the true optimum if you don't need the export.
- Two LP-correctness fixes were *discovered* via the export but live here (documented above, not in the export doc): the **FluidHeat fuel model** (generator-vs-crafter charge + reactor temperature cap — see the optimizer-architecture section) and the **`balance_deficit`** invariant's relative threshold.

The rest of this section (pipeline, commands, all design rationale: fuel/temperature splitting, productivity reconstruction, solve-and-rescale, the imbalance report, residuals) is in [`yafc_export/CLAUDE.md`](yafc_export/CLAUDE.md).


---

## Solver quirks and known issues

- **GLOP is the only solver on the default path; HIGHS is opt-in.**  GLOP uses primal simplex with relaxed tolerances (`dual_feasibility_tolerance=1e-5`, `solution_feasibility_tolerance=1e-4`).  On ABNORMAL, `build_and_solve` retries via env-var override with `solution_feasibility_tolerance=1e-3` (just above the empirical worst-case rhs perturbation ~8e-4).  If the LP is still INFEASIBLE, Phase-1 surplus detection identifies unavoidable byproduct overproduction and retries with those goods disposal-relaxed.  HIGHS is **not** automatic — `HIGHS_FALLBACK = False` because the OR-Tools HIGHS bridge created after GLOP crashes on Windows; flip the flag or set `PYANO_LP_SOLVER=HIGHS` to use the subprocess HIGHS path (`_highs_subprocess` → `_highs_helper.py`).
- **`--epsilon` is a meaningful two-pass per-good ε path** (replaces the old single-ε=1e-10 + dual-recovery chain).
  - Pass 1: uniform ε = `eps_pass1` (1e-4) on every balanced good to estimate shadow prices.
  - Pass 2: per-good ε_g = `clamp(target_inflation_per_good / |π_g|, eps_min=1e-7, eps_pass1)` — high-dual goods get tiny ε just enough to pin, low-dual goods stay at the floor.  Cuts ε-inflation from ~17% (uniform 1e-4) to ~0.6% on PyAnodons.
  - **ε passes use DUAL simplex** (`glop_params=DUAL_EPS_PARAMS` → `_do_build_and_solve`).  GLOP's *primal* simplex (the no-ε default) is numerically unstable on the mass of tight ε-equality rows and falsely reports INFEASIBLE — verified at hmpb L11 (`_diag_eps_pin.py`): pinning all ~2700 goods is primal-INFEASIBLE at tol 1e-4/1e-3/1e-2 but **dual simplex solves it OPTIMAL, robustly**; a random-400-good subset fails while first-400/all-via-dual succeed, so it's basis conditioning, not a structural conflict or a culprit good.  This is the mirror image of why the no-ε main LP keeps primal (dual ABNORMALs *there* — see [[factorio-lp-glop-tolerance]]): each simplex direction fails on the opposite problem.  With dual simplex the uniform Pass-1 solves at every level, so all goods are pinned/priced directly.
  - **Why ε-pinning matters (reliability rule): a shadow price is trustworthy ONLY for a good that carries flow.**  A zero-flow good's `net=0` row is non-binding, so GLOP returns a degenerate dual — an arbitrary vertex of a feasible range, e.g. `mdh` (very expensive) and `long-handed-inserter` (cheap) both come back at **−1.2566** at ε=0.  ε-pinning forces ε-flow → the cheapest producer enters the basis → the dual becomes the true marginal cost (`mdh`→57.8M, `long-handed-inserter`→84).  So `--epsilon` is exactly the mechanism that makes zero-flow goods' prices meaningful; it is **not** redundant.
  - `_find_eps_phase1_exclusions` detects goods where forcing net=ε is *structurally* infeasible and pins them to ε=0; fixed-point iteration handles cascades.
  - **Safety-net fallback** (rarely fires now dual Pass-1 solves): if Pass-1 still fails with `new_eps_zeros` empty (numerical, not a real ε-conflict), fall back to a ε=0 Pass 1, then ε-pin the goods at **zero flow** (pin by FLOW, not dual value — zero-flow goods have garbage non-zero duals so a dual test mis-classifies them); flow-carrying goods stay at ε=0.  If eps-Phase-1 found genuine exclusions and the retry still failed, or the ε=0 solve itself fails, ε mode aborts honestly.
  - Pass-2 ABNORMAL falls back to Pass 1 result rather than HIGHS — keeps ε-mode reliable.
  - **`shadow_prices.json` segregates by reliability**: flow-carrying goods (trustworthy duals) are the main top-level dict; zero-flow goods (degenerate duals) go in an appended `_zero_flow_unreliable` sub-dict so consumers don't mistake artifacts for real prices.  (Consumers that iterate must skip that key; name-lookups are unaffected.  The planner builds its own in-memory dict and is unaffected.)
- **`_find_phase1_surplus_goods_detailed`** handles main-LP INFEASIBLE by identifying balanced goods with unavoidable production surplus, then relaxing them to disposal-mode (`lb=0, ub=0` with a `-sd ≥ 0` slack penalised at `DISPOSAL_PENALTY = 100_000`).  Phase-1 INFEASIBLE means a real chain breakage (no slack relaxation can mask it).  **Both Phase-1 detectors use DUAL simplex + a sorted (deterministic) variable build order.**  Root cause of a former base-L1-`--epsilon` flake: these are tight equality systems (net=0 / net=ε rows) on which GLOP's PRIMAL `ImpliedFreePreprocessor` intermittently false-reports PRIMAL_INFEASIBLE, and the LP build order varied with `PYTHONHASHSEED` (iterating an unordered `set` of var ids) — so the same solve flaked run-to-run (seeds 1,3 INFEASIBLE; 0,2,4 OPTIMAL; ~⅓ pass).  Fix is two-part and addresses the cause, NOT a preprocessing disable: (a) `all_vids = sorted(...)` pins one stable build order; (b) `use_dual_simplex: true` avoids the primal preprocessor path entirely (same reason the ε passes use dual — see [[factorio-lp-eps-pass1-fallback]]).  → base L1 ε OPTIMAL across all seeds with identical objective, sweep stably 96/96.
- **OR-Tools HIGHS bridge bug**: when the solve goes through HIGHS, `dual_value()` and `reduced_cost()` return wrong values.  Affected writes (`shadow_prices.json`, `reduced_costs.json`) are intentionally cleared with a `_warning` payload rather than emitted as stale numbers — the solver is tagged `_used_highs=True` and `write_outputs` checks that flag.
- **Shadow prices — what's zero**: goods with non-zero primal flow get correct shadow prices.  Infrastructure items with zero primal flow (nuclear-reactor, steam-turbine-mk04, generator-2, offshore-pump, …) get dual=0 due to LP degeneracy — multiple optimal bases exist and GLOP picks one where those constraints aren't binding.  Use `_construction_costs.py` (dedicated larger-ε analysis) for those.
- **Electricity row split** (`ROW_SPLIT_GOODS = ("electricity",)`): the electricity balance row is split into `electricity_big` / `electricity_small` joined by a free auxiliary variable, partitioned by `τ = √(min·max)`.  Sum reproduces the original constraint; each half has ~√(max/min) tighter in-row coefficient ratio, stabilising the simplex basis.
- **Heat model**: 1 unit `heat@T` = 1 MJ regardless of T; heat is an entity ENERGY source with no `maximum_temperature`, so a hotter unit substitutes 1:1 for a cooler one — modelled (unchanged) as a free high→low downgrade CHAIN.
- **Fluid temperature (acceptance pools)**: a recipe fluid ingredient accepts a RANGE `[temperatureMin, temperatureMax]`; YAFC exports the exact satisfying produced variants as `ingredient.variants`.  A hotter fluid does NOT substitute past a consumer's `maximum_temperature`, and there is no in-game cooling.  So each multi-variant fluid ingredient consumes a synthetic `tpool|base|temps` good fed 1:1 by ONLY its acceptable produced variants (`_fluid_pool_spec` + the fluid branch of `generate_fluid_temp_conversions`); single-variant ingredients (and `uf6`, whose temperature encodes enrichment — see `FLUID_TEMP_NO_SUBSTITUTE`) consume their exact temperature, never fed from a hotter variant.  This REPLACED the old blanket high→low fluid downgrade chain, which ignored `temperatureMax` and let e.g. `outlet-gas-04@1000` be "cooled" back to `@15` and refed to a recipe accepting only ≤500 — a physically impossible loop the YAFC exporter then couldn't reconcile (`@1000 ∉ {15,250,500}`).  Pools are NORMAL balanced goods (orphan/disposal-slackable, demand-pulled so never gratuitously overproduced); `pyano_planner._summarize_solution` maps them back to the real ingredient good for the YAFC export (which already routes by `fluid_variants`).  Star topology (variant→pool), so no near-parallel columns — sweep 96/96, no conditioning cost.  Endgame optima rise where hot-fluid cheating was happening (base L11 ≈ +9%: Pyanodons makes steam hot and the old model "cooled" it free to feed low-temp steam consumers).
- **Negative duals**: can be legitimate for joint-production recipes (byproduct disposal) — balanced goods use equality net = 0, so the dual sign is unconstrained.
- **Drain / electricity thresholds (removed)**: the old `_DRAIN_MIN_MJ_PER_RUN` / `_ELECTRICITY_MIN_MJ_PER_RUN` filters are gone, superseded by the row-split + relaxed GLOP tolerances + ABNORMAL retry.

---

## yafc-ce (data export)

Fork of YAFC (Yet Another Factorio Calculator).  
Goal: export all Factorio prototype data to `factorio_data.json` via `CommandLineToolExample/Program.cs`.

- Factorio data: `D:\SteamLibrary\steamapps\common\Factorio\data`
- Mods: `C:\Users\borys\AppData\Roaming\Factorio\mods`
- Output: `yafc-ce/factorio_data.json`
- Schema: `yafc-ce/factorio_data_schema.md`
- Run: `dotnet run --project CommandLineToolExample -c Release -- <data> <mods> <output.json>`
- Modified file: `Yafc/Data/Mod-fixes/PyBlock.data-updates.lua` — mirrors PyBlock crash-site freeplay inventory into `data.script_enabled` so YAFC's accessibility analysis sees those recipes.
- Git is WSL2 only (not PowerShell); build/run via PowerShell `dotnet`.

---

## Mod setup
Installed: Pyanodon's base, PyHighTech, PyAlternativeEnergy, PyAlienLife, PyBlock, PyHardMode  
NOT installed: PyStarExpedition  
YAFC flags: `py-enable-decay` can be toggled via `--setting py-enable-decay=false` in run_tools.ps1
