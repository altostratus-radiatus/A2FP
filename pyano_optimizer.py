#!/usr/bin/env python3
"""
Pyanodon's modpack factory optimizer.

Minimizes a weighted combination of cost factors:
  - Logistics cost: total item/fluid flow through the factory
  - Size cost: production building footprints × machine-hours
  - Module cost: productive and beacon modules used
  - Raw resource cost: penalty for mining/extraction recipes
  - Construction cost: amortized one-time building/module/beacon cost (r × C)

Construction amortization: each recipe variant running at rate x_r needs
x_r × et machines. Their one-time build cost, divided by total production Q,
adds x_r × r × et × C to the effective input flow (r = 1/Q).  This makes
the LP correctly prefer cheap-to-build power sources and machines over exotic
ones that dominate on raw throughput alone.

Uses OR-Tools GLOP (pure LP) — each recipe configuration is a separate
flow variable; the LP naturally selects the cheapest set.
"""

from __future__ import annotations

import copy
import json
import math
import re
import os
import sys
from collections import defaultdict
from dataclasses import dataclass

from ortools.linear_solver import pywraplp

sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_FILE = r"..\yafc-ce\factorio_data_hardmode_pyblock.json"
# DATA_FILE = r"..\yafc-ce\factorio_data.json"
OUT_DIR   = "out"

# When True, write extra diagnostic files (all_variants.txt, anomalies.txt,
# diagnostics.txt, shadow_prices.json, reduced_costs.json, active_recipes.json,
# lp_model.lp).  factory_summary.json is always written.  Set via --quiet
# in main() or by callers (e.g. _construction_costs.py) that need suppressed output.
VERBOSE = True

# Research production target
PRODUCTION_TARGETS = {"research": 10000} # 10000
# PRODUCTION_TARGETS = {"clay": 10} # testing

# Objective weights — tune to explore different factory trade-offs
ITEM_LOGISTICS_COST   = 1.0    # per unit of item flow (inputs + outputs)
FLUID_LOGISTICS_COST  = 0.1    # per unit of fluid flow (10× cheaper than items)
HEAT_LOGISTICS_COST   = 10.0   # per MW·s of heat flow (passive heat pipes; simpler than fluids but limited range)
PORT_COST             = 0.5    # per i/o port per second of machine time (like SIZE_COST)
SIZE_COST             = 0.01   # per tile·second of machine footprint
MODULE_COST           = 0 # 0.1    # per module slot used (weighted by time)

# Consolidation penalty — discourage fragmenting production across many tiny stand-alone
# builds.  OFF by default.  When on (--consolidate), the optimizer solves once, measures each
# recipe's build effort (capital = logistics+size+mods+port), then RE-solves with an extra
# per-recipe objective penalty that is large for low-usage recipes and ~0 for heavily-used
# ones — a reweighted-L1 surrogate for a fixed charge per recipe.  This is the mirror image of
# pyano_planner's continuity DISCOUNT: instead of nudging the LP toward reuse with a small
# price cut, it TAXES tiny stand-alone builds so the LP prefers to scale an existing build.
# The penalty is SOFT, so a recipe genuinely required for byproduct balance can still run (it
# just pays) — the LP never goes infeasible, unlike hard-disabling sliver producers.  Adds one
# extra LP solve per reweight pass.  See CLAUDE.md "Consolidation penalty".
CONSOLIDATE              = False  # set via --consolidate
CONSOLIDATION_STRENGTH   = 0.5    # α = STRENGTH × mean active-recipe capital (fixed charge / recipe)
CONSOLIDATION_DELTA_FRAC = 0.05   # δ = DELTA_FRAC × mean active-recipe capital (sliver/real threshold)
CONSOLIDATION_ITERS      = 1      # reweight passes; 1 ⇒ 2 solves total (identify + penalise)
# Per-variant objective penalty {var_id: extra_coeff} read by _do_build_and_solve and applied
# on top of v.obj for the duration of a consolidation re-solve.  None ⇒ no penalty (the default,
# so planner / TURD-search / non-consolidate paths are byte-identical).  Set/cleared only by
# _solve_with_consolidation.  A module global (not a threaded kwarg) so it flows automatically
# through build_and_solve's internal ABNORMAL/Phase-1/ε re-solves without touching every call.
_CONSOLIDATION_EXTRA_OBJ = None

# Mining / raw resource costs
RAW_RESOURCE_COST         = 10.0   # base penalty per unit of mined output
MINING_DENSITY_THRESHOLD  = 2000.0 # ore density below which rarity penalty kicks in (matches YAFC)
MINING_MAX_RARITY_PENALTY = 10.0   # maximum additional log-penalty multiplier (matches YAFC)
# Set False for PyBlock: no ore generates on the map, so mining mechanics are technically
# accessible but can never be used.  YAFC exports sourceMapGenDensity=0 for all of them
# (not a rarity signal, just "not present"), and the density-penalty branch is never entered,
# so they silently appear as cheap resources.  Filtering them here removes the ambiguity.
#
# Exception: mining recipes whose ingredients include a *-farming-fluid are kept even when
# ALLOW_MINING_RECIPES=False.  Mega-farm/harvester chains use these synthetic YAFC fluids
# to couple farm output (e.g. mova-farming-fluid) to harvester consumption.  Without these
# the only legitimate sources of mova / native-flora / kicalk / etc. are missing, breaking
# downstream supply chains (e.g. crude-enzyme → mpa → nanozymes → py-science-pack-4).
ALLOW_MINING_RECIPES      = None    # None = auto-detect from PyBlock presence; True/False overrides detection

# Which beacon-count variants (k_b) to generate per recipe×crafter×prod-module triple.
# In a linear LP, beacon cost is linear in k while speed benefit is concave (1/(1+k·x)),
# so the optimum is always k=0 or k=k_max — intermediates are never picked.
#
# Set to (1,) — a SINGLE AM5-FM5 beacon per machine.  Rationale: YAFC supports only one beacon
# TYPE per recipe row and applies a *diminishing* profile to multiple same-type beacons, so the
# PyAnodons diagonal AM/FM mix (k distinct beacon types each at profile[0]=1) is NOT representable.
# A single beacon (profile[0]=1, no mix) imports into YAFC EXACTLY (one AM5-FM5 + its 2 modules).
# Trade-off: a single beacon is less speed-optimal than the 5-tier diagonal, so factories are
# slightly larger; set back to (5,) to restore the optimal beacon mix (at the cost of YAFC fidelity).
BEACON_COUNTS_TO_TRY = (1,)

# Animal/plant (PyAlienLife creature) module level cap.
#
# Higher-tier creature/plant modules (mk03/mk04 — the bred-up creature itself AND its
# functional add-on modules) are far harder to obtain in-game than regular speed/prod
# modules: they need deep bootstrap breeding loops before they can be mass-produced.  So
# the solver is restricted to at most mk<MAX_CREATURE_LEVEL_DEFAULT> of each by default.
#
# This is an explicit ALLOW-LIST, not an exempt-list: only the families listed in
# _CREATURE_MODULE_FAMILIES are capped.  A category not listed here (regular speed/
# productivity/efficiency modules, py-sawblade, vatbrain, the untiered creatures
# antelope/digosaurus, and the untiered specials bioprinting/compost-plant/
# creature-chamber/data-array) is NEVER touched — so forgetting to list a creature
# fails SAFE (it just stays uncapped) instead of capping something that shouldn't be.
MAX_CREATURE_LEVEL_DEFAULT = 2

# Every PyAlienLife module category with real mk1..mk4 tiers (authoritative, from the
# factorio_data exports).  NOTE: `sap` is split across categories sap-mk01..sap-mk04 (one
# module each) — _creature_family() normalises those to "sap".  `zipir`'s creature tiers
# are named with a BARE digit (zipir1..zipir4), not -mkNN — _module_tier() handles both.
_CREATURE_MODULE_FAMILIES = (
    "arqad", "arthurian", "arum", "auog", "bhoddos", "cottongut", "cridren",
    "dhilmos", "dingrits", "fawogae", "fish", "grod", "guar", "kicalk", "kmauts",
    "korlex", "moondrop", "moss", "mukmoux", "navens", "numal", "phadai", "phagnot",
    "ralesia", "rennea", "sap", "scrondrix", "seaweed", "simik", "sponge", "tree",
    "trits", "tuuphra", "ulric", "vonix", "vrauks", "xeno", "xyhiphoe", "yaedols",
    "yotoi", "zipir", "zungror",
)

# Dict-like cap parameter: max usable mk-level (1..4) per creature family, default 2.
# Override a single creature by editing its value, e.g. MAX_CREATURE_LEVEL["dhilmos"] = 3.
MAX_CREATURE_LEVEL = {fam: MAX_CREATURE_LEVEL_DEFAULT for fam in _CREATURE_MODULE_FAMILIES}

# When True, recipe variant generation keeps only the highest tier of each crafter
# tier family (e.g. assembling-machine-3 over -1/-2, *-mk04 over *-mk01..03).  This
# is a search-mode approximation: lower-tier crafters CAN win for power-cost-dominated
# recipes, but the difference is usually small.  The search driver enables this in
# worker processes so the per-trial LP is smaller; the final post-search pass may set
# it False so the reported objective and recipe choices are exact.
RECIPES_HIGHEST_TIER_ONLY = True

# Infinite technology tier parameters.
# mining-productivity-N: +10% productivity per tier on all mining mechanics (entities with
# usesMiningProductivity flag) and on specific ground-borer recipes (soil, clay, extract-*, etc.).
# pumping-productivity-N: +10% productivity per tier on pumpjack-mk* oil/saline recipes.
# These techs are excluded from automatic changeRecipeProductivity accumulation; their bonus
# is applied as tier × per-tier-bonus instead.
#
# Default 0 means "use the highest tier reachable under SCIENCE_MILESTONE."  Set higher
# to model additional infinite research beyond the exported prototype tiers (e.g. if the
# player has researched mining-productivity-25, set MINING_PRODUCTIVITY_TIER = 25).
MINING_PRODUCTIVITY_TIER  = 0   # 0 = auto from milestone
PUMPING_PRODUCTIVITY_TIER = 0   # 0 = auto from milestone

# Technology filter — science-pack tier model.
#
# SCIENCE_MILESTONE: set of science packs already produced (techs requiring
#   only these packs are "accessible" — their recipes, crafters, tech_prod
#   bonuses are all available).  None = all YAFC-accessible techs (endgame).
#   [] = empty milestone: only trigger-craft and default-enabled recipes/crafters.
#
# SCIENCE_TARGET: set of science packs being worked toward next.  Lab weights
#   are computed from techs whose ingredients ⊆ MILESTONE ∪ TARGET and that
#   have at least one ingredient in TARGET (i.e. not yet accessible).
#   None or empty → lab weights use all non-accessible techs (or all techs
#   when SCIENCE_MILESTONE is also None/empty, reproducing old behaviour).
#
# RESEARCHED_TECHNOLOGIES: individual tech names explicitly unlocked on top of
#   the milestone (e.g. techs in a bootstrap cycle).  Added to reachable_techs
#   verbatim — their recipe unlocks and tech_prod bonuses are applied.
#   Use this when a crafter needed at the current tier requires a tech that
#   itself requires the science pack you are about to produce
#   (e.g. assembling-machine-1 ← "automation" ← RED science).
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
# Forward-declared; populated by _apply_science_level() below (and re-populated
# from main() if --science-level overrides the module default).
SCIENCE_LEVEL: int = 0
SCIENCE_MILESTONE: list[str] | None = None
SCIENCE_TARGET:    list[str] | None = None

# Individual technology names that are explicitly accessible regardless of science
# milestone.  Use this to bootstrap techs that create a circular dependency with
# the milestone (e.g. assembling-machine-1 is unlocked by "automation" which
# requires RED science, but RED science itself needs an assembling machine to craft).
# These techs are added to reachable_techs before recipe/crafter filtering so their
# recipe unlocks and changeRecipeProductivity bonuses are applied.
# Example: RESEARCHED_TECHNOLOGIES = ["automation"]
# Populated by _apply_science_level (baseline: ["hidden-mining-fluid-autounlock"],
# extended for level 0).
RESEARCHED_TECHNOLOGIES: list[str] = []

# The science pack that gates each research-speed-N tech: the highest-tier pack in its
# ingredient / requiresMilestones list (verified identical across all four data exports).
# These techs have NO real-tech prerequisite — every prerequisite is either an earlier
# research-speed tier or one of these packs — so a tier becomes researchable the instant
# its gating pack is craftable.  Having no other prereq, it is researched at the very start
# of that milestone and speeds up every lab for the rest of it.  compute_reachable_techs
# already credits a tier once its gating pack is in SCIENCE_MILESTONE; _apply_science_level
# additionally credits the tier whose gating pack is the current SCIENCE_TARGET, so the
# lab-speed bonus (LAB_SPEED_TECH_BONUSES) is not applied a full milestone too late.
# Keys MUST match LAB_SPEED_TECH_BONUSES (defined later — this one is needed at import time).
LAB_SPEED_TECH_MILESTONE = {
    "research-speed-1": "logistic-science-pack",
    "research-speed-2": "logistic-science-pack",
    "research-speed-3": "chemical-science-pack",
    "research-speed-4": "chemical-science-pack",
    "research-speed-5": "production-science-pack",
    "research-speed-6": "utility-science-pack",
}


def _apply_science_level(level: int) -> None:
    """Set SCIENCE_LEVEL and re-derive every level-dependent global.

    Called once at import time with the module-default level, and again from
    main() if --science-level overrides it.  Always resets the overrideable
    globals (RESEARCHED_TECHNOLOGIES, RECIPES_HIGHEST_TIER_ONLY,
    PRODUCTION_TARGETS) to their baseline before applying any level-specific
    tweaks, so repeated calls don't accumulate state from a prior level.

    Level-specific tweaks (matching the historical module-level conditional):
      L0  → bootstrap techs added, all mk00 crafters allowed, target 1 research/s
      L1  → target 0.25 research/s (smaller LP at chemical-science-pack tier)
      L≥2 → baseline (target 10000 research/s, highest-tier crafters only)
    """
    global SCIENCE_LEVEL, SCIENCE_MILESTONE, SCIENCE_TARGET
    global PRODUCTION_TARGETS, RESEARCHED_TECHNOLOGIES, RECIPES_HIGHEST_TIER_ONLY, ALLOW_MINING_RECIPES
    SCIENCE_LEVEL = level
    SCIENCE_MILESTONE = SCIENCE_PACK_ORDER[:level]
    SCIENCE_TARGET    = SCIENCE_PACK_ORDER[level:level + 1]
    # Reset every global this function manages back to its baseline before applying
    # level-specific overrides.  Every variable touched in any level branch below MUST
    # have a reset line here — otherwise its value from a prior call (e.g. the import-time
    # L0 call) leaks into subsequent calls with a different level.
    RESEARCHED_TECHNOLOGIES   = ["hidden-mining-fluid-autounlock"]
    RECIPES_HIGHEST_TIER_ONLY = True
    PRODUCTION_TARGETS        = {"research": 10000}
    ALLOW_MINING_RECIPES      = None    # re-detect from PyBlock presence in _load_raw_data
    if level == 0:
        # you need at least these technologies to automate "automation-science-pack"
        RESEARCHED_TECHNOLOGIES.extend([
            "automation", "wood-processing", "moss-mk01",
            "coal-processing-1", "soil-washing", "botany-mk01",
        ])
        RECIPES_HIGHEST_TIER_ONLY = False   # allow all mk00 crafters
        PRODUCTION_TARGETS        = {"research": 1}
        ALLOW_MINING_RECIPES      = True    # L0 always needs mining for bootstrap
    elif level == 1:
        PRODUCTION_TARGETS        = {"research": 0.25}
    # Credit research-speed-N techs newly unlocked by this level's TARGET pack (see
    # LAB_SPEED_TECH_MILESTONE): they have no real-tech prereqs, so they are researched at
    # the start of the milestone and speed up the labs for the rest of it.  Tiers gated by a
    # pack already in SCIENCE_MILESTONE are credited by compute_reachable_techs, so we add
    # only the target-gated ones here (keeps RESEARCHED_TECHNOLOGIES free of redundant
    # entries).  Applies to every level uniformly; L0/L1 targets gate no research-speed tier.
    target_packs = set(SCIENCE_TARGET or ())
    RESEARCHED_TECHNOLOGIES.extend(
        tech for tech, pack in LAB_SPEED_TECH_MILESTONE.items()
        if pack in target_packs
    )


_apply_science_level(SCIENCE_LEVEL)

# TURD (Technological Upgrade and Research Device) configuration.
# Each entry maps a master_tech name (e.g. "biofactory-upgrade") to the chosen
# sub_tech name (e.g. "compusun").  Missing keys = NOT_SELECTED (the original
# pre-TURD recipes/machines remain in use).  Definitions come from turd_parser.py.
TURD_DEFINITIONS_FILE = os.path.join(os.path.dirname(__file__), "out", "turd_definitions.json")
TURD_SELECTIONS: dict[str, str] = {}

# Tailings-pond liquid overflow void variants (scripts/tailings-pond.lua).
# Gas fluids are excluded — they are already covered by py-gas-vent pyvoid recipes.
# True  → add overflow variants for ALL liquid fluids, including those that create
#          polluted-ground tiles on overflow (non-water liquids: tailings, slurries, …).
# False → only add clean overflow variants: water-based liquids (water-*, muddy-sludge)
#          which overflow without creating ground-tile pollution.
TAILINGS_POND_ALLOW_POLLUTING = False

# Vatbrain layout assumptions (from the user's reference build: 288 vatbrains / 128 labs,
# 16 vatbrain effects per lab — the max overlap achievable in a 2-vatbrain-columns + 1-lab-column
# repeating pattern with 7×7 vatbrains and 5×5 labs).  We model a single "well-packed"
# layout, not multiple coverage levels: trading off layouts is not the LP's job.
VATBRAIN_EFFECTS_PER_LAB     = 16    # vatbrains within 8 tiles of at least one tile of a lab
VATBRAINS_PER_LAB_RATIO      = 2.25  # 288 / 128 in the reference build
VATBRAIN_RECIPE_TIME         = 20.0  # seconds per brain-food-XX recipe (1 cartridge per recipe)
VATBRAIN_TIER_PROD_BONUS     = 0.25  # per-cartridge-tier productivity (mk01=+25%, mk04=+100%)

# Lab-layout frontier (P5).  make_lab_variants replaces the single hardcoded
# (VATBRAIN_EFFECTS_PER_LAB, VATBRAINS_PER_LAB_RATIO) density above with a Pareto
# frontier of buildable vatbrain/lab layouts (vatbrain_cpsat.frontier ->
# out/vatbrain_frontier.json), letting the LP pick the layout that's cheapest
# given its endogenous cartridge/science prices.  To stay numerically
# well-conditioned it factors the shared science-pack mix into ONE `_lab_science`
# bundle (packs -> _lab_science) and emits a thin (frontier-point × cartridge-tier)
# family of `_lab_science + cartridge -> research` variants, rather than repeating
# the full pack mix in every near-parallel layout column.  DEFAULT ON: the layout
# is loaded lazily (`_ensure_lab_frontier`) from LAB_FRONTIER_PATH on the first
# lab-variant generation.  Set LAB_FRONTIER_PATH=None (CLI --no-lab-frontier) for
# the legacy single-density path; a missing file also falls back to legacy.
LAB_FRONTIER_DEFAULT = "out/vatbrain_frontier.json"
LAB_FRONTIER_PATH    = LAB_FRONTIER_DEFAULT        # default ON; None => legacy 2.25/16
LAB_SCIENCE_GOOD     = "_lab_science"              # synthetic net=0 pack-bundle intermediate
_LAB_FRONTIER        = None                        # loaded points (list) or None; resolved lazily
_LAB_FRONTIER_READY  = False                       # True once resolved (loaded or disabled)

# Reactor neighbor-bonus layout: assume a 2-wide infinite strip, where interior reactors
# have 3 neighbors and the two end-caps have 2. For large blocks (which is how nuclear-RTG
# columns are built in pyhardmode) the asymptotic 3-neighbor count is a good approximation.
# Multiplier applied to heat output: 1 + reactorNeighborBonus * REACTOR_NEIGHBORS.
# Affects output only; fuel input stays at base — matches Factorio's neighbor mechanic.
# nuclear-reactor (nb=1) -> 4x heat; py-rtg (nb=2) -> 7x heat. nb=0 reactors are unaffected.
REACTOR_NEIGHBORS = 3

# Lab-speed modifiers from vanilla Factorio base/prototypes/technology.lua (YAFC
# only parses change-recipe-productivity from tech effects — see Yafc.Parser/
# .../FactorioDataDeserializer_RecipeAndTechnology.cs — so laboratory-speed
# values are not in factorio_data.json and must be mirrored here.  Summed over
# every reachable tech to derive the active lab speed bonus.  Pyanodons doesn't
# override these effects; pyalternativeenergy / pyhightech / pyalienlife only
# augment ingredients/prereqs via TECHNOLOGY(...):add_pack(...).
LAB_SPEED_TECH_BONUSES = {
    "research-speed-1": 0.20,
    "research-speed-2": 0.30,
    "research-speed-3": 0.40,
    "research-speed-4": 0.50,
    "research-speed-5": 0.50,
    "research-speed-6": 0.60,
}

# Spoilage container model: spoilage recipes don't run in a crafter but inside a storage
# container (warehouse).  Per item-second of storage we attribute a fraction of one
# container's tiles and ports.  Picking the densest accessible container (best
# inventory-slots-per-tile) gives the lower-cost limit YAFC uses for spoilage.  Defaults
# are warehouse-sized (160 slots over a 9×9 footprint, 2 ports).
SPOILAGE_CONTAINER_SLOTS_PER_TILE = 160.0 / 81.0   # warehouse: 160 slots / 81 tiles
SPOILAGE_CONTAINER_INVENTORY_SIZE = 160            # for amortising port cost
SPOILAGE_CONTAINER_PORTS          = 2              # input + output inserter

# Max spoilage/decay time (seconds) for a spoil.* recipe to be kept; None = no limit (keep
# all).  When set, recipes slower than this are dropped from variant generation (their
# extreme time-coefficients — et up to ~3.7e7 s for plutonium decay — strain GLOP), but on
# its own the filter reshuffles which level GLOP chokes on, so it is off by default.
DECAY_TIME_LIMIT = None

# Prefix for artificial LP goods representing thermal energy per crafter fuel group.
# These are excluded from logistics cost (virtual goods; only the actual fuel items have
# logistics cost, captured in the conversion variants).
_FUEL_GROUP_PREFIX = "_fuel_group_"

# Crafters whose basePower represents free solar heat delivered by surrounding panels.
# Grid electricity demand is suppressed (panels captured separately in construction cost analysis).
_SOLAR_HEAT_CRAFTERS = {"lrf-building-mk01", "solar-concentrator"}

# Crafters where the YAFC-exported recipe is a fiction: in-game the assembling-machine is
# inactive (entity.active=false) and a Lua script drives output. Module/beacon effects on
# speed/productivity/consumption don't apply to the recipe.  Generate a single variant with
# no modules and no beacons at base recipe time.
#   - dino-dig-site: mining is done by spawned creatures walking out and mining ore;
#     YAFC recipe time only captures mining duration, walking time added in
#     _patch_dig_site_recipes().  See pyalienlife/scripts/digosaurus/digosaurus.lua.
#   - bioport: void-powered, food→guano conversion driven by biofluid network script.
#     allowed_effects=[consumption,pollution] but Void energy means consumption has nothing
#     to reduce.  See pyalienlife/prototypes/biofluid/bioport.lua.
NO_EFFECT_MODULE_CRAFTERS = frozenset(["dino-dig-site", "bioport"])

# Dig-site walking-time model.  YAFC's nexelit-from-<food>-<creature> recipes (synthesized
# in pypostprocessing/prototypes/yafc.lua) carry only the mining duration (proxy_hp ×
# attack_cooldown / 60).  In game each creature also walks out to the ore and back; we
# add that here so the LP sees realistic dig-site throughput.
#
# Per pyalienlife/scripts/digosaurus/digosaurus-prototypes.lua:
#   mining_range=12.5, mining_range_offset=±16 from dig-site centre,
#   digosaurus_spawn_point=±2.5 from centre.
# Mining area is a 25×25 box whose nearest edge is 3.5 tiles from the spawn point and whose
# centre is 13.5 tiles away.  Expected Manhattan distance to a uniform random ore is
# 13.5 + 6.25 ≈ 19.75 tiles; expected Euclidean is lower.  We use 15 tiles one-way as a
# middle-ground average.  Halving / doubling this is the cleanest knob if calibration is off.
DIG_SITE_AVG_WALK_DISTANCE = 15.0   # tiles, one-way

# Creature movement-speed multiplier when the cc TURD is selected.  pyalienlife/prototypes/
# upgrades/creature.lua:82 sets `unit.movement_speed = unit.movement_speed * 1.35` on the
# `<creature>-turd` entity.  Reduces dig-site walking time proportionally; mining time is
# unchanged (set by proxy HP × attack cooldown, not by movement_speed).
_DIG_SITE_TURD_SPEED_MULTIPLIER = 1.35

# Creature stats from pyalienlife/prototypes/creatures/{digosaurus,thikats,work-o-dile}.lua.
# movement_speed is in tiles/tick at 60 UPS; multiply by 60 to get tiles/sec.
# mining_time = proxy_hp × attack_cooldown / 60 — already the energy_required of the YAFC
# recipe but kept here for completeness/readability.
_CREATURE_STATS = {
    "digosaurus":  {"movement_speed": 0.076, "mining_time": 7.5},
    "thikat":      {"movement_speed": 0.070, "mining_time": 6.5333},
    "work-o-dile": {"movement_speed": 0.070, "mining_time": 13.0667},
}

# When False (default), variance-prone renewable electricity generators — solar panels,
# HAWT/VAWT/multiblade wind turbines, anti-solar, and the Solar Updraft Tower — are filtered
# out of variant generation (the Void-source ones in _generate_recipe_variants, SUT in
# _make_script_generator_variants).  Their day/night & wind variance and the accumulator
# buffering they require are not modelled, so the LP would otherwise treat them as
# unrealistically cheap baseload.  Set True (or pass --allow-variable-power) to model them
# anyway as steady-state generators (no buffering cost).  CONSTANT-output renewables — tidal
# turbines and the microwave receiver — are always modelled regardless of this flag.
ALLOW_VARIABLE_POWER_SOURCES = False

# Per-crafter baseCraftingSpeed corrections for solar-ratio mismatches in YAFC's export.
#   factorioType=solar-panel  → YAFC applies the Nauvis 0.7 average fraction (day + night avg)
#   factorioType=electric-energy-interface → YAFC exports rated (peak) power; NO ratio applied
# These only take effect when the crafter actually produces a variant: the solar/wind EEI
# generators below are emitted solely under ALLOW_VARIABLE_POWER_SOURCES=True (otherwise
# filtered), whereas solar-tower-building is a FluidHeat solar-steam BOILER (not void, never
# filtered) so its correction is always live.
#   solar-panel-mk02/mk03 are EEI type — YAFC gave peak; apply the 0.7 Nauvis day average.
#   anti-solar is solar-panel type (night-only) — correct from 0.7 daytime to 0.3 nighttime.
#   solar-tower-building heliostats only work in daylight — apply the 0.7 average fraction.
# (tidal-*-solar are NOT here: filtered from the export and synthesised at their true constant
# output in _make_script_generator_variants — no ratio fix needed.)
_POWER_CORRECTIONS = {
    "solar-panel-mk02":     0.7,
    "solar-panel-mk03":     0.7,
    "anti-solar":           0.3 / 0.7,
    "solar-tower-building": 0.7,
}

# Fluids whose temperature variants represent enrichment/energy levels, NOT thermal
# temperature.  For these, higher-T cannot freely substitute for lower-T, so no
# automatic temperature-downgrade conversion is added.
FLUID_TEMP_NO_SUBSTITUTE = {
    "uf6",      # uranium hexafluoride — temperature encodes enrichment level
    # neutron: higher-energy neutrons CAN substitute for lower-energy in reactor recipes
}

_TEMP_VARIANT_RE = re.compile(r"^(.+)@(\d+)$")


def _temp_variant_parse(name):
    """('base', temp_int) for a 'base@123' fluid/heat variant name, else None."""
    m = _TEMP_VARIANT_RE.match(name)
    return (m.group(1), int(m.group(2))) if m else None


def _temp_pool_name(base, variant_names):
    """Deterministic synthetic good for 'any of these produced temperature variants is
    acceptable to this ingredient'."""
    temps = sorted({_temp_variant_parse(v)[1] for v in variant_names if _temp_variant_parse(v)})
    return f"tpool|{base}|" + ",".join(str(t) for t in temps)


def _fluid_pool_spec(ing):
    """For a fluid ingredient that accepts MORE THAN ONE temperature variant, return
    (pool_good_name, [acceptable_variant_names]); otherwise None.

    Factorio fluid ingredients accept a temperature RANGE [temperatureMin, temperatureMax],
    and YAFC exports the exact set of produced variants that satisfy it as ingredient.variants.
    A higher temperature does NOT freely substitute for a lower one when the consumer has a
    maximum_temperature, and there is no in-game way to cool a fluid.  So a multi-variant
    ingredient consumes a synthetic POOL good fed 1:1 by ONLY its acceptable produced variants
    (see generate_fluid_temp_conversions), instead of the old blanket high->low downgrade chain
    that ignored temperatureMax (e.g. routed outlet-gas-04@1000 into a recipe accepting <=500).

    Single-variant ingredients (and uf6, whose temperature encodes enrichment) keep their exact
    temperature good — never fed from a hotter variant.
    """
    if ing.get("goodsType") != "Fluid":
        return None
    parsed = _temp_variant_parse(ing["goods"])
    if not parsed or parsed[0] in FLUID_TEMP_NO_SUBSTITUTE:
        return None
    variants = ing.get("variants") or [ing["goods"]]
    if len(variants) <= 1:
        return None
    return _temp_pool_name(parsed[0], variants), list(variants)

# Machine names to skip (debug/creative items, hand-crafting)
SKIP_CRAFTERS = {
    "character", "ulric-man",  # hand-crafting — not a factory machine
    "ee-super-lab", "ee-infinity-chest-active-provider",
    "ee-infinity-chest-passive-provider", "ee-infinity-chest-requester",
    "ee-infinity-chest-storage", "ee-infinity-pipe",
}

# Recipes excluded from the LP regardless of milestone.
# hidden-beacon-turd: YAFC exports this as an always-enabled recipe with zero ingredients
# (it's the internal mechanic for placing TURD effect beacons, not a real player-crafted item).
_RECIPE_SKIP = frozenset({"hidden-beacon-turd"})

RESEARCH_GOOD = "research"   # synthetic good produced by lab variants

# Penalty added to the objective for each unit/s of an orphan good consumed.
# Orphan goods (no accessible producer) are penalised rather than hard-bounded so the LP
# actively avoids them instead of silently exploiting a tiny tolerance.
ORPHAN_PENALTY = 100_000.0

# Penalty added to the objective for each unit/s of disposal-relaxed good overproduced.
# Phase-1 identifies goods that MUST be overproduced (no recipe combination can balance
# them at net=0); the main LP then allows net>0 for those goods, but charges this penalty
# per unit so the LP overproduces only as much as constraints require — never gratuitously
# to skip a paid recycling chain.  Same order of magnitude as ORPHAN_PENALTY: both
# represent "fallback when the LP can't do the right thing" (phantom supply / phantom
# disposal) and are set to make slack usage clearly the last resort.
DISPOSAL_PENALTY = 100_000.0

# Default behaviour: filter out variants that consume orphan goods (no producer in LP)
# instead of adding a high-penalty slack.  The slack approach makes ORPHAN_PENALTY the
# single largest objective coefficient, widening the objective dynamic range.  Filtering
# removes the orphan-consuming variants entirely (iterated to fixpoint so cascaded
# orphans are also caught).  Set via --orphan to restore the penalty behaviour.
KEEP_ORPHAN_PENALTY = False

# No-consumer (pure-byproduct) goods are handled by a SINGLE principled scheme (the old
# `REMOVE_PURE_BYPRODUCTS` dead-end-prune mode has been retired — see git history): every
# no-consumer good stays in the LP, pinned at net=0 (or ε in --epsilon mode), and a
# DISPOSAL_PENALTY slack is added ONLY to the "forcing-risk" subset — goods with ≥1 joint
# producer (a recipe that also makes a consumed good).  A strict pin caps every producer of a
# no-consumer good; capping a joint producer would starve its consumed co-product, so those
# goods need the slack (≈4-7/solve).  Dead-end-only no-consumer goods (≈368/375) are
# strict-pinned with NO slack — their dead-end producer satisfies the pin at exactly the
# target and so is forced to zero at net=0 (equivalent to pruning it), or to ε at net=ε.
# This closes the free-sink leak (overproduction always costs DISPOSAL_PENALTY) AND lets
# --epsilon price every pure byproduct, with one code path for both modes.  The old prune
# was only needed because the earlier model put a slack on ALL ~370 no-consumer goods, which
# blew up GLOP's basis; forcing-risk targeting keeps the slack count tiny, so no prune.

# Whether _do_build_and_solve retries ABNORMAL GLOP solves with the HIGHS subprocess.
# DISABLED: even though _highs_subprocess spawns a clean process, the PARENT (GLOP-loaded)
# process crashes with an access violation (0xC0000005 / rc 3221225477) on Windows after the
# fallback returns — the known OR-Tools GLOP↔HIGHS instability.  GLOP ABNORMAL is handled by
# the orchestrator's relaxed-tolerance retry instead.
HIGHS_FALLBACK = False

# Epsilon-target mode: when True, every balanced/byproduct good gets a tiny
# forced production floor (ε=1e-10) to "pin" shadow prices in degenerate LP
# solutions.  Without ε, goods with zero primal flow may get shadow price 0.
# With ε, GLOP may hit ABNORMAL (coefficient ratio ~3e11 × ε pushes it past the
# numerical stability limit) → falls back to HIGHS in-process + a second GLOP
# no-ε solve to recover correct duals.  Set via --epsilon on the CLI.
EPSILON_TARGETS = False

# Set by build_and_solve when epsilon_targets=True; read by run_optimizer → write_outputs.
_last_eps_excluded: set[str] = set()

# Set by run_optimizer (the per-level TURD integratability gate); read by write_outputs for
# lp_relaxations.json — {master_tech: reason} of TURDs held back as not-yet-integratable.
_last_turds_held: dict[str, str] = {}

# Set by apply_turd_selections; read by pyano_planner for the YAFC exporter —
# {crafter_name: (speed, productivity, consumption)} net hidden-TURD-beacon module bonus per
# crafter.  The YAFC importer matches these values to the real TURD module item (tiers differ
# only in speed) and places it in the hidden-beacon-turd.
_LAST_TURD_EFFECTS: dict[str, tuple] = {}

# Factorio's minimum energy consumption floor (efficiency modules can't go below this).
MIN_ENERGY_CONSUMPTION = 0.20

# (Removed: _DRAIN_MIN_MJ_PER_RUN and _ELECTRICITY_MIN_MJ_PER_RUN — they used to filter
# tiny electricity coefficients to keep GLOP from going ABNORMAL on near-singular bases.
# The combination of the electricity row split (ROW_SPLIT_GOODS) and the relaxed GLOP
# tolerances (dual_feasibility_tolerance / solution_feasibility_tolerance: 1e-5) make
# these filters unnecessary — verified at threshold=0 that TURD search ABNORMAL counts
# and wall times are unchanged.)

# Row-split goods: for each good listed here, the LP balance row is split into
# {good_big, good_small} rows joined by a free auxiliary variable.  Threshold τ=√(min·max)
# partitions variants by |coeff|; sum of the two rows reproduces the original constraint.
# Reduces the in-row coefficient ratio from ~1.5e7 to ~4e3 each, letting GLOP equilibrate
# them independently and stabilising the simplex basis.  Empty tuple disables splitting.
#
# NOTE: auto-splitting every wide-ratio row (fuel groups / heat@T — the residual conditioning
# hotspots per lp_analyzer) was tried and reverted: it fixed some levels but destabilised
# others (hmpb L11), classic GLOP whack-a-mole.  The escalating ABNORMAL retry
# (solution_feasibility_tolerance 1e-3 → 1e-2 in build_and_solve) is the robust,
# structure-preserving stability fix instead.
ROW_SPLIT_GOODS = ("electricity",)

# Tech name prefixes for infinite technology families with per-tier recipe productivity
# bonuses.  Techs matching "<prefix>-<number>" are excluded from automatic
# changeRecipeProductivity accumulation; their bonus is controlled by
# MINING_PRODUCTIVITY_TIER / PUMPING_PRODUCTIVITY_TIER tier parameters instead.
_INFINITE_TECH_PREFIXES = frozenset({"mining-productivity", "pumping-productivity"})

# All infinite technology families (max_level = "infinite" in Lua prototypes).
# Sources:
#   Vanilla: artillery-shell-range, artillery-shell-speed, follower-robot-count,
#            laser-weapons-damage, mining-productivity, physical-projectile-damage,
#            refined-flammables, stronger-explosives, worker-robots-speed
#   PyAlternativeEnergy/PyBlock: mining-productivity extended to 12 tiers;
#            pumping-productivity created as deepcopy of mining-productivity chain
#   PyCoalProcessing: artillery-shell-range extended to 13 tiers
#   PyAlienLife: turd-partial-respec (5 tiers, for TURD re-selection)
# NOT infinite despite multi-tier chains: research-speed, inserter-capacity-bonus,
#   braking-force, laser-shooting-speed, weapon-shooting-speed, worker-robots-storage,
#   py-transport-belt-capacity, electronics-machines, excavation, etc.
#   (those use upgrade=true without max_level="infinite").
_INFINITE_RESEARCH_PREFIXES = frozenset({
    "mining-productivity",
    "pumping-productivity",
    "worker-robots-speed",
})

# Digosaurus creature bonus multipliers from Digosaurus.valid_creatures in pyalienlife.
# Each creature multiplies nexelit-ore output per trip but does NOT affect how many ore
# entities are removed from the deposit (ore_removed = food_value × n_creatures, independent
# of creature tier).  Used to recover deposit consumption from YAFC recipe amounts.
_NEXELIT_CREATURE_BONUS = {
    "digosaurus": 1, "digosaurus-turd": 1,
    "thikat": 2,     "thikat-turd": 2,
    "work-o-dile": 3, "work-o-dile-turd": 3,
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Variant:
    var_id:       str
    inputs:       dict   # good_name -> amount per recipe run  (positive)
    outputs:      dict   # good_name -> amount per recipe run  (positive)
    obj:          float  # objective coefficient
    desc:         str    # human-readable label
    et:           float = 1.0  # effective seconds per recipe run (for display: output/et = per-machine/s)
    # Identifying tags used by the TURD-search variant patcher to find which variants to drop
    # when a recipe/crafter changes between trials.  None for non-recipe variants (lab,
    # fuel-conv, fluid-temp, tailings-pond, script-gen) which are TURD-invariant.
    recipe_name:  str | None = None
    crafter_name: str | None = None
    # Cost breakdown — components sum to obj; all are "per recipe run" (per LP flow unit)
    cost_logistics: float = 0.0  # item + fluid + heat flow costs (sum; per run)
    cost_item:      float = 0.0  # item_flow * ITEM_LOGISTICS_COST
    cost_fluid:     float = 0.0  # fluid_flow * FLUID_LOGISTICS_COST
    cost_heat:      float = 0.0  # heat_flow * HEAT_LOGISTICS_COST
    cost_size:      float = 0.0  # tiles * et * SIZE_COST  (area × time per run)
    cost_mods:      float = 0.0  # module-slots * et * MODULE_COST  (slot-time per run)
    cost_port:      float = 0.0  # n_ports * et * PORT_COST  (i/o-time per run)
    cost_raw:       float = 0.0  # output * mining_penalty * RAW_COST  (extraction per run)
    # Structured build recipe — full crafter/module/beacon/fuel loadout, populated only by
    # make_recipe_variant (None for lab / fuel-conv / temp-conv / script-gen / tailings).
    # Consumed by yafc_plan_export.py to reconstruct a viewable YAFC project.  Shape:
    #   {"crafter": str,
    #    "modules": [{"name": str, "count": int}, ...],   # in-machine prod/eff modules
    #    "beacons": {"count": int, "module": str|None, "entities": [str, ...]} | None,
    #    "fuel": str|None}                                 # pinned fuel, else None (use default)
    build:          dict | None = None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

_RAW_DATA_CACHE = None         # populated on first load_data() call; reused across TURD trials
_TRULY_INFINITE_NAMES = None  # frozenset; computed once alongside _RAW_DATA_CACHE


def _patch_dig_site_recipes(data):
    """Overwrite YAFC's dig-site recipe times to include creature walking time, and
    synthesize parallel `-turd` recipes for the cc TURD's +35% creature movement bonus.

    YAFC's `nexelit-from-<food>-<creature>` recipes have time = mining_time only.  Real
    in-game throughput is bottlenecked by mining + 2*walk per trip (4 trips in parallel
    across 4 module slots, so the per-recipe time equals one trip's wall-clock duration).

    For each base recipe we also emit `<recipe>-turd` with:
      - creature ingredient and product swapped to `<creature>-turd`
      - walking time divided by _DIG_SITE_TURD_SPEED_MULTIPLIER (mining time unchanged)
      - isAccessible = False (so it only enters the LP when the cc TURD recipe-replacement
        promotes it via apply_turd_selections)
    The matching cc effects are injected by turd_parser._inject_creature_chamber_effects.
    """
    new_recipes = []
    for recipe in data["recipes"]:
        if not recipe["name"].startswith("nexelit-from-"):
            continue
        creature = next(
            (ing["goods"] for ing in recipe.get("ingredients", [])
             if ing["goods"] in _CREATURE_STATS), None
        )
        if not creature:
            continue
        stats = _CREATURE_STATS[creature]
        walk_speed = stats["movement_speed"] * 60.0          # tiles/sec
        walk_time = 2.0 * DIG_SITE_AVG_WALK_DISTANCE / walk_speed
        recipe["time"] = stats["mining_time"] + walk_time

        # Parallel cc-TURD variant: 1.35× walk speed; ingredient/product swap to -turd creature
        turd_recipe = copy.deepcopy(recipe)
        turd_recipe["name"] = recipe["name"] + "-turd"
        turd_recipe["isAccessible"] = False    # only accessible when cc selects it
        turd_recipe["time"] = stats["mining_time"] + walk_time / _DIG_SITE_TURD_SPEED_MULTIPLIER
        turd_creature = creature + "-turd"
        for entry in turd_recipe.get("ingredients", []):
            if entry["goods"] == creature:
                entry["goods"] = turd_creature
        for entry in turd_recipe.get("products", []):
            if entry["goods"] == creature:
                entry["goods"] = turd_creature
        new_recipes.append(turd_recipe)
    data["recipes"].extend(new_recipes)


def _load_raw_data():
    """Parse and index everything that doesn't depend on TURD_SELECTIONS.

    Cached at module level so the search driver doesn't re-parse the 18 MB
    factorio_data.json or recompute base accessibility on every trial.
    """
    global _RAW_DATA_CACHE, _TRULY_INFINITE_NAMES
    if _RAW_DATA_CACHE is not None:
        return _RAW_DATA_CACHE

    with open(DATA_FILE, encoding="utf-8") as f:
        data = json.load(f)

    _patch_dig_site_recipes(data)

    # PyBlock detection.  PyBlock removes ore from the map, so generic mining
    # mechanics (mining-coal, mining-iron, etc.) are non-functional; raw resources
    # must come from crash-site recycling + mega-farm farming-fluid chains.  Detect
    # via mk00-tier crafter recipes that only PyBlock adds.
    global ALLOW_MINING_RECIPES
    _recipe_names = {r["name"] for r in data.get("recipes", [])}
    _pyblock_loaded = "automated-screener-mk00" in _recipe_names
    if ALLOW_MINING_RECIPES is None:
        ALLOW_MINING_RECIPES = not _pyblock_loaded
        print(f"  PyBlock detected: {_pyblock_loaded}  →  ALLOW_MINING_RECIPES = {ALLOW_MINING_RECIPES}")
    else:
        print(f"  PyBlock detected: {_pyblock_loaded}  →  ALLOW_MINING_RECIPES = {ALLOW_MINING_RECIPES} (manual override)")

    crafters = {c["name"]: c for c in data["crafters"]}
    all_modules = {m["name"]: m for m in data["modules"]}
    specials = {s["name"] for s in data["specials"]}

    regular_beacons = {}
    diet_beacons    = {}
    for b in data["beacons"]:
        m = re.match(r"^beacon-AM(\d)-FM(\d)$", b["name"])
        if m:
            regular_beacons[(int(m.group(1)), int(m.group(2)))] = b
        m = re.match(r"^diet-beacon-AM(\d)-FM(\d)$", b["name"])
        if m:
            diet_beacons[(int(m.group(1)), int(m.group(2)))] = b

    reachable_techs = compute_reachable_techs(data["technologies"])
    if RESEARCHED_TECHNOLOGIES:
        all_tech_names = {t["name"] for t in data["technologies"]}
        unknown = [t for t in RESEARCHED_TECHNOLOGIES if t not in all_tech_names]
        if unknown:
            print(f"  [warn] RESEARCHED_TECHNOLOGIES contains {len(unknown)} unknown tech(s) "
                  f"(not in {os.path.basename(DATA_FILE)}): {', '.join(unknown)}")
        already_reachable = [t for t in RESEARCHED_TECHNOLOGIES
                             if t in all_tech_names and t in reachable_techs]
        if already_reachable:
            print(f"  [info] RESEARCHED_TECHNOLOGIES contains {len(already_reachable)} tech(s) "
                  f"already reachable via prereqs (redundant): {', '.join(already_reachable)}")
        reachable_techs |= set(RESEARCHED_TECHNOLOGIES)

    tech_prod = defaultdict(float)
    for tech in data["technologies"]:
        tname = tech["name"]
        if tname not in reachable_techs:
            continue
        if tname.startswith("turd-"):
            continue
        if any(tname.startswith(p + "-") for p in _INFINITE_TECH_PREFIXES):
            continue  # handled by tier parameters in load_data
        for rec, bonus in (tech.get("changeRecipeProductivity") or {}).items():
            tech_prod[rec] += bonus
    base_accessible_recipes  = compute_accessible_recipes(data, reachable_techs)
    base_accessible_crafters = compute_accessible_crafters(data, base_accessible_recipes)
    turd_defs = load_turd_definitions()
    all_recipe_list = list(data["recipes"]) + list(data.get("mechanics", []))

    _TRULY_INFINITE_NAMES = frozenset(_build_truly_infinite_names(data["technologies"]))
    _RAW_DATA_CACHE = (data, crafters, all_modules, specials, regular_beacons,
                       diet_beacons, dict(tech_prod), base_accessible_recipes,
                       base_accessible_crafters, turd_defs, all_recipe_list,
                       reachable_techs)
    return _RAW_DATA_CACHE


def _compute_infinite_tech_data(data):
    """Extract per-tier productivity bonuses from infinite technology families and
    identify mechanics affected by the global mining productivity modifier.

    Returns (mining_bonuses, pumping_bonuses, mining_mech_names):
      mining_bonuses      — {recipe_name: bonus_per_tier} from mining-productivity-* techs
                            (ground-borer extraction recipes: soil, clay, extract-*, etc.)
      pumping_bonuses     — {recipe_name: bonus_per_tier} from pumping-productivity-* techs
                            (pumpjack-mk* oil/saline recipes: oil-01..04, frack-oil, etc.)
      mining_mech_names   — set of mechanic names with the usesMiningProductivity flag
                            (all mining-drill-type mechanics: ore, rock, fluid drilling)
    """
    mining_bonuses: dict[str, float] = {}
    pumping_bonuses: dict[str, float] = {}
    for tech in data["technologies"]:
        tname = tech["name"]
        if tname.startswith("mining-productivity-"):
            for rec, bonus in (tech.get("changeRecipeProductivity") or {}).items():
                if rec not in mining_bonuses:
                    mining_bonuses[rec] = bonus  # all tiers identical; take first
        elif tname.startswith("pumping-productivity-"):
            for rec, bonus in (tech.get("changeRecipeProductivity") or {}).items():
                if rec not in pumping_bonuses:
                    pumping_bonuses[rec] = bonus
    mining_mech_names = {
        m["name"] for m in data.get("mechanics", [])
        if "usesMiningProductivity" in (m.get("flags") or [])
    }
    return mining_bonuses, pumping_bonuses, mining_mech_names


def load_data():
    (data, crafters, all_modules, specials, regular_beacons, diet_beacons,
     cached_tech_prod, base_accessible_recipes, base_accessible_crafters,
     turd_defs, all_recipe_list, reachable_techs) = _load_raw_data()

    # Make a local copy before adding tier-dependent bonuses (don't mutate the cache).
    tech_prod = dict(cached_tech_prod)

    # Effective tier = max(user param, highest reachable tier under the milestone).
    # User param = 0 means "auto"; a higher value models research beyond exported tiers.
    _milestone_mining  = sum(1 for t in reachable_techs if t.startswith("mining-productivity-"))
    _milestone_pumping = sum(1 for t in reachable_techs if t.startswith("pumping-productivity-"))
    effective_mining_tier  = max(MINING_PRODUCTIVITY_TIER,  _milestone_mining)
    effective_pumping_tier = max(PUMPING_PRODUCTIVITY_TIER, _milestone_pumping)

    # Apply infinite-tech productivity tiers.  The per-tier bonus for each recipe is
    # read from the first exported tier (all tiers are identical at 0.1 per recipe).
    # Mechanics with usesMiningProductivity get the same 0.1 per-tier bonus — they are
    # affected by the game's global mining-productivity modifier, not changeRecipeProductivity.
    if effective_mining_tier or effective_pumping_tier:
        mining_bonuses, pumping_bonuses, mining_mech_names = _compute_infinite_tech_data(data)
        for rec, bpt in mining_bonuses.items():
            tech_prod[rec] = tech_prod.get(rec, 0.0) + bpt * effective_mining_tier
        for rec, bpt in pumping_bonuses.items():
            tech_prod[rec] = tech_prod.get(rec, 0.0) + bpt * effective_pumping_tier
        for mech in mining_mech_names:
            tech_prod[mech] = tech_prod.get(mech, 0.0) + 0.1 * effective_mining_tier

    accessible_recipes = base_accessible_recipes
    accessible_crafters = base_accessible_crafters

    # Hold back TURDs that can't be integrated at this level yet (a recipe-replacement whose
    # new recipe sits behind a later milestone would orphan the product) — see
    # _gate_turds_by_integratability.  No-op at the endgame milestone, so the search's pick is
    # preserved; below that, a not-yet-usable TURD reverts to its pre-research (old) recipes.
    recipes_by_name = {r["name"]: r for r in all_recipe_list}
    gated_selections, _turd_held = _gate_turds_by_integratability(
        turd_defs, TURD_SELECTIONS, recipes_by_name, reachable_techs)
    global _last_turds_held
    _last_turds_held = _turd_held                 # surfaced in lp_relaxations.json
    if _turd_held and VERBOSE:
        print(f"  TURD integratability gate: holding back {len(_turd_held)} not-yet-usable "
              f"TURD(s): {', '.join(f'{mt} ({why})' for mt, why in sorted(_turd_held.items()))}")

    # Apply TURD sub_tech selections.  Adds unlocked / replacement recipes & crafters
    # and computes per-crafter hidden-beacon module bonuses (speed, prod, consumption).
    accessible_recipes, accessible_crafters, turd_module_effects = apply_turd_selections(
        turd_defs, gated_selections, accessible_recipes, accessible_crafters, crafters,
        reachable_techs=reachable_techs,
        recipes_by_name=recipes_by_name,
    )

    # Filter modules to those producible by accessible recipes.
    # TURD hidden modules (hive-module, herm-module, etc.) have no production recipe —
    # they're placed by the TURD system via hidden beacons and cannot be crafted.
    producible_module_names = {
        p["goods"]
        for r in all_recipe_list if r["name"] in accessible_recipes
        for p in r.get("products", []) if p.get("goods") in all_modules
    }
    modules = {name: m for name, m in all_modules.items() if name in producible_module_names}

    # Cap higher-tier PyAlienLife creature/plant modules (bootstrap-loop gated in-game).
    # Done here (post-cache) so a changed MAX_CREATURE_LEVEL takes effect each run.
    modules = _apply_creature_level_cap(modules)

    # Drop recipes the cap renders unbuildable (need a now-unobtainable module tier, e.g.
    # sap-mk03/mk04).  Lower-tier recipes still produce the good; keeps the model self-
    # consistent so the recipe-coverage invariant doesn't flag the intentionally-removed recipe.
    _cap_orphaned = _cap_orphaned_recipes(recipes_by_name, accessible_recipes,
                                          accessible_crafters, crafters, modules)
    if _cap_orphaned:
        accessible_recipes = accessible_recipes - _cap_orphaned
        if VERBOSE:
            print(f"  Creature-level cap: dropped {len(_cap_orphaned)} recipe(s) needing "
                  f"capped module tiers: {sorted(_cap_orphaned)}")

    # Filter beacons to those accessible under the current science milestone.
    # All AM/FM beacon variants carry requiresMilestones from YAFC's BFS; endgame
    # (SCIENCE_MILESTONE is None) keeps everything since all exported variants are accessible.
    if SCIENCE_MILESTONE is not None:
        _bms = set(SCIENCE_MILESTONE)
        def _beacon_reachable(b):
            if not b.get("isAccessible", False):
                return False
            req = b.get("requiresMilestones")
            return req is not None and set(req) <= _bms
        regular_beacons = {k: v for k, v in regular_beacons.items() if _beacon_reachable(v)}
        diet_beacons    = {k: v for k, v in diet_beacons.items()    if _beacon_reachable(v)}

    return (data, crafters, modules, specials, regular_beacons, diet_beacons,
            tech_prod, accessible_recipes, accessible_crafters,
            turd_module_effects, reachable_techs)


# ---------------------------------------------------------------------------
# Technology / accessibility filtering
# ---------------------------------------------------------------------------

def _tech_science_packs(tech):
    """Return the set of science-pack goods required by a technology."""
    return {ing["goods"] for ing in (tech.get("ingredients") or [])
            if "science-pack" in ing["goods"]}


def compute_reachable_techs(technologies):
    """
    Return the set of technology names whose science-pack requirements are
    fully satisfied by SCIENCE_MILESTONE (i.e. already-researched techs).

    Uses YAFC's per-tech requiresMilestones field — a tech is reachable iff every
    milestone it requires is in SCIENCE_MILESTONE.  Count=0 techs are excluded
    (they contribute nothing to tech_prod and never enter the lab variant chain).
    See [[yafc-accessibility-algorithm]].
    """
    if SCIENCE_MILESTONE is None:
        return {t["name"] for t in technologies if t.get("isAccessible", False)}
    milestone_set = set(SCIENCE_MILESTONE)
    reachable = set()
    for tech in technologies:
        if not tech.get("isAccessible", False):
            continue
        if (tech.get("count") or 0) <= 0:
            continue
        req = tech.get("requiresMilestones")
        if req is None:
            continue   # YAFC says inaccessible at endgame; skip
        if set(req) <= milestone_set:
            reachable.add(tech["name"])
    return reachable


def compute_accessible_recipes(data, reachable_techs):
    """
    Return names of recipes (and mechanics) that are accessible under the
    current science milestone.  _RECIPE_SKIP entries are always excluded.

    Uses YAFC's per-object requiresMilestones field (exported from the
    accessibility BFS) — a recipe is accessible iff every milestone it requires
    is in SCIENCE_MILESTONE, plus standard ALLOW_MINING_RECIPES filtering.
    See [[yafc-accessibility-algorithm]] for what requiresMilestones encodes.

    Recipes/mechanics unlocked by an explicit RESEARCHED_TECHNOLOGIES entry are
    re-added at the end via their technologyUnlock list (YAFC's BFS uses the
    standard milestone-pruning logic and doesn't know about our bootstrap-tech
    overrides).
    """
    all_recipes = list(data["recipes"]) + list(data.get("mechanics", []))
    milestone_set = set(SCIENCE_MILESTONE) if SCIENCE_MILESTONE is not None else None

    def _accessible(r):
        if not r.get("isAccessible", False) or r["name"] in _RECIPE_SKIP:
            return False
        if milestone_set is None:
            return True   # endgame: keep every YAFC-accessible recipe
        req = r.get("requiresMilestones")
        if req is None:
            return False  # YAFC flagged as inaccessible-at-endgame; skip
        return set(req) <= milestone_set

    accessible = {r["name"] for r in all_recipes if _accessible(r)}

    # Add recipes unlocked by RESEARCHED_TECHNOLOGIES — these are bootstrap techs
    # the user explicitly granted on top of the milestone (YAFC's BFS doesn't know
    # about them).  Only matters when SCIENCE_MILESTONE is set.
    if milestone_set is not None and reachable_techs:
        bootstrap = set(reachable_techs) - {
            t["name"] for t in data.get("technologies", [])
            if t.get("isAccessible", False)
            and set(t.get("requiresMilestones") or []) <= milestone_set
        }
        if bootstrap:
            for r in all_recipes:
                if r.get("isAccessible", False) and r["name"] not in _RECIPE_SKIP:
                    if any(t in bootstrap for t in (r.get("technologyUnlock") or [])):
                        accessible.add(r["name"])

    # Apply mining filter AFTER bootstrap re-addition so that bootstrap techs
    # (e.g. hidden-mining-fluid-autounlock) cannot resurrect mining mechanics that
    # ALLOW_MINING_RECIPES=False is meant to exclude.
    if not ALLOW_MINING_RECIPES:
        # Keep mining recipes whose ingredients include a *-farming-fluid (mega-farm
        # chains: mova, native-flora, kicalk, tuuphra, yotoi, ralesia, rennea, ...).
        def _is_farming(m):
            return any((i.get("goods") or "").endswith("-farming-fluid")
                       for i in (m.get("ingredients") or []))
        accessible -= {r["name"] for r in data.get("mechanics", [])
                       if r.get("category", "").startswith("mining")
                       and not _is_farming(r)}
        accessible -= {r["name"] for r in data["recipes"]
                       if r["name"].startswith("nexelit-from-")}

    return accessible


def compute_accessible_crafters(data, accessible_recipe_names):
    """
    Return names of crafter entities accessible under the current milestone.

    A crafter is accessible iff:
      1. Some recipe in accessible_recipe_names produces the crafter as an item,
         OR
      2. It's truly virtual (no recipe in the whole data set produces it as an
         item), in which case YAFC's BFS via rootAccessible decides
         (requiresMilestones must be satisfied).

    Rule 1 covers the RESEARCHED_TECHNOLOGIES bootstrap path automatically — if
    the construction recipe is in accessible_recipe_names, the crafter is too.
    YAFC's per-crafter requiresMilestones is not used here directly because
    YAFC's entity dependency tree can find OR-paths that bypass the construction
    recipe (e.g. loot from mining the placed entity), giving a permissive
    `requiresMilestones=[]` for crafters that are actually tech-locked.

    Rule 2 catches `spoilage` (used by spoil.* mechanics with no construction
    recipe) and similar virtuals.  Secondary-mode variants like `tidal-mk04-solar`
    are NOT truly virtual — their parent item is constructible — so they fall
    under rule 1 with parent accessibility inheritance.
    """
    if SCIENCE_MILESTONE is None:
        return {c["name"] for c in data["crafters"] if c.get("isAccessible", False)}

    all_rs = list(data["recipes"]) + list(data.get("mechanics", []))
    # Goods produced by ANY recipe (constructible items)
    all_produced_names = {p["goods"] for r in all_rs for p in (r.get("products") or [])}
    # Goods produced by ACCESSIBLE recipes (currently constructible)
    producible = {p["goods"] for r in all_rs if r["name"] in accessible_recipe_names
                  for p in (r.get("products") or [])}
    milestone_set = set(SCIENCE_MILESTONE)

    def _accessible(c):
        if not c.get("isAccessible", False):
            return False
        name = c["name"]
        # Rule 1: direct construction recipe is accessible.
        if name in producible:
            return True
        # Rule 2: truly virtual — no producing recipe anywhere.
        if name not in all_produced_names:
            # Use YAFC's BFS verdict — covers spoilage, character, etc.
            req = c.get("requiresMilestones")
            return req is not None and set(req) <= milestone_set
        # Rule 1b: secondary-mode variant — same item as a parent crafter, just a
        # different operational mode (e.g. multiblade-turbine-mk01-blank shares the
        # base entity with multiblade-turbine-mk01).  Distinguished from tier
        # upgrades like `botanical-nursery-mk04` (which IS its own item, just
        # tech-locked) by: the variant itself has NO own producing recipe in the
        # entire data set, but its name-stripped prefix IS a producible item.
        if name not in all_produced_names:
            parts = name.rsplit("-", 1)
            if len(parts) == 2 and parts[0] in producible:
                return True
        return False

    return {c["name"] for c in data["crafters"] if _accessible(c)}


def load_turd_definitions():
    """Load parser output from turd_parser.py.  Returns {} if file missing."""
    if not os.path.exists(TURD_DEFINITIONS_FILE):
        return {}
    with open(TURD_DEFINITIONS_FILE, encoding="utf-8") as f:
        return json.load(f)


def _gate_turds_by_integratability(turd_defs, selections, recipes_by_name, reachable_techs):
    """Per current SCIENCE_LEVEL, enable a selected TURD only when it can be properly
    integrated now — modelling "don't research the TURD until the factory can use it".

    A TURD with recipe effects is enabled iff:
      (1) at least one of its newly-enabled recipes is USABLE now — `requiresMilestones ⊆
          milestone` (YAFC's `requiresMilestones` means "this recipe's ingredient chain is
          accessible here", i.e. it can run, NOT "the TURD is researchable here"); AND
      (2) for every NEEDED good G (used now) that the TURD's usable recipes produce, at least
          ONE of those recipes makes G CLEANLY (no stranded byproduct).  It is held iff some
          needed G is producible ONLY via stranding recipes — then making G via this TURD forces
          an unusable byproduct in.  (A recipe is "stranding" if it has an output with no use now.
          "Produces"/"output" means NET output via `_outputs` — a good both consumed and produced
          is a CATALYST, not a product, e.g. nano-cellulose-sap borrows+returns `bulk-inserter`
          while really just making `resveratrol`; counting the catalyst as a product would wrongly
          hold sap.)

    Granularity matters — it must be PER-NEEDED-GOOD, not per-recipe:
      • "any recipe strands → hold" OVER-holds: vrauks's newest paddock tier strands its building,
        but its lower `*-with-lamp` tiers make `small-lamp` cleanly → vrauks shouldn't be held
        (and "any" made the held set non-monotonic — held/free/held as each tier unlocked one
        milestone before its `*-pyvoid` disposal).
      • "every recipe strands → hold" UNDER-holds: guar has a dead-end recipe (so not every recipe
        strands), yet the needed good `guar` is producible ONLY via `guar-1-guarpulse`, which
        strands `zinc-nanocomplex` → guar MUST be held (else the LP force-disposes zinc-nanocomplex;
        holding is ~5M cheaper at L7).
      • per-needed-good gets both right: yaedols (every yaedols-X-hot-air strands cold-air → held),
        guar (only producer of `guar` strands → held), vrauks/numal (small-lamp/barrel have a clean
        producer recipe → not held), cc (`caravan-turd` is a dead-end, makes no needed good → not
        held).  The held set is monotonic per TURD.
    `apply_turd_selections._milestone_ok` already drops a TURD's not-yet-usable recipes, so a mixed
    early/late TURD still turns on for its usable tiers.  Module-only TURDs are always on.

    Endgame-safety: at the endgame milestone every good has a consumer (≥ a `*-pyvoid` disposal),
    so nothing is "stranded" → no recipe strands → the guard can't fire → the search's endgame-
    optimal pick is preserved exactly.  Conservative edge: this only inspects the TURD's OWN
    recipes, so a needed good producible only-via-stranding WITHIN the TURD is flagged even if it
    has a clean NON-TURD producer (sap/tuuphra at L5 — `bulk-inserter`/`starch` come from
    elsewhere); holding is then pessimistic but safe, and still a no-op at endgame.  Checking
    non-TURD producers structurally is too fragile (barrel/spoilage inverse-pairs masquerade as
    clean sources — it wrongly un-held yaedols in testing); the airtight test is a feasibility
    re-solve.

    Returns (filtered_selections, {held_master_tech: reason}).
    """
    if SCIENCE_MILESTONE is None or recipes_by_name is None:
        return selections, {}
    milestone = set(SCIENCE_MILESTONE)

    def _usable(rname):
        # Mirrors apply_turd_selections._milestone_ok (req=None = YAFC-inaccessible, kept).
        req = (recipes_by_name.get(rname) or {}).get("requiresMilestones")
        return req is None or set(req) <= milestone

    # consumed_now: goods that have a use at this milestone — consumed by a recipe usable now,
    # or a production target.  An output NOT in this set is STRANDED here.  (req=None recipes
    # are YAFC-inaccessible and excluded; treating their inputs as "used" would be over-
    # optimistic, and excluding them keeps the guard conservative — safer to over-hold.)
    consumed_now = set(PRODUCTION_TARGETS)
    for r in recipes_by_name.values():
        req = r.get("requiresMilestones")
        if req is not None and set(req) <= milestone:
            consumed_now.update(i["goods"] for i in r.get("ingredients", []) if i.get("goods"))

    def _outputs(rn):
        # NET outputs only: a good both produced AND consumed by the recipe is a CATALYST, not a
        # real product (e.g. nano-cellulose-sap borrows+returns `bulk-inserter`; dig-site -turd
        # creatures) — exclude it, matching _compute_forcing_risk's net-coefficient view.  Without
        # this the gate mis-reads the catalyst as a "needed output only producible via a stranding
        # recipe" and wrongly holds the TURD (sap: nano-cellulose-sap is really just a resveratrol
        # maker → a dead-end here, not a forced bulk-inserter producer).
        r = recipes_by_name.get(rn) or {}
        ins = {i["goods"] for i in r.get("ingredients", []) if i.get("goods")}
        return [p["goods"] for p in r.get("products", []) if p.get("goods") and p["goods"] not in ins]

    def _strands(rn):
        # True if recipe rn co-produces a STRANDED byproduct (an output with no use now).
        return any(g not in consumed_now for g in _outputs(rn))

    active = dict(selections)
    held = {}
    for mt, sub in selections.items():
        if not sub or (reachable_techs is not None and mt not in reachable_techs):
            continue
        up = turd_defs.get(mt)
        st = up.get("sub_techs", {}).get(sub) if up else None
        if not st:
            continue
        recs = [e.get("recipe") if e.get("type") == "unlock-recipe" else e.get("new")
                for e in st.get("effects", [])
                if e.get("type") in ("unlock-recipe", "recipe-replacement")]
        recs = [r for r in recs if r]
        if not recs:
            continue                      # module-only TURD → always enabled
        usable = [r for r in recs if _usable(r)]
        if not usable:
            active[mt] = None             # (1) nothing usable yet
            held[mt] = f"{sub}: no recipe usable at this milestone"
            continue
        # (2) hold back iff the TURD provides NO clean way to make some NEEDED good it produces:
        # i.e. some needed good G (used now) such that EVERY usable recipe of this TURD that
        # OUTPUTS G also strands a byproduct.  Then making G via this TURD forces the byproduct.
        # This is PER-NEEDED-GOOD, which is the right granularity — not "any recipe forces"
        # (over-holds: vrauks's stranded top-tier building would hold it even though its lower
        # tiers make small-lamp cleanly) and not "every recipe forces" (under-holds: guar has a
        # dead-end recipe, so not every recipe forces, yet the needed good `guar` is producible
        # ONLY via guar-1-guarpulse, which strands zinc-nanocomplex → must hold).  A dead-end
        # recipe (no needed output) never rescues a needed good, and a clean recipe FOR G does.
        # Holds yaedols (yaedols only via *-hot-air, strands cold-air) and guar (guar only via
        # guarpulse); not vrauks/numal (small-lamp/barrel have clean producer recipes) or cc.
        needed_goods = {g for r in usable for g in _outputs(r) if g in consumed_now}
        flagged = None
        for g in sorted(needed_goods):
            producers_g = [r for r in usable if g in _outputs(r)]
            if all(_strands(r) for r in producers_g):
                r0 = producers_g[0]
                strand0 = next(o for o in _outputs(r0) if o not in consumed_now)
                flagged = (g, r0, strand0)
                break
        if flagged:
            active[mt] = None
            held[mt] = (f"{sub}: needed '{flagged[0]}' is only producible via stranding "
                        f"recipes (e.g. '{flagged[1]}' strands '{flagged[2]}')")
    return active, held


def apply_turd_selections(turd_defs, selections, accessible_recipes,
                          accessible_crafters, crafters_dict,
                          reachable_techs=None, recipes_by_name=None):
    """
    Apply TURD sub_tech choices to the LP-relevant accessibility sets and
    compute the per-crafter hidden-beacon module bonus.

    reachable_techs: if provided, a TURD whose master tech is not in this set
    is treated as unselected — its effects are not applied and all its crafter
    variants are removed from accessible_crafters.  Pass None to skip the gate

    recipes_by_name: if provided, newly added recipes (unlock-recipe and
    recipe-replacement new) are milestone-gated: a recipe is only added if
    its requiresMilestones ⊆ SCIENCE_MILESTONE.  req=None (truly dead-end
    inaccessible) is kept to avoid silently dropping valid unlocks.  When
    None, no filtering is applied (used by tests and bench scripts).
    (used by bench scripts and unit tests that don't have a milestone context).

    Returns (new_accessible_recipes, new_accessible_crafters, turd_module_effects)
    where turd_module_effects maps each affected crafter name to a tuple
    (speed_bonus, productivity_bonus, consumption_bonus) — the contribution of
    one hidden module placed in the crafter's hidden TURD beacon.

    Per-tier farm-building speed scaling matches build_module_effects_turd in
    pyalienlife/scripts/turd/turd.lua: when the upgrade has a module_category,
    speed is non-zero, and the mk1 entity isn't already at speed 1.0, the
    effective speed bonus for tier i scales as (i * module_slots + 1) * speed.
    """
    accessible_recipes = set(accessible_recipes)
    accessible_crafters = set(accessible_crafters)
    turd_module_effects = {}

    def _is_reachable(master_tech):
        return reachable_techs is None or master_tech in reachable_techs

    def _milestone_ok(rname):
        """True iff recipe's requiresMilestones ⊆ SCIENCE_MILESTONE (or no data/endgame)."""
        if SCIENCE_MILESTONE is None or recipes_by_name is None:
            return True
        req = (recipes_by_name.get(rname) or {}).get("requiresMilestones")
        return req is None or set(req) <= set(SCIENCE_MILESTONE)

    # First pass: filter out crafters belonging to non-selected sub_techs.
    # YAFC marks every "<entity>-turdN" variant as isAccessible=True (the entity exists
    # in the prototype graph) even when no recipe constructs it — recipe accessibility
    # is tech-gated correctly (turd-* techs excluded), but entity accessibility is not.
    # Without this filter, the LP would include variants for sub_techs the player did
    # not pick (e.g., turd1 and turd3 crafters both present when only "jacket"=turd3
    # is selected).  An unreachable TURD is treated as unselected: all its crafter
    # variants are removed.
    for master_tech, upgrade in turd_defs.items():
        selected = selections.get(master_tech) if _is_reachable(master_tech) else None
        for sub_tech_name, sub_tech in upgrade.get("sub_techs", {}).items():
            if sub_tech_name == selected:
                continue
            for effect in sub_tech.get("effects", []):
                if effect.get("type") == "machine-replacement":
                    new = effect.get("new")
                    if new:
                        accessible_crafters.discard(new)

    for master_tech, sub_tech_name in selections.items():
        if not sub_tech_name:
            continue
        if not _is_reachable(master_tech):
            continue  # TURD master tech not yet researched under current milestone
        upgrade = turd_defs.get(master_tech)
        if not upgrade:
            continue
        sub_tech = upgrade["sub_techs"].get(sub_tech_name)
        if not sub_tech:
            continue

        affected = upgrade.get("affected_entities", [])
        module_category = upgrade.get("module_category")

        for effect in sub_tech["effects"]:
            etype = effect.get("type")
            if etype == "unlock-recipe":
                rec = effect.get("recipe")
                if rec and _milestone_ok(rec):
                    accessible_recipes.add(rec)
            elif etype == "recipe-replacement":
                # Only swap if the old recipe was actually accessible.  Otherwise
                # the replacement would resurrect a recipe variant that was filtered
                # earlier (e.g. nexelit-from-*-work-o-dile was filtered by
                # ALLOW_MINING_RECIPES=False; cc TURD's replacement to
                # nexelit-from-*-work-o-dile-turd would bypass that filter and
                # introduce a "work-o-dile-turd" mining recipe at SCIENCE_LEVELs
                # where the base creature isn't even unlocked).
                old, new = effect.get("old"), effect.get("new")
                if old in accessible_recipes:
                    accessible_recipes.discard(old)
                    if new and _milestone_ok(new):
                        accessible_recipes.add(new)
            elif etype == "machine-replacement":
                # Same accessibility guard: only swap when the old crafter is
                # actually accessible.
                old, new = effect.get("old"), effect.get("new")
                if old in accessible_crafters:
                    accessible_crafters.discard(old)
                    if new:
                        accessible_crafters.add(new)
            elif etype == "module-effects":
                speed = float(effect.get("speed") or 0.0)
                prod  = float(effect.get("productivity") or 0.0)
                cons  = float(effect.get("consumption") or 0.0)
                mk1 = crafters_dict.get(affected[0]) if affected else None
                farm_scaling = (
                    module_category is not None
                    and mk1 is not None
                    and speed != 0.0
                    and mk1.get("baseCraftingSpeed", 1.0) != 1.0
                )
                for i, ent_name in enumerate(affected, start=1):
                    ent = crafters_dict.get(ent_name)
                    if ent is None:
                        continue
                    eff_speed = ((i * (ent.get("moduleSlots", 0) or 0) + 1) * speed
                                 if farm_scaling else speed)
                    s, p, c = turd_module_effects.get(ent_name, (0.0, 0.0, 0.0))
                    turd_module_effects[ent_name] = (s + eff_speed, p + prod, c + cons)

    global _LAST_TURD_EFFECTS
    _LAST_TURD_EFFECTS = dict(turd_module_effects)
    return accessible_recipes, accessible_crafters, turd_module_effects

def _is_infinite_tech(tech_name):
    return any(tech_name.startswith(p + "-") for p in _INFINITE_RESEARCH_PREFIXES)


def _build_truly_infinite_names(technologies):
    """Return the set of tech names that are the truly repeating infinite tier.

    Each prefix family (mining-productivity, pumping-productivity,
    worker-robots-speed) has N tiers; tiers 1..N-1 are finite (researched once)
    and tier N is the actually-infinite one (max_level='infinite' in the Lua
    prototype).  YAFC does not export an isInfinite flag, so we identify the
    infinite tier as the highest-numbered accessible member of each family.
    """
    import re as _re
    best: dict = {}   # prefix → (max_tier_num, tech_name)
    for tech in technologies:
        if not tech.get("isAccessible"):
            continue
        for prefix in _INFINITE_RESEARCH_PREFIXES:
            m = _re.fullmatch(re.escape(prefix) + r"-(\d+)", tech["name"])
            if m:
                n = int(m.group(1))
                if n > best.get(prefix, (-1, ""))[0]:
                    best[prefix] = (n, tech["name"])
                break
    return {name for _, name in best.values()}


def synthesize_lab_recipe(technologies):
    """
    Average science pack consumption per research unit and mean research time.

    Returns (lab_weights, mean_time) where:
      lab_weights[g] = Σ(count_i × amount_{g,i}) / Σ count_i
                       — average packs of type g consumed per Factorio research unit
      mean_time      = Σ(count_i × time_i) / Σ count_i
                       — count-weighted average research_unit_energy (seconds per unit
                          at lab speed 1.0); used by make_lab_variants for lab_et_base.

    The pack formula (amount × count, normalised per Σcount) is correct for
    steady-state pack demand regardless of per-tech time variation; only
    mean_time drives the cartridge-rate and SIZE_COST correction.

    Skips trigger techs (hasResearchTriggerCraft etc.) and count=0 techs.

    Infinite techs (mining/pumping-productivity-*) are treated differently from
    finite techs: they are never "done", so they are never excluded by the
    "already accessible" check.  A finite tech whose packs ⊆ MILESTONE has been
    researched once and should not drive ongoing lab production; an infinite tech
    with the same pack set is still being researched indefinitely.

    Filtering rules (applied to finite techs):
      SCIENCE_TARGET set   → include techs with packs ⊆ (MILESTONE ∪ TARGET) that
                             need ≥1 TARGET pack (not-yet-accessible, within reach).
      SCIENCE_MILESTONE only → include techs with packs ⊄ MILESTONE (not yet done).
      Both None            → include all finite techs (whole-game average).

    Filtering rules (applied to infinite techs):
      SCIENCE_TARGET set   → include if packs ⊆ (MILESTONE ∪ TARGET).
      SCIENCE_MILESTONE only → include if packs ⊆ MILESTONE (reachable at current tier).
      Both None            → include all infinite techs.

    Endgame case: when MILESTONE covers all science packs, all finite techs are
    excluded and lab weights come solely from infinite tech tiers (the only
    ongoing research).
    """
    milestone_set = set(SCIENCE_MILESTONE) if SCIENCE_MILESTONE is not None else set()
    target_set    = set(SCIENCE_TARGET)    if SCIENCE_TARGET    is not None else set()
    allowed_set   = milestone_set | target_set

    # Only the highest-numbered tier in each prefix family is truly infinite
    # (max_level="infinite" in Lua).  Earlier tiers share the same prefix but
    # are finite — they were researched once and should be excluded as "already
    # done" at appropriate milestones, not treated as perpetual ongoing research.
    # Computed once in _load_raw_data and cached; fall back to building on demand
    # (e.g. when called from tests before _load_raw_data has run).
    truly_infinite = _TRULY_INFINITE_NAMES or _build_truly_infinite_names(technologies)

    weights = defaultdict(float)
    total_count = 0.0
    total_weighted_time = 0.0
    for tech in technologies:
        count = tech.get("count") or 0
        if count <= 0:
            continue
        flags = tech.get("flags") or []
        if any(f.startswith("hasResearchTrigger") for f in flags):
            continue

        packs    = _tech_science_packs(tech)
        infinite = tech["name"] in truly_infinite

        if infinite:
            # Infinite techs: include when reachable (packs ⊆ MILESTONE ∪ TARGET).
            # Never excluded as "already done" — they repeat forever.
            if milestone_set or target_set:
                if not (packs <= allowed_set):
                    continue
        elif target_set:
            # Finite + target: within reach, needs ≥1 target pack, and not yet fully
            # accessible.  The "not (packs <= milestone_set)" guard excludes techs whose
            # packs are entirely within the already-researched milestone — they're done
            # and should not drive lab production even when target ⊆ milestone.
            if not (packs <= allowed_set and packs & target_set and not (packs <= milestone_set)):
                continue
        elif milestone_set:
            # Finite + milestone only: not yet accessible.
            if packs <= milestone_set:
                continue
        # Both None: include everything.

        time = tech.get("time", 1.0)
        for ing in tech.get("ingredients", []):
            weights[ing["goods"]] += ing["amount"] * count
        total_count += count
        total_weighted_time += count * time

    if total_count == 0:
        return {}, 1.0
    mean_time = total_weighted_time / total_count
    return {g: w / total_count for g, w in weights.items()}, mean_time


def milestone_research_work(technologies):
    """Total research work to *clear* the current milestone, split finite/infinite.

    Returns (finite_work, infinite_work_per_level) in Factorio research outputs
    (= Σ tech.count for included techs).  One LP 'research' unit = one Factorio
    research output (after the synthesize_lab_recipe normalisation fix), so these
    sums are directly comparable to the LP's research production rate.

    finite_work is W_L (one-time techs that gate the next milestone).
    infinite_work_per_level is the per-tier cost of perpetual researches
    (mining/pumping productivity, …).  The planner uses finite_work as W_L for
    normal levels and a capped multiple of infinite_work_per_level (W_cap) for
    the endgame milestone, where finite_work→0.

    Uses the identical reachability/already-done filter as synthesize_lab_recipe.
    """
    milestone_set = set(SCIENCE_MILESTONE) if SCIENCE_MILESTONE is not None else set()
    target_set    = set(SCIENCE_TARGET)    if SCIENCE_TARGET    is not None else set()
    allowed_set   = milestone_set | target_set
    truly_infinite = _TRULY_INFINITE_NAMES or _build_truly_infinite_names(technologies)

    finite_work = 0.0
    infinite_work = 0.0
    for tech in technologies:
        count = tech.get("count") or 0
        if count <= 0:
            continue
        flags = tech.get("flags") or []
        if any(f.startswith("hasResearchTrigger") for f in flags):
            continue

        packs    = _tech_science_packs(tech)
        infinite = tech["name"] in truly_infinite
        work = count  # Factorio research outputs (matches LP 'research' unit)

        if infinite:
            if (milestone_set or target_set) and not (packs <= allowed_set):
                continue
            infinite_work += work
        elif target_set:
            if not (packs <= allowed_set and packs & target_set and not (packs <= milestone_set)):
                continue
            finite_work += work
        elif milestone_set:
            if packs <= milestone_set:
                continue
            finite_work += work
        else:
            finite_work += work

    return finite_work, infinite_work


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------

def _module_tier(name: str) -> int:
    """mk-level (1..4) encoded in a creature module's NAME.  Handles both the common
    `-mk0N` suffix (dhilmos-mk03, skimmer-module-mk03, cadaveric-arum-mk04-a) and the
    bare trailing-digit form used only by zipir (zipir1..zipir4).  No tier suffix → 1."""
    m = re.search(r"mk0*(\d+)", name) or re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 1


def _creature_family(category: str) -> str:
    """Normalise a module category to its creature family for MAX_CREATURE_LEVEL lookup.
    Strips a trailing `-mk0N` (sap-mk03 → sap); every other category is its own family."""
    m = re.match(r"(.*)-mk0*\d+$", category)
    return m.group(1) if m else category


def _apply_creature_level_cap(modules):
    """Drop creature/plant modules above their family's MAX_CREATURE_LEVEL cap.  Only
    families in MAX_CREATURE_LEVEL are touched (explicit allow-list — see config block);
    everything else passes through untouched.  Raises if a capped family is left with no
    module at all (cap set too low / a missed tier encoding), which would otherwise starve
    a creature-restricted crafter and surface only later as a coverage invariant FAIL."""
    capped = {
        n: m for n, m in modules.items()
        if (_fam := _creature_family(m["category"])) not in MAX_CREATURE_LEVEL
           or _module_tier(n) <= MAX_CREATURE_LEVEL[_fam]
    }
    kept_families = {_creature_family(m["category"]) for m in capped.values()}
    starved = [
        fam for fam in MAX_CREATURE_LEVEL
        if fam not in kept_families
        and any(_creature_family(m["category"]) == fam for m in modules.values())
    ]
    if starved:
        raise ValueError(
            f"MAX_CREATURE_LEVEL cap removed ALL modules for creature family(ies) "
            f"{starved} — cap is too low (must be >= 1) or a tier encoding was missed."
        )
    return capped


def _cap_orphaned_recipes(recipes_by_name, accessible_recipes, accessible_crafters,
                          crafters, modules):
    """Recipes the creature-level cap renders unbuildable.  A few PyAlienLife recipes
    tier-gate their `allowedModuleCategories` to a specific creature TIER (e.g. sap-mk03's
    cats are [sap-mk03, sap-mk04]); once the cap removes those module tiers, no module the
    recipe accepts survives, and its only crafters are creature-restricted (which emit a
    variant ONLY with a module).  So the recipe can't run — drop it (the lower-tier sap
    recipes still produce the good).  Returns the set of recipe names to drop.

    This CANNOT misfire on normal recipes: their allowedModuleCategories include a standard
    category (productivity/speed/...) whose modules always survive, so the cats∩survivors
    test is non-empty.  Creature recipes keyed by creature NAME (cats=[dhilmos]) likewise
    keep their surviving lower tiers (category 'dhilmos' still has modules).  Only the
    category==tier families (sap) can be orphaned."""
    surviving_cats = {m["category"] for m in modules.values()}
    std = frozenset(("productivity", "speed", "efficiency", "quality"))

    def creature_restricted(c):
        cats = c.get("allowedModuleCategories")
        return cats is not None and not std.intersection(cats)

    orphaned = set()
    for name in accessible_recipes:
        r = recipes_by_name.get(name)
        if r is None:
            continue
        cats = r.get("allowedModuleCategories")
        if not cats or surviving_cats.intersection(cats):
            continue   # unrestricted, or some allowed module still survives
        rcs = [crafters[c] for c in r.get("crafters", [])
               if c in accessible_crafters and c in crafters]
        if rcs and all(creature_restricted(c) for c in rcs):
            orphaned.add(name)
    return orphaned


def best_speed_module(modules_dict, beacon):
    """Highest-speed non-ee module the beacon can transmit."""
    allowed = set(beacon.get("allowedModuleCategories") or [])
    best = None
    for m in modules_dict.values():
        if m["baseSpeed"] <= 0 or m["name"].startswith("ee-"):
            continue
        if allowed and m["category"] not in allowed:
            continue
        if best is None or m["baseSpeed"] > best["baseSpeed"]:
            best = m
    return best


def best_prod_module(recipe, crafter, modules_dict):
    """
    Highest-productivity non-ee, non-vatbrain module that both the recipe and
    the crafter permit (None = allowedModuleCategories is unrestricted).
    """
    r_cats = recipe.get("allowedModuleCategories")
    c_cats = crafter.get("allowedModuleCategories")
    best = None
    for m in modules_dict.values():
        if m["baseProductivity"] <= 0 or m["name"].startswith("ee-"):
            continue
        if m["category"] == "vatbrain":
            continue
        cat = m["category"]
        if r_cats is not None and cat not in r_cats:
            continue
        if c_cats is not None and cat not in c_cats:
            continue
        if best is None or m["baseProductivity"] > best["baseProductivity"]:
            best = m
    return best


def best_eff_module(recipe, crafter, modules_dict):
    """Most energy-efficient module (most negative baseConsumption) that both recipe and
    crafter permit. Used to fill module slots in base (no-prod-module) fuel-consuming variants."""
    r_cats = recipe.get("allowedModuleCategories")
    c_cats = crafter.get("allowedModuleCategories")
    best = None
    for m in modules_dict.values():
        if (m.get("baseConsumption") or 0.0) >= 0.0:
            continue  # efficiency modules have negative baseConsumption
        cat = m["category"]
        if r_cats is not None and cat not in r_cats:
            continue
        if c_cats is not None and cat not in c_cats:
            continue
        if best is None or m["baseConsumption"] < best["baseConsumption"]:
            best = m
    return best


def best_speed_module_for_crafter(recipe, crafter, modules_dict):
    """Highest-speed module with no productivity bonus that both recipe and crafter permit.
    Used to generate speed-only variants (e.g. creature modules in reproductive complexes).
    Returns None if no eligible module exists or if a prod module should be used instead.
    """
    r_cats = recipe.get("allowedModuleCategories")
    c_cats = crafter.get("allowedModuleCategories")
    best = None
    for m in modules_dict.values():
        if m.get("baseSpeed", 0.0) <= 0:
            continue
        if m.get("baseProductivity", 0.0) > 0:
            continue  # prod modules are handled by best_prod_module
        cat = m["category"]
        if r_cats is not None and cat not in r_cats:
            continue
        if c_cats is not None and cat not in c_cats:
            continue
        if best is None or m["baseSpeed"] > best["baseSpeed"]:
            best = m
    return best


# ---------------------------------------------------------------------------
# Beacon geometry
# ---------------------------------------------------------------------------

_SPACES_BETWEEN_MACHINES = 3  # belt/pipe gap tiles between crafter rows

def bpb(crafter_w: int, crafter_h: int, beacon: dict) -> float:
    """
    Buildings Per Beacon: discrete grid layout.
    Short crafter axis (x) is packed tight; long axis (y) includes a gap for belts/pipes.
    A machine counts when at least one tile overlaps the beacon supply area on each axis.
    Matches modules_pyanodons_trials.py.
    """
    x = min(crafter_w, crafter_h)
    y = max(crafter_w, crafter_h) + _SPACES_BETWEEN_MACHINES
    radius = beacon["supplyAreaDistance"]
    beacon_reach = 2 * radius + beacon["width"]
    rows = 2 * (math.floor((radius - 1) / y) + 1)
    cols = math.floor((beacon_reach - 2) / x) + 2
    return rows * cols


def diagonal_beacons(k: int, beacon_family: dict):
    """
    Return the k-beacon diagonal set: (5,5),(4,4),...,(6-k,6-k).
    Each entry is (am, beacon_dict).
    """
    result = []
    for i in range(5, 5 - k, -1):
        b = beacon_family.get((i, i))
        if b:
            result.append((i, b))
    return result


# ---------------------------------------------------------------------------
# Variant construction
# ---------------------------------------------------------------------------

def _eff_time(recipe_time, crafter_speed, speed_bonus, base_speed=0.0):
    """Effective seconds per recipe run."""
    return recipe_time / (crafter_speed * max(0.2, 1.0 + speed_bonus + base_speed))


def _logistics(inputs, outputs, specials):
    """Sum of non-special, non-virtual i/o amounts. Fuel-group goods are virtual."""
    return (sum(a for g, a in inputs.items()
                if g not in specials and not g.startswith(_FUEL_GROUP_PREFIX)) +
            sum(a for g, a in outputs.items()
                if g not in specials and not g.startswith(_FUEL_GROUP_PREFIX)))


def _valid_solid_fuels(fuels, etype, goods_dict):
    """Frozenset of fuels with positive fuelValue for a SolidFuel/FluidFuel crafter."""
    return frozenset(
        f for f in fuels
        if goods_dict.get(f) and (goods_dict[f].get("fuelValue") or 0.0) > 0.0
    )


def _valid_fluid_heat_fuels(fuels, goods_dict, max_temp=None):
    """Frozenset of FluidHeat reactor fuels with positive heatValue (UF6, puo2, etc.).

    max_temp: if given, only include fuels whose @T temperature is <= max_temp.
    Each reactor tier exports the same full fuel list; workingTempMax is the actual cap.
    """
    result = []
    for f in fuels:
        if f.startswith("ee-"):
            continue
        g = goods_dict.get(f)
        if not g or (g.get("heatValue") or 0.0) <= 0.0:
            continue
        if max_temp is not None:
            at = f.rfind("@")
            if at >= 0:
                try:
                    if float(f[at + 1:]) > max_temp:
                        continue
                except ValueError:
                    pass
        result.append(f)
    return frozenset(result)


def _build_fuel_groups(crafters_dict, goods_dict, accessible_crafters=None):
    """Map (energy_type_key, frozenset(valid_fuels)) → artificial good '_fuel_group_N'.

    Three crafter classes produce fuel groups:
    - SolidFuel / FluidFuel: energy from fuelValue items/fluids; consumption = basePower (W).
    - FluidHeat-reactor: energy from heatValue fluids (UF6, puo2); consumption = basePower (MW)
      with fuelConsumptionLimit=0. basePower in MW is a YAFC quirk for reactor entities.

    -turd crafters are skipped unless they are in accessible_crafters (i.e. selected
    via TURD_SELECTIONS), which would mean they replace their non-turd counterpart.
    """
    groups = {}
    idx = 0
    for crafter in crafters_dict.values():
        cname = crafter["name"]
        # Inaccessible crafters (locked behind unreachable techs) would create fuel groups
        # with no consumers in the LP — every conversion variant for that group would be
        # a pure byproduct.  Skip them when an accessibility filter is provided.
        if accessible_crafters is not None and cname not in accessible_crafters:
            continue
        if re.search(r"-turd\d*$", cname) and (
            accessible_crafters is None or cname not in accessible_crafters
        ):
            continue
        e = crafter.get("energy") or {}
        etype = e.get("type", "")
        if etype in ("SolidFuel", "FluidFuel"):
            valid = _valid_solid_fuels(e.get("fuels") or [], etype, goods_dict)
            if not valid:
                continue
            key = (etype, valid)
        elif (etype == "FluidHeat"
              and not (e.get("fuelConsumptionLimit") or 0.0)
              and (crafter.get("basePower") or 0.0) > 0.0):
            # Reactor entities: basePower is their heat-consumption rate in MW.
            # Filter fuels by workingTempMax so each reactor tier gets its own fuel group.
            # Include workingTempMin/Max in the key so the conversion can CAP each fuel's usable
            # energy at (min(fuelTemp,wtMax)-wtMin)*heatCapacity — YAFC discards the heat of a fuel
            # hotter than the reactor's max (e.g. puo2 @9999 in a wtMax=3000 MOX reactor uses only
            # 0.24 of its 0.80 heatValue), so different-wtMax tiers need different per-fuel energy.
            wt_min = e.get("workingTempMin") or 0
            wt_max = e.get("workingTempMax")
            valid = _valid_fluid_heat_fuels(e.get("fuels") or [], goods_dict, max_temp=wt_max)
            if not valid:
                continue
            key = ("FluidHeat-reactor", valid, wt_min, wt_max)
        elif (etype == "FluidHeat" and (e.get("fuelConsumptionLimit") or 0.0) > 0.0):
            # Generator entities (gas turbines, steam turbines): consume fluid via fuelConsumptionLimit.
            # effectivity and workingTempMax both vary per tier, so include them in the key.
            effectivity = e.get("effectivity", 1.0)
            max_temp = e.get("workingTempMax")
            valid = _valid_fluid_heat_fuels(e.get("fuels") or [], goods_dict, max_temp=max_temp)
            if not valid:
                continue
            key = ("FluidHeat-generator", effectivity, valid)
        else:
            continue
        if key not in groups:
            groups[key] = f"{_FUEL_GROUP_PREFIX}{idx}"
            idx += 1
    return groups


def _make_fuel_conversion_variants(fuel_groups, goods_dict, producible_goods=None):
    """One conversion Variant per (fuel_group, fuel_item).

    inputs:  {fuel_item: 1.0}
    outputs: {fuel_group_good: energy_MJ [, fuelResult: 1.0]}
    obj:     ITEM/FLUID_LOGISTICS_COST  (logistics of 1 fuel unit; fuel_group is virtual)

    SolidFuel/FluidFuel groups: energy_MJ = fuelValue         (fuelValue exported in MJ)
    FluidHeat-generator groups: energy_MJ = heatValue        (heatValue exported in MJ)
    FluidHeat-reactor groups:   energy_MJ = min(heatValue, (min(temp,wtMax)-wtMin)*heatCapacity)
                                — capped at the reactor's usable temperature window, matching YAFC
                                (a fuel hotter than wtMax wastes the excess; only puo2 hits this).

    fuelResult (coal→ash, used-simik, etc.) is modelled so the LP handles coupled
    byproduct chains without per-fuel recipe variants.

    If producible_goods is given, only fuels in that set get conversion variants.
    """
    result = []
    for key, group_name in fuel_groups.items():
        etype = key[0]
        # Locate the fuel frozenset and (reactors only) the working-temperature window.
        wt_min = wt_max = None
        if etype == "FluidHeat-reactor":
            _, fuels_set, wt_min, wt_max = key
        else:
            fuels_set = key[-1]   # (etype, valid) or ("FluidHeat-generator", effectivity, valid)
        group_idx = group_name[len(_FUEL_GROUP_PREFIX):]
        use_heat_value = etype.startswith("FluidHeat-")
        for fname in sorted(fuels_set):
            if producible_goods is not None and fname not in producible_goods:
                continue
            fg = goods_dict.get(fname)
            if not fg:
                continue
            if use_heat_value:
                fv_mj = fg.get("heatValue") or 0.0  # already in MJ/unit
                # A reactor fuel hotter than the reactor's workingTempMax wastes the excess (YAFC
                # caps the temperature): usable = (min(temp,wtMax)-wtMin)*heatCapacity ≤ heatValue.
                # In practice only puo2 is over-temp (its temperature is a field, not an @T suffix,
                # so it escapes the _valid_fluid_heat_fuels @T filter); @T fuels are already in-range.
                if etype == "FluidHeat-reactor" and wt_max is not None:
                    heat_cap = fg.get("heatCapacity") or 0.0
                    temp = fg.get("temperature") or 0
                    if heat_cap > 0.0:
                        fv_mj = min(fv_mj, max(0.0, (min(temp, wt_max) - wt_min) * heat_cap))
            else:
                fv_mj = fg.get("fuelValue") or 0.0  # MJ/unit
            if fv_mj <= 0.0:
                continue
            out = {group_name: fv_mj}
            fr = fg.get("fuelResult")
            if fr:
                out[fr] = 1.0
            suffix = f" + {fr}" if fr else ""
            is_fluid_fuel = bool(fg.get("heatCapacity"))
            fuel_logistics = FLUID_LOGISTICS_COST if is_fluid_fuel else ITEM_LOGISTICS_COST
            result.append(Variant(
                var_id=f"_fuel_conv_{group_idx}|{fname}",
                inputs={fname: 1.0},
                outputs=out,
                obj=fuel_logistics * 1.0,
                desc=f"Burn {fname} → {fv_mj:.3g} MJ ({group_name}){suffix}",
                et=1.0,
                cost_logistics=fuel_logistics * 1.0,
                cost_item=0.0 if is_fluid_fuel else fuel_logistics * 1.0,
                cost_fluid=fuel_logistics * 1.0 if is_fluid_fuel else 0.0,
            ))
    return result


def make_recipe_variant(recipe, crafter, prod_mod, k_beacons, beacon_family,
                        speed_mod, specials, is_mining, tech_prod, goods_dict=None,
                        preferred_fuel=None, fuel_groups=None,
                        eff_mod=None, turd_bonus=(0.0, 0.0, 0.0)):
    """
    Build one Variant for (recipe, crafter, prod_mod, k_beacons beacon family).
    k_beacons=0 with prod_mod=None → base variant.

    turd_bonus = (speed, productivity, consumption): per-crafter contribution of
    the hidden TURD beacon's module (after per-tier farm scaling, see
    apply_turd_selections).  Defaults to no bonus.
    """
    if crafter["baseCraftingSpeed"] <= 0:
        return None

    recipe_name = recipe["name"]
    n_slots     = crafter["moduleSlots"]
    base_speed  = (crafter.get("baseEffect") or {}).get("speed", 0.0)
    base_prod   = (crafter.get("baseEffect") or {}).get("productivity", 0.0)
    c_tiles     = crafter["width"] * crafter["height"]
    turd_speed, turd_prod, turd_cons = turd_bonus

    # Module effects
    prod_bonus = 0.0
    mod_speed  = 0.0
    if prod_mod and n_slots > 0:
        prod_bonus = n_slots * prod_mod["baseProductivity"]
        mod_speed  = n_slots * prod_mod["baseSpeed"]

    mod_speed  += turd_speed
    prod_bonus += tech_prod.get(recipe_name, 0.0) + base_prod + turd_prod
    max_p = recipe.get("maximumProductivity")
    if max_p is not None:
        prod_bonus = min(prod_bonus, max_p)

    # Beacon effects — amortise cost of each beacon over the buildings it covers
    bset               = diagonal_beacons(k_beacons, beacon_family)
    beacon_speed       = 0.0
    beacon_consumption = 0.0
    amort_beacon_tiles = 0.0
    amort_beacon_mods  = 0.0
    amort_beacon_elec  = 0.0   # MW per machine (beacon basePower / bpb)

    for _, b in bset:
        b_bpb   = bpb(crafter["width"], crafter["height"], b)
        b_slots = b["moduleSlots"]
        b_eff   = b["baseBeaconEfficiency"]
        if speed_mod:
            beacon_speed       += b_eff * b_slots * speed_mod["baseSpeed"]
            beacon_consumption += b_eff * b_slots * speed_mod.get("baseConsumption", 0.0)
        amort_beacon_tiles += (b["width"] * b["height"]) / b_bpb
        amort_beacon_mods  += b_slots / b_bpb
        amort_beacon_elec  += b.get("basePower", 0.0) / b_bpb

    # Note: no profile multiplier — in Pyanodon's AM/FM system each tier is a
    # distinct beacon type, so each machine receives one of each and profile[0]=1.0
    # applies independently to every beacon.

    total_speed = mod_speed + beacon_speed
    et = _eff_time(recipe["time"], crafter["baseCraftingSpeed"], total_speed, base_speed)

    # Build inputs / outputs per run
    inputs, outputs = {}, {}
    item_flow = fluid_flow = 0.0
    for ing in recipe.get("ingredients", []):
        g, a = ing["goods"], ing["amount"]
        if a > 0:
            # Multi-temperature fluid ingredients consume an acceptance POOL (fed only by the
            # produced variants they actually accept), not the bare minimum-temperature variant
            # — so a hotter produced variant can't satisfy a maximum_temperature-capped consumer.
            spec = _fluid_pool_spec(ing)
            lp_good = spec[0] if spec else g
            inputs[lp_good] = inputs.get(lp_good, 0.0) + a
            if g not in specials and not g.startswith(_FUEL_GROUP_PREFIX):
                if ing.get("goodsType") == "Fluid":
                    fluid_flow += a
                else:
                    item_flow += a

    # Energy information — extracted early because power_scale needs it for FluidHeat generators
    energy_info = crafter.get("energy") or {}
    energy_type = energy_info.get("type", "")
    base_power  = crafter.get("basePower") or 0.0
    fuels       = energy_info.get("fuels") or []
    fuel_limit  = energy_info.get("fuelConsumptionLimit") or 0.0
    effectivity = energy_info.get("effectivity") or 1.0

    # Pre-resolve generator fuel group — needed for both power_scale and energy inputs.
    # When a fuel group exists, heatValue is absorbed into fuel conversion variants so the
    # recipe variant is fuel-agnostic and no per-temperature CG is required.
    gen_fuel_group = None
    if energy_type == "FluidHeat" and fuel_limit > 0.0 and fuel_groups and goods_dict:
        _gen_max_temp = energy_info.get("workingTempMax")
        _gen_valid = _valid_fluid_heat_fuels(fuels, goods_dict, max_temp=_gen_max_temp)
        gen_fuel_group = fuel_groups.get(("FluidHeat-generator", effectivity, _gen_valid))

    # scaleProductionWithPower: generator mechanic output scales with power.
    # - Void/EEI generators: baseCraftingSpeed encodes power; output is correct via et
    # - SolidFuel/burner generators: basePower is the electrical output in MW
    # - FluidHeat generators: when using fuel groups, power_scale = fuelLimit × effectivity
    #   (heatValue absorbed into fuel conv variants); otherwise fall back to preferred_fuel heatValue.
    # Reactor neighbor bonus: each adjacent reactor of the same type adds reactorNeighborBonus
    # to the heat-output multiplier (Factorio mechanic).  Reference layout = 2-wide infinite
    # strip, asymptotic 3 neighbors per reactor; see REACTOR_NEIGHBORS.  Fuel input is
    # unaffected — only the heat output scales up.  nb=0 reactors get multiplier 1.0.
    is_reactor = crafter.get("factorioType") == "reactor"
    neighbor_mult = 1.0
    if is_reactor:
        nb = crafter.get("reactorNeighborBonus") or 0.0
        if nb > 0.0:
            neighbor_mult = 1.0 + nb * REACTOR_NEIGHBORS

    power_scale = 1.0
    if "scaleProductionWithPower" in recipe.get("flags", []):
        if base_power > 0.0:
            # YAFC sets baseCraftingSpeed = basePower for reactor entities (see
            # FactorioDataDeserializer_Entity.cs:529), so the crafter speed already
            # encodes the MW output rate via et = time/speed.  Multiplying by
            # basePower again would double-count (py-burner @ 2.5 MW exporting 6.25
            # heat/s instead of 2.5).  Generators don't have this quirk —
            # baseCraftingSpeed defaults to 1 — so they need the basePower factor.
            if is_reactor:
                power_scale = neighbor_mult
            else:
                power_scale = base_power * neighbor_mult
        elif energy_type == "FluidHeat" and fuel_limit > 0.0 and goods_dict:
            if gen_fuel_group:
                # Fuel group: 1 unit = 1 MJ; electricity = fuelLimit MJ/s × effectivity.
                power_scale = fuel_limit * effectivity
            else:
                # Fallback: per-fuel variant (CG path, kept for crafters without a group).
                pf_fg = goods_dict.get(preferred_fuel) if preferred_fuel and preferred_fuel in fuels else None
                pf_hv = (pf_fg.get("heatValue") or 0.0) if pf_fg else 0.0
                if pf_hv > 0.0:
                    power_scale = fuel_limit * pf_hv * effectivity
                else:
                    wt_max = energy_info.get("workingTempMax") or 0
                    for fname in fuels:
                        fg = goods_dict.get(fname)
                        if fg and (fg.get("temperature") or 0) == wt_max:
                            heat_val = fg.get("heatValue") or 0.0
                            if heat_val > 0.0:
                                power_scale = fuel_limit * heat_val * effectivity
                            break

    for prod in recipe.get("products", []):
        g         = prod["goods"]
        base_amt  = prod["amount"] * power_scale
        prod_frac = prod.get("productivityAmount", 0.0) * power_scale
        a = base_amt + prod_bonus * prod_frac
        if a > 0:
            outputs[g] = outputs.get(g, 0.0) + a
            if g not in specials and not g.startswith(_FUEL_GROUP_PREFIX):
                if prod.get("goodsType") == "Fluid":
                    fluid_flow += a
                else:
                    item_flow += a

    # Energy consumption and fuel inputs
    fuel_used = None       # set in SolidFuel/FluidFuel/FluidHeat branches; used for var_id tagging
    eff_slots_used = 0     # module slots occupied by efficiency modules (added to objective)
    if energy_type == "Electric" and base_power > 0.0 and crafter["name"] not in _SOLAR_HEAT_CRAFTERS:
        # Add electricity consumption, adjusted for module/beacon/TURD effects
        mod_consumption = n_slots * prod_mod["baseConsumption"] if prod_mod and n_slots > 0 else 0.0
        effective_power = base_power * max(0.2, 1.0 + mod_consumption + beacon_consumption + turd_cons)
        if "electricity" in specials:
            inputs["electricity"] = inputs.get("electricity", 0.0) + et * effective_power

    # Drain: constant electric load (MW) the entity pulls whenever it exists.  Independent
    # of recipe state, modules, and beacons (Factorio internal -- drain is applied on top of
    # active usage and ignored by all effect modifiers).  Default in Factorio is basePower/30
    # but explicit drain= settings (e.g. dig-site's 400 kW with 1 W usage) make it dominant
    # for some entities.  Always added when energy is Electric and electricity is in specials.
    drain = energy_info.get("drain") or 0.0
    drain_mj = et * drain
    if drain_mj > 0 and energy_type == "Electric" \
       and "electricity" in specials and crafter["name"] not in _SOLAR_HEAT_CRAFTERS:
        inputs["electricity"] = inputs.get("electricity", 0.0) + drain_mj

    # Beacon electricity: each beacon draws basePower MW constantly, amortised over bpb machines.
    if amort_beacon_elec > 0.0 and "electricity" in specials:
        inputs["electricity"] = inputs.get("electricity", 0.0) + et * amort_beacon_elec

    if energy_type == "Heat" and base_power > 0.0:
        # Heat-pipe consumers (heat-exchanger, electric-furnace, advanced-foundry,
        # simik-den, cracker, heavy-oil-refinery, …).  Each heat unit is 1 MJ.
        # Two export shapes are possible for the heat good:
        #   • temperature-tagged: heat@500, heat@1000, … (one special per reactor
        #     max_temperature); consumers list the compatible temperatures in
        #     energy.fuels.  Charge the lowest compatible heat@T so the LP can
        #     downgrade from any higher producer for free (1:1 temp-conv variants).
        #   • single untagged power-good 'heat' (current export): the heat-exchanger
        #     crafter lists fuels==['heat'] and 'heat' is an isPower special, with the
        #     temperature compatibility carried by workingTempMin/Max instead of the
        #     good name.  This branch was previously skipped because 'heat' fails
        #     startswith('heat@'), so every Heat-energy crafter ran with FREE heat and
        #     reactor heat became an unconsumed pure byproduct — fixed by matching it.
        if fuels:
            tagged = [f for f in fuels if f.startswith("heat@") and f in specials]
            if tagged:
                heat_fuel = min(tagged, key=lambda f: int(f.split("@")[1]))
            elif "heat" in fuels and "heat" in specials:
                heat_fuel = "heat"
            else:
                heat_fuel = None
            if heat_fuel:
                # Apply the module/beacon/TURD energy-consumption multiplier, exactly like the
                # FluidHeat-reactor branch below (heat-energy is the same basePower-based draw).
                # Without it, a heat crafter carrying consumption-increasing modules/beacons was
                # charged only base_power — e.g. zogna-bacteria on incubator-mk03 (basePower 9)
                # with 3x productivity-module-3 + an AM5-FM5 beacon of speed-module-3 really draws
                # ~199 MJ/s (x22 = 1 + 3*2.0 prod + 5*2*1.5 beacon), not 9.  Charging the base
                # rate under-provisioned heat, so the plan would be heat-starved in-game.
                if prod_mod is None and eff_mod is not None and n_slots > 0:
                    eff_per_slot = abs(eff_mod.get("baseConsumption", 0.0))
                    eff_slots_used = min(n_slots, math.ceil((1.0 - MIN_ENERGY_CONSUMPTION) / eff_per_slot)) if eff_per_slot > 0 else n_slots
                    reduction = eff_slots_used * eff_per_slot
                    eff_factor = max(MIN_ENERGY_CONSUMPTION, 1.0 - reduction)
                else:
                    mod_consumption = n_slots * prod_mod["baseConsumption"] if prod_mod and n_slots > 0 else 0.0
                    eff_factor = max(MIN_ENERGY_CONSUMPTION, 1.0 + mod_consumption + beacon_consumption + turd_cons)
                inputs[heat_fuel] = inputs.get(heat_fuel, 0.0) + et * base_power * eff_factor

    elif energy_type in ("SolidFuel", "FluidFuel") and base_power > 0.0 and fuels:
        # Energy is consumed as an artificial fuel-group good (1 MJ units).
        # Conversion variants (fuel -> fuel_group_N) are generated separately and handle
        # fuelResult byproducts. The LP freely mixes fuels within each group.
        fuel_mw = base_power / effectivity
        # When prod_mod is None (base variant), fill only as many module slots with efficiency
        # modules as needed to reach the 20% energy floor -- no point filling extra slots beyond
        # what floor-clamping already achieves.
        # When prod_mod is set (prod variant), slots are filled with prod modules instead.
        # Beacons only appear alongside prod modules (see _make_crafter_variants), so there
        # is no conflict between efficiency modules and beacon speed-module energy penalties.
        if prod_mod is None and eff_mod is not None and n_slots > 0:
            eff_per_slot = abs(eff_mod.get("baseConsumption", 0.0))
            eff_slots_used = min(n_slots, math.ceil((1.0 - MIN_ENERGY_CONSUMPTION) / eff_per_slot)) if eff_per_slot > 0 else n_slots
            reduction = eff_slots_used * eff_per_slot
            eff_factor = max(MIN_ENERGY_CONSUMPTION, 1.0 - reduction)
        else:
            mod_consumption = n_slots * prod_mod["baseConsumption"] if prod_mod and n_slots > 0 else 0.0
            eff_factor = max(MIN_ENERGY_CONSUMPTION, 1.0 + mod_consumption + beacon_consumption + turd_cons)
        energy_mj_per_run = et * fuel_mw * eff_factor
        group_name = None
        if fuel_groups and goods_dict:
            valid = _valid_solid_fuels(fuels, energy_type, goods_dict)
            group_name = fuel_groups.get((energy_type, valid))
        if group_name:
            inputs[group_name] = inputs.get(group_name, 0.0) + energy_mj_per_run

    elif energy_type == "FluidHeat" and fuel_limit > 0.0 and fuels:
        # A fuelConsumptionLimit alone does NOT make a machine a generator.  YAFC burns the full
        # fuelConsumptionLimit ONLY for scaleProductionWithPower recipes (true generators — gas/
        # steam turbines' generator.electricity); for any other recipe on a FluidHeat machine it
        # charges the machine's ACTUAL power (basePower), treating fuelConsumptionLimit as only an
        # upper cap (YAFC RecipeParameters.CalculateParameters, lines 104 vs 118-122).  So an
        # assembling-machine that merely uses a FluidHeat energy source (e.g. neutron-absorber-mkNN,
        # basePower≈0) burns ~0 fuel, NOT the max rate.  Charging the max rate here over-burned the
        # fuel (boric-acid ~200/machine/s vs ~0), which forced the LP to OVERPRODUCE boric-acid to
        # feed phantom energy demand that has no in-game counterpart.  Mirror YAFC: gate on the flag.
        if "scaleProductionWithPower" in recipe.get("flags", []):
            # True generator: burn at fuelConsumptionLimit (power_scale set the matching output).
            if gen_fuel_group:
                # Fuel group path: consume fuelLimit units of the group (1 unit = 1 MJ thermal).
                # power_scale was set to fuelLimit x effectivity above; heatValue is in fuel_conv variants.
                inputs[gen_fuel_group] = inputs.get(gen_fuel_group, 0.0) + et * fuel_limit
            else:
                # Fallback per-fuel path (used when no fuel group is available).
                if preferred_fuel and preferred_fuel in fuels and goods_dict:
                    pf_fg = goods_dict.get(preferred_fuel)
                    pf_hv = (pf_fg.get("heatValue") or 0.0) if pf_fg else 0.0
                    fname = preferred_fuel if pf_hv > 0.0 else None
                else:
                    fname = None
                if fname is None:
                    wt_max = energy_info.get("workingTempMax") or 0
                    fname = next(
                        (f for f in fuels if goods_dict and (goods_dict.get(f) or {}).get("temperature") == wt_max),
                        fuels[0],
                    )
                inputs[fname] = inputs.get(fname, 0.0) + et * fuel_limit
                fuel_used = fname   # enables var_id tagging for per-temperature variants
        elif base_power > 0.0 and gen_fuel_group:
            # Non-generator FluidHeat crafter (neutron-absorber-mkNN): charge ACTUAL power
            # (basePower MW = MJ/s) / effectivity, like the SolidFuel/reactor branches — NOT the
            # max fuelConsumptionLimit.  The fuel group's heatValue conversions turn the MJ charge
            # into the real fuel amount; with basePower≈0 this is ~0 fuel, so the fuel good balances.
            mod_consumption = n_slots * prod_mod["baseConsumption"] if prod_mod and n_slots > 0 else 0.0
            eff_factor = max(MIN_ENERGY_CONSUMPTION, 1.0 + mod_consumption + beacon_consumption + turd_cons)
            inputs[gen_fuel_group] = inputs.get(gen_fuel_group, 0.0) + et * (base_power / effectivity) * eff_factor

    elif energy_type == "FluidHeat" and not fuel_limit and base_power > 0.0 and fuels:
        # Reactor type (nuclear-reactor, mox-reactor): basePower is the heat consumption
        # rate in MW (YAFC quirk — reactor entities export MW, not W, for basePower).
        # 1 unit of fuel_group = 1 MJ; energy per run = et × basePower (MW = MJ/s).
        # Same efficiency-module treatment as SolidFuel crafters.
        if prod_mod is None and eff_mod is not None and n_slots > 0:
            eff_per_slot = abs(eff_mod.get("baseConsumption", 0.0))
            eff_slots_used = min(n_slots, math.ceil((1.0 - MIN_ENERGY_CONSUMPTION) / eff_per_slot)) if eff_per_slot > 0 else n_slots
            reduction = eff_slots_used * eff_per_slot
            eff_factor = max(MIN_ENERGY_CONSUMPTION, 1.0 - reduction)
        else:
            mod_consumption = n_slots * prod_mod["baseConsumption"] if prod_mod and n_slots > 0 else 0.0
            eff_factor = max(MIN_ENERGY_CONSUMPTION, 1.0 + mod_consumption + beacon_consumption + turd_cons)
        energy_mj_per_run = et * base_power * eff_factor   # basePower in MW = MJ/s
        group_name = None
        if fuel_groups and goods_dict:
            wt_min = energy_info.get("workingTempMin") or 0
            wt_max = energy_info.get("workingTempMax")
            valid = _valid_fluid_heat_fuels(fuels, goods_dict, max_temp=wt_max)
            group_name = fuel_groups.get(("FluidHeat-reactor", valid, wt_min, wt_max))
        if group_name:
            inputs[group_name] = inputs.get(group_name, 0.0) + energy_mj_per_run

    # Heat flow: sum of all heat inputs and outputs (from energy section + any recipe heat).
    # Heat power-goods are keyed by temperature (heat@500, heat@1000, …) in the current
    # export — and as a bare 'heat' in others — so match BOTH shapes (same as the heat
    # consumer branch above).  Matching only the literal 'heat' silently zeroed cost_heat
    # for every machine, since no good is named exactly 'heat' under the tagged export.
    _is_heat = lambda g: g == "heat" or g.startswith("heat@")
    heat_flow = (sum(a for g, a in inputs.items()  if _is_heat(g))
               + sum(a for g, a in outputs.items() if _is_heat(g)))

    logistics = item_flow * ITEM_LOGISTICS_COST + fluid_flow * FLUID_LOGISTICS_COST + heat_flow * HEAT_LOGISTICS_COST
    n_ports   = (sum(1 for ing  in recipe.get("ingredients", []) if not ing["goods"].startswith(_FUEL_GROUP_PREFIX))
               + sum(1 for prod in recipe.get("products",    []) if not prod["goods"].startswith(_FUEL_GROUP_PREFIX)))

    # Spoilage recipes (crafter "spoilage", c_tiles==0) don't run in a building — items
    # sit in a storage container and spoil in place.  YAFC models this as a fraction of
    # one container's footprint and inserter ports per item-second held; cost scales as
    # et / (stackSize · slotsPerTile), so big stacks and dense containers are cheap.
    # Standard size/port formulas would give zero (c_tiles=0) or pu-241-blows-up (et=4.5e8).
    is_spoilage = (crafter["name"] == "spoilage" and recipe_name.startswith("spoil.")
                   and len(recipe.get("ingredients", [])) == 1)
    if is_spoilage:
        spoiled = recipe["ingredients"][0]["goods"]
        stack = (goods_dict or {}).get(spoiled, {}).get("stackSize") or 1
        # tiles per item-second held = 1 / (stackSize · slotsPerTile)
        # ports per item-second held = container_ports / (stackSize · inventorySize)
        c_tiles_eff = 1.0 / (stack * SPOILAGE_CONTAINER_SLOTS_PER_TILE)
        n_ports_eff = SPOILAGE_CONTAINER_PORTS / (stack * SPOILAGE_CONTAINER_INVENTORY_SIZE)
    else:
        c_tiles_eff = c_tiles
        n_ports_eff = n_ports
    size      = (c_tiles_eff + amort_beacon_tiles) * et * SIZE_COST
    port      = n_ports_eff * et * PORT_COST
    used_slots = n_slots if prod_mod else 0
    mods      = (used_slots + eff_slots_used + amort_beacon_mods) * et * MODULE_COST
    if is_mining:
        # *-farming-fluid mining recipes extract from the mega-farm (script-driven infinite
        # source), not from finite map deposits — treat them like pumping water (zero raw cost).
        has_farming_fluid = any(
            (ing.get("goods") or "").endswith("-farming-fluid")
            for ing in recipe.get("ingredients", [])
        )
        if has_farming_fluid:
            raw = 0.0
        else:
            # Raw cost is based on BASE product output (before productivity bonus) because
            # mining productivity extracts more ore per map tile — the map tile cost per
            # unit of ore decreases as productivity rises.
            #
            # Nexelit-from-* recipes: creature_bonus multiplies nexelit-ore output but does NOT
            # increase deposit consumption (ore_removed = food_value × n_creatures regardless of
            # tier).  Recover deposit consumption as nexelit_out / creature_bonus so raw cost is
            # the same for all creature tiers within the same food type but scales with food value.
            if recipe_name.startswith("nexelit-from-"):
                ing_goods = {ing["goods"] for ing in recipe.get("ingredients", [])}
                prod_goods = {p["goods"] for p in recipe.get("products", [])}
                creature = next((g for g in ing_goods & prod_goods if g != "nexelit-ore"), None)
                creature_bonus = _NEXELIT_CREATURE_BONUS.get(creature, 1) if creature is not None else 1
                nexelit_out = sum(
                    p["amount"] for p in recipe.get("products", []) if p["goods"] == "nexelit-ore"
                )
                base_raw_output = (nexelit_out / creature_bonus) * power_scale or 1e-10
            else:
                base_raw_output = sum(
                    prod["amount"] * power_scale
                    for prod in recipe.get("products", [])
                    if prod.get("amount", 0) > 0
                ) or 1e-10
            map_gen_density = recipe.get("sourceMapGenDensity")
            if map_gen_density is not None and map_gen_density > 0:
                density_per_unit = map_gen_density / base_raw_output
                if density_per_unit < MINING_DENSITY_THRESHOLD:
                    extra = math.log(MINING_DENSITY_THRESHOLD / density_per_unit)
                    mining_penalty = 1.0 + min(extra, MINING_MAX_RARITY_PENALTY)
                else:
                    mining_penalty = 1.0
            else:
                mining_penalty = 1.0
            raw = RAW_RESOURCE_COST * base_raw_output * mining_penalty
    else:
        raw = 0.0
    obj       = logistics + size + mods + raw + port

    # Label — encode non-default fuel in crafter segment so var_ids stay unique
    # across column-generation rounds.  preferred_fuel=None means "use default",
    # so only tag when an explicit alternative was requested and actually used.
    crafter_tag = crafter["name"]
    if preferred_fuel and fuel_used == preferred_fuel:
        crafter_tag = f"{crafter['name']}~{preferred_fuel}"
    parts = [crafter_tag]
    if prod_mod:
        parts.append(f"{n_slots}x{prod_mod['name']}")
    if eff_slots_used > 0 and eff_mod:
        parts.append(f"{eff_slots_used}x{eff_mod['name']}")
    if bset:
        # All beacons in bset come from the same family, so any one's width identifies it.
        fam = "D" if bset[0][1]["width"] == 3 else "R"   # D=diet, R=regular
        parts.append(f"{k_beacons}{fam}beacons")
    var_id = f"{recipe_name}|{'|'.join(parts)}"
    desc   = f"{recipe.get('locName', recipe_name)} [{', '.join(parts)}]"

    # Structured build loadout for the YAFC project exporter (see Variant.build).
    # Captured here where the resolved module/beacon/fuel objects are still in scope —
    # var_id is a lossy label (it omits beacon entity identities and beacon-module type).
    build_modules = []
    if prod_mod and n_slots > 0:
        build_modules.append({"name": prod_mod["name"], "count": n_slots})
    if eff_mod and eff_slots_used > 0:
        build_modules.append({"name": eff_mod["name"], "count": eff_slots_used})
    build_beacons = None
    if bset and speed_mod:
        # bset = [((AM, FM), beacon_dict), ...] — one physical beacon per tier, so the
        # beacon count is len(bset) (== k_beacons).  YAFC supports only one beacon TYPE
        # per row, so the exporter collapses `entities` to a single representative.
        build_beacons = {
            "count":    len(bset),
            "module":   speed_mod["name"],
            "entities": [b["name"] for _, b in bset],
            # Total speed bonus from ALL beacons combined.  YAFC can't represent the PyAnodons
            # AM/FM mix (distinct beacon types each at profile[0]=1 vs YAFC's one-type diminishing
            # profile), so the importer matches THIS total speed with one beacon type + a module
            # count, keeping per-machine throughput (and balance, under fixedBuildings) correct.
            "speed_bonus": beacon_speed,
        }
    build = {
        "crafter":  crafter["name"],
        "modules":  build_modules,
        "beacons":  build_beacons,
        # Only a *pinned* fuel is recorded; None means "let YAFC pick a default fuel".
        "fuel":     (fuel_used if (preferred_fuel and fuel_used == preferred_fuel) else None),
    }

    return Variant(var_id=var_id, inputs=inputs, outputs=outputs, obj=obj, desc=desc,
                   et=et,
                   recipe_name=recipe_name, crafter_name=crafter["name"],
                   cost_logistics=logistics,
                   cost_item=item_flow * ITEM_LOGISTICS_COST,
                   cost_fluid=fluid_flow * FLUID_LOGISTICS_COST,
                   cost_heat=heat_flow * HEAT_LOGISTICS_COST,
                   cost_size=size, cost_mods=mods, cost_port=port, cost_raw=raw,
                   build=build)


def _load_lab_frontier(path):
    """Load the buildable vatbrain/lab layout frontier (vatbrain_cpsat output).

    Uses the FINITE (actual buildable) vatbrains/lab and tiles/lab — which include
    the edge vatbrain-border overhead a real finite build needs to keep effects/lab
    constant — falling back to the infinite-tiling values for older exports."""
    import json
    with open(path) as f:
        d = json.load(f)
    return [{"effects_per_lab": float(p["effects_per_lab"]),
             "vatbrains_per_lab": float(p.get("vatbrains_per_lab_finite",
                                              p["vatbrains_per_lab"])),
             "tiles_per_lab": float(p.get("tiles_per_lab_finite",
                                          p["tiles_per_lab"]))}
            for p in d["frontier"]]


def _ensure_lab_frontier():
    """Resolve the lab-layout frontier once (DEFAULT ON).  Loads `_LAB_FRONTIER`
    from `LAB_FRONTIER_PATH` (the single source of truth) on first call; set the
    path to None to disable (legacy density), or assign `_LAB_FRONTIER` directly
    to override.  A missing file falls back to legacy.  Idempotent."""
    global _LAB_FRONTIER, _LAB_FRONTIER_READY
    if _LAB_FRONTIER_READY or _LAB_FRONTIER is not None:
        return
    _LAB_FRONTIER_READY = True
    if not LAB_FRONTIER_PATH:
        return
    try:
        _LAB_FRONTIER = _load_lab_frontier(LAB_FRONTIER_PATH)
        if VERBOSE:
            print(f"[lab-frontier] {len(_LAB_FRONTIER)} layouts from {LAB_FRONTIER_PATH}")
    except FileNotFoundError:
        if VERBOSE:
            print(f"[lab-frontier] {LAB_FRONTIER_PATH} not found -> legacy lab density")


def _make_lab_frontier_variants(lab_weights, accessible_recipes, lab_tiles,
                                cart_rate_per_vb, lab_speed_bonus, lab_et_base):
    """Aggregated lab variants over the buildable layout frontier (P5).

    Numerically-stable factoring (vs one fat column per layout that repeats the
    full pack mix): ONE aggregation recipe pools the shared science packs into a
    `_lab_science` bundle, then a thin (frontier-point × cartridge-tier) family
    trades `_lab_science` vs cartridges for research -- a 2-parameter
    (productivity, cartridge-intensity) cone, not a pencil of near-parallel
    columns.  Total cost is identical to the disaggregated form: the pack
    logistics rides the aggregation recipe (charged per `_lab_science` consumed,
    i.e. 1/productivity per research), and each layout carries only its cartridge
    logistics + its frontier footprint.  `_lab_science` is a synthetic net=0
    intermediate (the leading `_` gives it the strict-balance handling)."""
    variants = []
    pack_io = sum(lab_weights.values())

    # Accessible cartridge tiers = whether vat-brains are researched yet.  Below
    # that milestone (no brain-food recipe accessible) emit ONLY the plain base
    # lab (packs -> research, no vat-brains, no _lab_science aggregation hop).
    tiers = [t for t in range(1, 5) if f"brain-food-0{t}" in accessible_recipes]
    if not tiers:
        base_size = lab_tiles * lab_et_base
        variants.append(Variant(
            var_id       = "lab|base",
            inputs       = dict(lab_weights),
            outputs      = {RESEARCH_GOOD: 1},
            obj          = pack_io * ITEM_LOGISTICS_COST + base_size * SIZE_COST,
            desc         = f"Lab (no vat-brains, +{100*lab_speed_bonus:.0f}% lab speed)",
            et           = lab_et_base,
            cost_logistics = pack_io * ITEM_LOGISTICS_COST,
            cost_item      = pack_io * ITEM_LOGISTICS_COST,
            cost_size      = base_size * SIZE_COST,
        ))
        return variants

    # (1) pack bundle -> _lab_science  (carries pack logistics; no footprint)
    variants.append(Variant(
        var_id       = "lab|science",
        inputs       = dict(lab_weights),
        outputs      = {LAB_SCIENCE_GOOD: 1.0},
        obj          = pack_io * ITEM_LOGISTICS_COST,
        desc         = f"Science bundle ({len(lab_weights)} packs) -> {LAB_SCIENCE_GOOD}",
        et           = 1.0,
        cost_logistics = pack_io * ITEM_LOGISTICS_COST,
        cost_item      = pack_io * ITEM_LOGISTICS_COST,
    ))

    # (2) base lab: _lab_science -> research  (no vatbrains, productivity = 1)
    base_size = lab_tiles * lab_et_base
    variants.append(Variant(
        var_id       = "lab|base",
        inputs       = {LAB_SCIENCE_GOOD: 1.0},
        outputs      = {RESEARCH_GOOD: 1},
        obj          = base_size * SIZE_COST,
        desc         = f"Lab (no vat-brains, +{100*lab_speed_bonus:.0f}% lab speed)",
        et           = lab_et_base,
        cost_size    = base_size * SIZE_COST,
    ))

    # (3) frontier point × cartridge tier: _lab_science + cartridge -> research.
    # var_id encodes the layout it represents: lab|e{eff/lab}v{vatbrains/lab}t{tier}.
    for pt in _LAB_FRONTIER:
        E, V, tiles = pt["effects_per_lab"], pt["vatbrains_per_lab"], pt["tiles_per_lab"]
        for tier in tiers:
            eff       = 1.0 + E * VATBRAIN_TIER_PROD_BONUS * tier
            lab_et    = lab_et_base / eff
            cart_rate = V * cart_rate_per_vb * lab_et            # cartridges / research
            cartridge = f"brain-cartridge-0{tier}"
            size      = tiles * lab_et                           # tiles·s / research (incl. support)
            cart_io   = cart_rate                                # _lab_science is abstract -> no logistics
            obj       = cart_io * ITEM_LOGISTICS_COST + size * SIZE_COST
            variants.append(Variant(
                var_id       = f"lab|e{E:.1f}v{V:.2f}t{tier}",
                inputs       = {LAB_SCIENCE_GOOD: 1.0 / eff, cartridge: cart_rate},
                outputs      = {RESEARCH_GOOD: 1},
                obj          = obj,
                desc         = (f"Lab + {V:.2f} vat-brain/lab @ {E:.1f} eff/lab "
                                f"(cartridge-{tier}, {eff:.1f}× output, {tiles:.0f} tiles/lab)"),
                et           = lab_et,
                cost_logistics = cart_io * ITEM_LOGISTICS_COST,
                cost_item      = cart_io * ITEM_LOGISTICS_COST,
                cost_size      = size * SIZE_COST,
            ))
    return variants


def make_lab_variants(lab_weights, lab_crafter, accessible_recipes, reachable_techs, specials,
                      mean_time=1.0):
    """
    Generate lab recipe variants for the synthetic 'research' good.

    Variants:
      lab|base      — labs only, no vatbrains.
      lab|t{T}r225  — labs at the reference vatbrain density (VATBRAINS_PER_LAB_RATIO = 2.25)
                       running brain-cartridge-0T.  C(r) = (A+B'r)/(1+kr) is monotone, so
                       the LP either uses the full reference density or none — intermediate
                       ratios are always dominated.

    mean_time: count-weighted average research_unit_energy (seconds/unit at speed 1).
      lab_et_base = mean_time / (baseCraftingSpeed × speed_factor).  This correctly
      scales both lab SIZE_COST and cartridge consumption per research unit.

    Lab speed bonus from reachable research-speed-N techs (vanilla, not exported by
    YAFC) shortens both science-pack-per-research time and cartridge consumption.
    A vatbrain tier-N variant is only emitted if its brain-cartridge-0N recipe is
    accessible under the current technology milestone.
    """
    variants  = []
    lab_tiles = lab_crafter["width"] * lab_crafter["height"]     # 5×5 = 25
    vb_tiles  = 7 * 7                                            # vat-brain is 7×7
    cart_rate_per_vb = 1.0 / VATBRAIN_RECIPE_TIME                # 0.05 /s

    # Lab speed bonus from reachable techs
    lab_speed_bonus = sum(bonus for tech, bonus in LAB_SPEED_TECH_BONUSES.items()
                          if tech in reachable_techs)
    speed_factor = 1.0 + lab_speed_bonus

    # Per-research-unit lab time (without prod) — lab_et = mean_time / (baseCraftingSpeed * speed_factor)
    lab_et_base = mean_time / (lab_crafter["baseCraftingSpeed"] * speed_factor)

    # Frontier mode (P5, default-on): resolve the layout frontier lazily, then use
    # the aggregated `_lab_science` bundle + (layout × tier) family if loaded.
    _ensure_lab_frontier()
    if _LAB_FRONTIER:
        return _make_lab_frontier_variants(
            lab_weights, accessible_recipes, lab_tiles, cart_rate_per_vb,
            lab_speed_bonus, lab_et_base)

    # k=0 base variant (no vatbrains)
    base_inputs = dict(lab_weights)
    base_io     = sum(base_inputs.values())
    base_size   = lab_tiles * lab_et_base
    base_obj    = base_io * ITEM_LOGISTICS_COST + base_size * SIZE_COST
    variants.append(Variant(
        var_id       = "lab|base",
        inputs       = base_inputs,
        outputs      = {RESEARCH_GOOD: 1},
        obj          = base_obj,
        desc         = f"Lab (no vatbrains, +{100*lab_speed_bonus:.0f}% lab speed)",
        et           = lab_et_base,
        cost_logistics = base_io * ITEM_LOGISTICS_COST,
        cost_item      = base_io * ITEM_LOGISTICS_COST,
        cost_size      = base_size * SIZE_COST,
    ))

    # One variant per cartridge tier at the reference vatbrain density.
    # Intermediate ratios are provably dominated: C(r) = (A+B'r)/(1+kr) is monotone,
    # so once vatbrains are worth using at all, the LP always wants the maximum density.
    cart_per_lab_sec = VATBRAINS_PER_LAB_RATIO * cart_rate_per_vb   # 2.25 × 0.05 = 0.1125 /s
    vb_tiles_per_lab = VATBRAINS_PER_LAB_RATIO * vb_tiles           # 2.25 × 49   = 110.25
    for tier in range(1, 5):
        cart_recipe = f"brain-food-0{tier}"
        if cart_recipe not in accessible_recipes:
            continue
        total_prod = VATBRAIN_EFFECTS_PER_LAB * VATBRAIN_TIER_PROD_BONUS * tier   # 4T
        eff = 1.0 + total_prod                                                    # 5, 9, 13, 17

        lab_et_tier = lab_et_base / eff
        sci_inputs = {sp: w / eff for sp, w in lab_weights.items()}
        cart_rate  = cart_per_lab_sec * lab_et_tier                               # cartridges/research
        all_inputs = dict(sci_inputs)
        cartridge  = f"brain-cartridge-0{tier}"
        all_inputs[cartridge] = all_inputs.get(cartridge, 0.0) + cart_rate

        size = (lab_tiles + vb_tiles_per_lab) * lab_et_tier
        io_sum = sum(all_inputs.values())
        obj = io_sum * ITEM_LOGISTICS_COST + size * SIZE_COST

        var_id = f"lab|t{tier}r225"
        desc   = (f"Lab + {VATBRAINS_PER_LAB_RATIO:.2f}× vat-brain (cartridge-{tier}, "
                  f"{VATBRAIN_EFFECTS_PER_LAB}×{int(100*VATBRAIN_TIER_PROD_BONUS*tier)}% prod, "
                  f"{eff:.0f}× output)")
        variants.append(Variant(
            var_id=var_id, inputs=all_inputs,
            outputs={RESEARCH_GOOD: 1}, obj=obj, desc=desc,
            et=lab_et_tier,
            cost_logistics = io_sum * ITEM_LOGISTICS_COST,
            cost_item      = io_sum * ITEM_LOGISTICS_COST,
            cost_size      = size * SIZE_COST,
        ))

    return variants


# ---------------------------------------------------------------------------
# Per-crafter variant helper (used by both initial generation and fuel CG)
# ---------------------------------------------------------------------------

def _make_crafter_variants(recipe, crafter, modules_dict, regular_beacons, diet_beacons,
                            speed_mod, specials, is_mining, tech_prod, goods_dict,
                            preferred_fuel=None, fuel_groups=None,
                            turd_module_effects=None):
    """All module/beacon variants for one recipe × crafter × fuel combination."""
    # pypostprocessing sets allowedModuleCategories on every assembling-machine; creature
    # buildings have only creature-category entries (no standard productivity/speed/etc.).
    _STANDARD_CATS = frozenset(["productivity", "speed", "efficiency", "quality"])
    crafter_cats = crafter.get("allowedModuleCategories")
    creature_restricted = (
        crafter_cats is not None and not _STANDARD_CATS & set(crafter_cats)
    )

    turd_bonus = (turd_module_effects or {}).get(crafter["name"], (0.0, 0.0, 0.0))

    out = []

    if crafter["name"] in NO_EFFECT_MODULE_CRAFTERS:
        # Single base variant — modules/beacons have no in-game effect on this crafter's
        # recipe (script-driven output, see NO_EFFECT_MODULE_CRAFTERS docstring).
        v = make_recipe_variant(recipe, crafter, None, 0, regular_beacons, speed_mod,
                                 specials, is_mining, tech_prod, goods_dict,
                                 preferred_fuel=preferred_fuel, fuel_groups=fuel_groups,
                                 turd_bonus=turd_bonus)
        return [v] if v else []

    if creature_restricted:
        # Crafter restricted to non-standard module categories (creature pens, paddocks,
        # RC, wpu-turd with 'sawblade', bio-printer with 'bioprinting', data-array with
        # 'data-array', etc.).  Skip base/empty variant — these crafters need their
        # specialised module to work in-game.  No beacons (standard beacons only carry
        # standard-category modules).
        #
        # Prefer prod-bearing modules over pure-speed ones: sawblade/biomimetics/booster
        # modules carry both speed and productivity, so picking them via best_prod_module
        # captures both effects.  Fall back to best_speed_module_for_crafter for true
        # pure-creature modules (prod=0 always).
        if crafter.get("moduleSlots", 0) > 0:
            pm = best_prod_module(recipe, crafter, modules_dict)
            chosen = pm or best_speed_module_for_crafter(recipe, crafter, modules_dict)
            if chosen:
                v = make_recipe_variant(recipe, crafter, chosen, 0, regular_beacons, speed_mod,
                                         specials, is_mining, tech_prod, goods_dict,
                                         preferred_fuel=preferred_fuel, fuel_groups=fuel_groups,
                                         turd_bonus=turd_bonus)
                if v:
                    out.append(v)
        return out

    # Beacon eligibility: crafter's allowedModuleCategories must overlap with beacon's.
    def crafter_accepts_beacons():
        if crafter_cats is None:
            return True
        c_cats_set = set(crafter_cats)
        for bfam in (regular_beacons, diet_beacons):
            if not bfam:
                continue
            b = next(iter(bfam.values()))
            b_cats = b.get("allowedModuleCategories")
            if b_cats is None or c_cats_set & set(b_cats):
                return True
        return False

    uses_beacons = crafter.get("usesBeaconEffects", True) and crafter_accepts_beacons()
    # When regular beacons are available, diet beacons are always worse — skip them.
    beacon_families = [regular_beacons] if regular_beacons else [diet_beacons]

    recipe_prod  = "productivity" in recipe.get("allowedEffects", [])
    crafter_prod = "productivity" in crafter.get("allowedEffects", [])
    pm = None
    if recipe_prod and crafter_prod and crafter.get("moduleSlots", 0) > 0:
        pm = best_prod_module(recipe, crafter, modules_dict)

    # Variant selection strategy (both mining and non-mining):
    #
    # When beacons AND prod modules are available, emit ONLY prod+beacons:
    #   - Prod modules increase output per run (free items, more ore).  Beacon speed
    #     compensates the prod module speed penalty, so the machine is at least as fast.
    #   - Effective raw-resource / ingredient cost per output unit falls by prod_bonus.
    #     In PyAnodons shadow prices are O(1000+), so even +10% prod saves ~100× more
    #     than module + beacon costs (O(10) total).  Base is always dominated.
    # When no beacons available, emit ONLY base:
    #   - Prod modules without beacons: speed penalty (−15%/slot) outweighs yield gain
    #     (+10%/slot).  3 slots → 0.55 speed × 1.30 yield = 0.715 net — strictly worse.
    #   - For non-mining, prod-only (no beacons) can still recover cost via ingredient
    #     savings, but the existing comment already flags it as dominated ("5x longer
    #     at 13x consumption").  Consistent with skipping it.
    #
    # Safety: if emit_base is suppressed but all prod+beacon make_recipe_variant calls
    # return None (e.g. zero-output degenerate recipe), fall back to emitting base.

    emit_base = not (pm and uses_beacons)
    n_before = len(out)

    if emit_base:
        eff_mod = best_eff_module(recipe, crafter, modules_dict)
        v = make_recipe_variant(recipe, crafter, None, 0, regular_beacons, speed_mod,
                                 specials, is_mining, tech_prod, goods_dict,
                                 preferred_fuel=preferred_fuel, fuel_groups=fuel_groups,
                                 eff_mod=eff_mod, turd_bonus=turd_bonus)
        if v:
            out.append(v)

    if pm:
        if uses_beacons:
            # Prod-only (no beacons) is uniformly dominated: see comment above.
            for k_b in BEACON_COUNTS_TO_TRY:
                for beacon_fam in beacon_families:
                    if not beacon_fam:
                        continue
                    v = make_recipe_variant(recipe, crafter, pm, k_b, beacon_fam, speed_mod,
                                             specials, is_mining, tech_prod, goods_dict,
                                             preferred_fuel=preferred_fuel,
                                             fuel_groups=fuel_groups,
                                             turd_bonus=turd_bonus)
                    if v:
                        out.append(v)
        elif not is_mining:
            # Non-mining, no beacons: prod-only is the only productivity option; emit it.
            # For mining, prod-only without beacons is counterproductive (net throughput
            # drops) so we skip it — covered by the base-only path above.
            v = make_recipe_variant(recipe, crafter, pm, 0, regular_beacons, speed_mod,
                                     specials, is_mining, tech_prod, goods_dict,
                                     preferred_fuel=preferred_fuel, fuel_groups=fuel_groups,
                                     turd_bonus=turd_bonus)
            if v:
                out.append(v)

    # Safety fallback: if base was suppressed but no prod+beacon variant was generated,
    # emit base to ensure this (recipe × crafter) contributes at least one variant.
    if not emit_base and len(out) == n_before:
        eff_mod = best_eff_module(recipe, crafter, modules_dict)
        v = make_recipe_variant(recipe, crafter, None, 0, regular_beacons, speed_mod,
                                 specials, is_mining, tech_prod, goods_dict,
                                 preferred_fuel=preferred_fuel, fuel_groups=fuel_groups,
                                 eff_mod=eff_mod, turd_bonus=turd_bonus)
        if v:
            out.append(v)

    return out


# ---------------------------------------------------------------------------
# Fluid temperature substitution
# ---------------------------------------------------------------------------

def generate_fluid_temp_conversions(data, accessible_recipes=None, producible_goods=None):
    """
    Temperature handling for thermal fluids and heat power-goods.  Returns synthetic
    zero-cost Variant objects (var_id prefix `temp-conv|`, recognised as a non-buildable
    abstraction by the planner/exporter).

    HEAT power-goods (special.isPower): each heat@T unit is 1 MJ regardless of T (YAFC
    normalizes via Special.fuelValue=1; see FactorioDataDeserializer_Context.cs:55), and heat
    is an entity ENERGY source — not a recipe ingredient and carrying no maximum_temperature —
    so a hotter unit substitutes 1:1 for a cooler one.  Modelled (unchanged) as a high->low
    downgrade CHAIN heat@T_i+1 -> heat@T_i.  Chain (not all-to-all) avoids the near-parallel
    columns that corrupted the LU and triggered ABNORMAL; any T_high->T_low is a composition.

    THERMAL FLUIDS: a recipe ingredient accepts a temperature RANGE [temperatureMin,
    temperatureMax]; YAFC exports the exact set of produced variants satisfying it as
    ingredient.variants.  A higher temperature does NOT freely substitute for a lower one when
    the consumer has a maximum_temperature, and there is no in-game way to cool a fluid.  So,
    per distinct acceptance set, a synthetic POOL good (see _fluid_pool_spec) is fed 1:1 by
    ONLY its acceptable produced variants; make_recipe_variant has each multi-variant ingredient
    consume the pool.  This routes every produced temperature to exactly the consumers that
    accept it — replacing the old blanket fluid downgrade chain that ignored temperatureMax
    (e.g. cooled outlet-gas-04@1000 back to @15 and refed a recipe accepting only <=500).

    accessible_recipes, if given, restricts pools to ingredients of accessible recipes.
    producible_goods, if given, restricts pool feeds / heat chains to producible variants
    (silently drops dead fluids like combustion-mixture1 whose recipes were removed).
    """
    conversions = []

    # --- Heat power-goods: high->low 1:1 downgrade chain (energy, unchanged) ---
    heat_groups = defaultdict(list)
    for special in data.get("specials", []):
        parsed = _temp_variant_parse(special["name"])
        if parsed and special.get("isPower"):
            heat_groups[parsed[0]].append((parsed[1], special["name"]))
    for base, temps in heat_groups.items():
        if len(temps) < 2:
            continue
        if producible_goods is not None and not any(n in producible_goods for _, n in temps):
            continue
        temps.sort()
        for i in range(len(temps) - 1):
            _, name_low  = temps[i]
            _, name_high = temps[i + 1]
            conversions.append(Variant(
                var_id=f"temp-conv|{name_high}->{name_low}",
                inputs={name_high: 1.0},
                outputs={name_low: 1.0},
                obj=0.0,
                desc=f"Cool {name_high} → {name_low}",
                et=1.0,
            ))

    # --- Thermal-fluid acceptance pools: produced-variant -> pool 1:1 feed edges ---
    pools = {}   # pool_good -> set(acceptable variant names)
    for recipe in data.get("recipes", []):
        if accessible_recipes is not None and recipe["name"] not in accessible_recipes:
            continue
        for ing in recipe.get("ingredients", []):
            spec = _fluid_pool_spec(ing)
            if spec:
                pools.setdefault(spec[0], set()).update(spec[1])
    for pool, variant_names in pools.items():
        for vname in sorted(variant_names):
            if producible_goods is not None and vname not in producible_goods:
                continue
            conversions.append(Variant(
                var_id=f"temp-conv|{vname}->{pool}",
                inputs={vname: 1.0},
                outputs={pool: 1.0},
                obj=0.0,
                desc=f"{vname} → {pool}",
                et=1.0,
            ))
    return conversions


# Tailings-pond gas classification (scripts/tailings-pond.lua `gasses` table).
# Gases in this set are vented silently — no pollution created.
_POND_GAS_NONPOLLUTING = frozenset({
    "hot-air", "hydrogen", "neon", "nitrogen", "oxygen",
    "pressured-air", "purest-nitrogen-gas", "vacuum",
})
# Gases listed explicitly as polluting in the gasses table.
# Any fluid whose base name contains "-gas" or starts with "gas-" is also
# treated as polluting gas unless it appears in _POND_GAS_NONPOLLUTING.
_POND_GAS_POLLUTING_EXPLICIT = frozenset({
    "carbon-dioxide", "chlorine", "hydrogen-chloride", "sulfur-dioxide",
})


def _pond_fluid_category(fluid_name: str) -> str:
    """
    Classify a fluid by how tailings-pond.lua handles it.

    Returns one of:
      'gas_np'     non-polluting gas   — vented silently each trigger
      'gas_p'      polluting gas       — vented with pollution each trigger
      'liquid_np'  non-polluting liquid — overflows without ground tiles (water-based)
      'liquid_p'   polluting liquid    — overflows creating polluted-ground tiles
    """
    base = fluid_name.split("@")[0]
    if base in _POND_GAS_NONPOLLUTING:
        return "gas_np"
    if base in _POND_GAS_POLLUTING_EXPLICIT:
        return "gas_p"
    if "-gas" in base or base.startswith("gas-"):
        return "gas_p"
    if "water" in base or base == "muddy-sludge":
        return "liquid_np"
    return "liquid_p"


_TAILINGS_POND_RECIPE = "tailings-pond"  # construction recipe for the tailings-pond building


def _make_tailings_pond_void_variants(fluids, accessible_recipes=None):
    """
    Synthesized overflow void variants for the tailings-pond liquid mechanic
    (scripts/tailings-pond.lua, fires every POND_NTH_TICK=153 ticks).

    Gas fluids are excluded: every gas has a dedicated py-gas-vent pyvoid recipe.

    Liquid overflow: when tank > 99% full, 10 000 units are removed per trigger.
      Rate ≈ 10 000 × 60 / 153 ≈ 3 921.6 /s per building.

    Liquid categories (controlled by TAILINGS_POND_ALLOW_POLLUTING):
      liquid_np — water-based fluids (water-*, muddy-sludge)     always included
                  overflow creates no ground-tile pollution
      liquid_p  — all other liquids (tailings, slurries, …)      require Allow=True
                  overflow creates polluted-ground tiles

    accessible_recipes: if given, the whole mechanic is gated on the tailings-pond
      building's construction recipe being accessible at the current milestone
      (it unlocks via coal-processing-1 / automation-science-pack — see the
      `tailings-pond` recipe).  Before that the building cannot be placed, so no
      overflow disposal exists; emitting these void columns earlier would let the
      LP dump liquids for free at a milestone where it physically cannot.
    """
    if accessible_recipes is not None and _TAILINGS_POND_RECIPE not in accessible_recipes:
        return []

    POND_CAPACITY  = 1_000_000
    POND_THRESHOLD = 0.99
    POND_NTH_TICK  = 153
    POND_TILES     = 18 * 18   # 324 tiles

    overflow_per_trigger = POND_CAPACITY * (1.0 - POND_THRESHOLD)  # 10 000 units/trigger
    void_rate = overflow_per_trigger * 60.0 / POND_NTH_TICK        # ≈ 3 921.57 /s

    et = 1.0
    variants = []
    for fluid in fluids:
        name = fluid["name"]
        cat  = _pond_fluid_category(name)
        if cat.startswith("gas_"):
            continue  # gases covered by py-gas-vent pyvoid recipes
        if cat == "liquid_p" and not TAILINGS_POND_ALLOW_POLLUTING:
            continue
        pollution  = "polluting" if cat == "liquid_p" else "clean"
        fluid_cost = void_rate * FLUID_LOGISTICS_COST
        size_cost  = POND_TILES * et * SIZE_COST
        port_cost  = et * PORT_COST
        variants.append(Variant(
            var_id=f"tailings-pond-overflow-{name}|tailings-pond",
            inputs={name: void_rate},
            outputs={},
            obj=fluid_cost + size_cost + port_cost,
            desc=f"tailings-pond overflow [{name}] ({pollution})",
            et=et,
            cost_fluid=fluid_cost,
            cost_size=size_cost,
            cost_port=port_cost,
        ))
    return variants


def _make_script_generator_variants(accessible_crafters=None, accessible_recipes=None):
    """
    Variants for electricity generators not captured (or not kept) by YAFC mechanics.

    Constant-output renewables we DO model (their output has no day/night variance, so a
    single steady-state rate is faithful):
      - Microwave Receiver: 15 microwave-satellites per receiver, 5 per launch → 72 MW (codex).
        Space-based; gated on the `microwave-receiver` crafter being accessible.
      - Tidal turbines mk01..04: the buildable `tidal-mkNN` entity is a simple-entity-with-owner
        whose power comes from a hidden `tidal-mkNN-solar` solar-panel companion that YAFC filters
        out (showInExplorers=false).  `performance_at_day == performance_at_night == 1`, so it runs
        at a CONSTANT 6/40/90/400 MW (mod prototype `production`), each on a 7×11 = 77-tile footprint.
        Gated per level on the `tidal-mkNN` construction recipe (mk01 from py-science-1 …
        mk04 from production/military), mirroring the LP's normal milestone gating.

    The Solar Updraft Tower (SUT, 7.1 GW) is variance-prone (solar), so it is emitted here ONLY
    when ALLOW_VARIABLE_POWER_SOURCES is set; the other variable void renewables (solar panels,
    HAWT/VAWT/multiblade wind, anti-solar) are gated by the same flag in _generate_recipe_variants.

    Building tile sizes from prototype collision/selection boxes.
    Construction costs computed separately in _construction_costs.py using LP shadow prices.

    accessible_crafters: if given, gate crafter-keyed generators (microwave) on membership.
    accessible_recipes:  if given, gate recipe-keyed generators (tidal) on the construction
                         recipe being accessible at the current milestone.
    """
    et = 1.0
    out = []

    def _emit(var_id, desc, elec_mw, building_tiles):
        size = building_tiles * et * SIZE_COST
        port = et * PORT_COST
        out.append(Variant(
            var_id=var_id,
            inputs={},
            outputs={"electricity": elec_mw},
            obj=size + port,
            desc=desc,
            et=et,
            cost_size=size,
            cost_port=port,
        ))

    # Microwave receiver — crafter-gated (constant space-based solar; always modelled).
    if accessible_crafters is None or "microwave-receiver" in accessible_crafters:
        _emit("microwave-receiver-full|microwave-receiver",
              "microwave-receiver-full [microwave-receiver]", 72.0, 81)

    # Solar Updraft Tower — variance-prone (solar), so only when variable power is allowed.
    if ALLOW_VARIABLE_POWER_SOURCES and (accessible_crafters is None or "sut" in accessible_crafters):
        _emit("sut-full|sut", "sut-full [sut]", 7100.0, 324)

    # Tidal turbines — recipe-gated on the buildable tidal-mkNN construction recipe.
    for recipe_name, elec_mw in (("tidal-mk01", 6.0), ("tidal-mk02", 40.0),
                                 ("tidal-mk03", 90.0), ("tidal-mk04", 400.0)):
        if accessible_recipes is not None and recipe_name not in accessible_recipes:
            continue
        _emit(f"tidal-generator|{recipe_name}", f"tidal power [{recipe_name}]", elec_mw, 77)

    return out


# ---------------------------------------------------------------------------
# Main variant generation
# ---------------------------------------------------------------------------

_TIER_MK_RE = re.compile(r'mk(\d+)')
_TIER_DASH_RE = re.compile(r'-(\d+)$')


def _crafter_tier_key(name, all_names=None):
    """Return (family_key, tier_value) for grouping crafters by tier family.
    family_key=None means no recognized tier pattern (treat as unique).

    Three patterns are recognized:
      - "<base>-mkNN"      e.g. assembling-machine-mk02       → ("<base>-mkN", NN)
      - "<base>-N"         e.g. assembling-machine-3          → ("<base>-N",  N)
      - "<base>" alone     e.g. distilator (when distilator-mk02 exists but
                                 distilator-mk01 does NOT)    → ("<base>-mkN", 1)
        The bare crafter is the implicit tier-1 of its mk-family.  This is needed
        so HIGHEST_TIER_ONLY collapses {distilator, distilator-mk02, ..., -mk04}
        into a single family with mk04 as the winner — otherwise the bare name
        is treated as its own family and we keep two nearly-identical crafters
        for the same recipe.  When BOTH "<base>" and "<base>-mk01" exist (eg.
        nuclear-reactor + nuclear-reactor-mk01, steam-turbine + steam-turbine-mk01),
        the bare is kept as its own family — those are genuinely distinct crafters
        from different mods, not aliases.
    """
    m = _TIER_MK_RE.search(name)
    if m:
        return name[:m.start()] + 'mkN' + name[m.end():], int(m.group(1))
    m = _TIER_DASH_RE.search(name)
    if m:
        return name[:m.start()] + '-N', int(m.group(1))
    if all_names is not None:
        # Bare name with sibling mk-variants: treat as the family's implicit tier 1,
        # but only when no explicit -mk01 also exists.
        has_mk01 = (name + '-mk01') in all_names
        has_mk_sibling = any((name + '-mk0' + str(i)) in all_names for i in (2, 3, 4))
        if has_mk_sibling and not has_mk01:
            return name + '-mkN', 1
    return None, 0


def _filter_top_tier_crafters(crafter_names, accessible_crafters):
    """Return only the highest accessible tier per tier family in crafter_names.
    Crafters without a recognized tier pattern, or singletons in their family,
    pass through unchanged.  Preserves input order for kept items."""
    families = {}   # family_key -> (best_idx, best_tier)
    for i, c in enumerate(crafter_names):
        if c not in accessible_crafters:
            continue
        family, tier = _crafter_tier_key(c, accessible_crafters)
        if family is None:
            families[("__nofam__", i)] = (i, tier)
        else:
            cur = families.get(family)
            if cur is None or tier > cur[1]:
                families[family] = (i, tier)
    keep_idx = {v[0] for v in families.values()}
    return [c for i, c in enumerate(crafter_names) if i in keep_idx]


def _generate_recipe_variants(all_recipes, crafters, modules_dict, regular_beacons,
                              diet_beacons, speed_mod, specials, mining_names,
                              tech_prod, goods_dict, fuel_groups,
                              accessible_recipes, accessible_crafters,
                              turd_module_effects,
                              recipe_filter=None, crafter_filter=None,
                              ledger=None):
    """The (recipe × crafter) variant-generation loop.

    Filters skip work for the patched search path: when both recipe_filter and
    crafter_filter are sets, only (recipe, crafter) pairs where recipe ∈ recipe_filter
    OR crafter ∈ crafter_filter are emitted (i.e. only the pairs touched by the
    current TURD selection diff).  When both are None, every accessible pair runs.
    Returns (variants_list, n_base, n_prod, n_skipped).

    `ledger` (optional): a dict the loop populates with the generator's own
    emit/skip decisions so the Layer-1 coverage invariants can check against
    *actual generation* instead of re-deriving every skip rule on the final
    (post-dedupe, post-orphan-filter) variant list — which produces false FAILs
    for every tier-filtered crafter, placeholder recipe, or orphan-filtered
    variant.  Keys (each a set of names):
      recipe_emitted    — recipes that produced ≥1 variant
      recipe_eligible   — recipes that had ≥1 functional crafter reach
                          _make_crafter_variants (so emitting nothing is suspect)
      crafter_emitted   — crafters that produced ≥1 variant
      crafter_eligible  — functional crafters (baseCraftingSpeed>0) that reached
                          _make_crafter_variants for ≥1 recipe
    Only populated on the full (unfiltered) generation path; the patched search
    path passes ledger=None.
    """
    out = []
    n_base = n_prod = n_skipped = 0
    use_filter = recipe_filter is not None or crafter_filter is not None

    # Precomputed dominance flags (checked per-crafter in the inner loop)
    _skip_burner_mining = "electric-mining-drill" in accessible_crafters
    _skip_assembling    = any(c.startswith("automated-factory-mk") for c in accessible_crafters)

    for recipe in all_recipes:
        rname = recipe["name"]
        if rname not in accessible_recipes:
            n_skipped += 1
            continue
        # Skip Factorio's hidden placeholder recipes (e.g. recipe-unknown: specialType "Voiding",
        # empty ingredients/products). They generate a fuel-only variant with no output —
        # never useful, just clutters the LP.
        if not recipe.get("ingredients") and not recipe.get("products"):
            n_skipped += 1
            continue
        # Skip ultra-slow spoilage/decay recipes (see DECAY_TIME_LIMIT): at factory timescale
        # these decays don't meaningfully occur, and their extreme et destabilises GLOP.
        if (DECAY_TIME_LIMIT is not None and rname.startswith("spoil.")
                and (recipe.get("time") or 0) > DECAY_TIME_LIMIT):
            n_skipped += 1
            continue
        recipe_match = (recipe_filter is not None and rname in recipe_filter)
        crafter_names = recipe.get("crafters", [])
        if not crafter_names:
            continue
        if RECIPES_HIGHEST_TIER_ONLY:
            crafter_names = _filter_top_tier_crafters(crafter_names, accessible_crafters)
            if not crafter_names:
                continue
        is_mining = rname in mining_names
        # Skip assembling-machine-* only when this specific recipe also has an accessible
        # automated-factory-mk* alternative.  Recipes that list ONLY assembling machines
        # (no automated-factory in their crafter set) must keep their assembling machine
        # variant — otherwise they produce no variants and their goods become orphans.
        recipe_has_auto_factory = _skip_assembling and any(
            c.startswith("automated-factory-mk") and c in accessible_crafters
            for c in recipe.get("crafters", []))

        recipe_eligible = False   # did a functional crafter reach _make_crafter_variants?
        for cname in crafter_names:
            if cname in SKIP_CRAFTERS:
                continue
            if _skip_burner_mining and cname == "burner-mining-drill":
                continue
            if recipe_has_auto_factory and cname.startswith("assembling-machine-"):
                continue
            if re.search(r"-turd\d*$", cname) and cname not in accessible_crafters:
                continue
            if cname not in accessible_crafters:
                continue
            if use_filter and not (recipe_match or (crafter_filter and cname in crafter_filter)):
                continue
            crafter = crafters.get(cname)
            if crafter is None:
                continue
            if crafter["factorioType"] == "lab":
                continue
            # Unless ALLOW_VARIABLE_POWER_SOURCES is set, skip variance-prone renewable
            # void-source electricity generators (solar panels, HAWT/VAWT/multiblade wind
            # turbines, anti-solar).  Their day/night & wind variance and the accumulator
            # buffering they require are not modelled, so the LP would treat them as
            # unrealistically cheap baseload.  Scoped to electricity producers, so
            # void-powered PRODUCTION buildings (offshore-pump, cooling-tower, spoilage,
            # tanks) and void STEAM boilers (lrf-panel-mk01, stirling-concentrator) are
            # untouched.  Tidal (constant output) is always modelled separately in
            # _make_script_generator_variants regardless of this flag.
            if not ALLOW_VARIABLE_POWER_SOURCES \
               and (crafter.get("energy") or {}).get("type") == "Void" \
               and any(p.get("goods") == "electricity" for p in recipe.get("products", [])):
                continue
            if crafter["name"] in _POWER_CORRECTIONS:
                crafter = dict(crafter)
                crafter["baseCraftingSpeed"] = crafter["baseCraftingSpeed"] * _POWER_CORRECTIONS[crafter["name"]]

            # Ledger: this (recipe, crafter) pair survived every skip rule and is about
            # to be offered to _make_crafter_variants.  Crafters with baseCraftingSpeed<=0
            # (microwave-receiver-style infrastructure) can never yield a variant, so they
            # are not counted as "eligible" — emitting nothing for them is expected.
            functional = (crafter.get("baseCraftingSpeed", 0) or 0) > 0
            if ledger is not None and functional:
                ledger["crafter_eligible"].add(cname)
                recipe_eligible = True

            new_vs = _make_crafter_variants(
                recipe, crafter, modules_dict, regular_beacons, diet_beacons,
                speed_mod, specials, is_mining, tech_prod, goods_dict,
                fuel_groups=fuel_groups,
                turd_module_effects=turd_module_effects,
            )
            if ledger is not None and new_vs:
                ledger["recipe_emitted"].add(rname)
                ledger["crafter_emitted"].add(cname)
            for v in new_vs:
                out.append(v)
                if v.var_id.count("|") == 1:
                    n_base += 1
                else:
                    n_prod += 1
        if ledger is not None and recipe_eligible:
            ledger["recipe_eligible"].add(rname)
    return out, n_base, n_prod, n_skipped


# Coverage ledger from the most recent FULL (unfiltered) generation.  Populated by
# generate_all_variants and read by the Layer-1 recipe/crafter coverage invariants.
# The patched TURD-search path does not refresh it (it only regenerates a diff), so
# run_optimizer passes coverage_ledger=None to validate_solution on that path.
_GENERATION_LEDGER = None


def _new_coverage_ledger():
    return {
        "recipe_emitted":   set(),
        "recipe_eligible":  set(),
        "crafter_emitted":  set(),
        "crafter_eligible": set(),
    }


def generate_all_variants(data, crafters, modules_dict, specials,
                          regular_beacons, diet_beacons, tech_prod,
                          accessible_recipes, accessible_crafters,
                          turd_module_effects=None, reachable_techs=None):
    global _GENERATION_LEDGER
    _GENERATION_LEDGER = _new_coverage_ledger()
    variants = []

    # Lookup table for fuel energy values (items + fluids + fuel-capable modules)
    goods_dict = {i["name"]: i for i in data["items"]}
    goods_dict.update({f["name"]: f for f in data["fluids"]})
    # Modules like simik are exported as Module type (not Item) but can also be burned as fuel
    for m in data.get("modules", []):
        if m.get("fuelValue"):
            goods_dict[m["name"]] = m

    # Fuel groups: map (energy_type, frozenset(valid_fuels)) → artificial good '_fuel_group_N'.
    # Must be built before variant generation so make_recipe_variant can look up group names.
    fuel_groups = _build_fuel_groups(crafters, goods_dict, accessible_crafters)

    # Best speed module — pick a sample beacon to filter by allowed module categories.
    # Prefer a regular beacon; fall back to diet if regular aren't accessible yet.
    sample_b = (next(iter(regular_beacons.values())) if regular_beacons
                else next(iter(diet_beacons.values())) if diet_beacons
                else None)
    speed_mod = best_speed_module(modules_dict, sample_b) if sample_b else None

    # Identify mining mechanics and nexelit dig-site recipes (which mine ore from the map).
    mining_names = {m["name"] for m in data.get("mechanics", [])
                    if m.get("category", "").startswith("mining")}
    # nexelit-from-* recipes (incl. -turd variants added by _patch_dig_site_recipes) mine
    # nexelit-ore from the map via creatures and carry a raw resource penalty.
    mining_names |= {r["name"] for r in data.get("recipes", [])
                     if r["name"].startswith("nexelit-from-")}

    all_recipes = list(data["recipes"]) + list(data.get("mechanics", []))

    # Lab recipe — mean_time drives lab_et_base in make_lab_variants
    lab_weights, lab_mean_time = synthesize_lab_recipe(data["technologies"])

    # ------------------------------------------------------------------
    lab_crafter = next(
        (c for c in crafters.values()
         if c["factorioType"] == "lab" and c["name"] not in SKIP_CRAFTERS
         and c["name"] in accessible_crafters),
        None,
    )
    if lab_crafter and lab_weights:
        lab_vars = make_lab_variants(lab_weights, lab_crafter,
                                     accessible_recipes, reachable_techs or set(), specials,
                                     mean_time=lab_mean_time)
        variants.extend(lab_vars)
        print(f"  Lab variants:              {len(lab_vars):6d}")

    new_vs, n_base, n_prod, n_skipped = _generate_recipe_variants(
        all_recipes, crafters, modules_dict, regular_beacons, diet_beacons,
        speed_mod, specials, mining_names, tech_prod, goods_dict, fuel_groups,
        accessible_recipes, accessible_crafters, turd_module_effects,
        ledger=_GENERATION_LEDGER,
    )
    variants.extend(new_vs)

    producible_goods = {
        prod["goods"]
        for recipe in all_recipes
        if recipe["name"] in accessible_recipes
        for prod in recipe.get("products", [])
    }
    # Temp conversions must come before fuel conversion variants so that
    # goods only reachable via temperature downgrade (e.g. steam@150 from
    # steam@250) are included in producible_goods when we build fuel
    # conversion variants.  Without this, steam@150 is absent from the
    # fuel-group conversion variants and the LP treats it as a pure byproduct.
    temp_convs = generate_fluid_temp_conversions(data, accessible_recipes, producible_goods)
    variants.extend(temp_convs)
    producible_goods = producible_goods | {g for v in temp_convs for g in v.outputs}
    fuel_conv_vs = _make_fuel_conversion_variants(fuel_groups, goods_dict, producible_goods)
    variants.extend(fuel_conv_vs)
    script_gen_vs = _make_script_generator_variants(accessible_crafters, accessible_recipes)
    variants.extend(script_gen_vs)
    tailings_pond_vs = _make_tailings_pond_void_variants(data["fluids"], accessible_recipes)
    variants.extend(tailings_pond_vs)

    print(f"  Inaccessible recipes skipped: {n_skipped:5d}")
    print(f"  Base recipe variants:         {n_base:5d}")
    print(f"  Productivity+beacon vars:     {n_prod:5d}")
    n_reactor_groups   = sum(1 for k in fuel_groups if k[0] == "FluidHeat-reactor")
    n_generator_groups = sum(1 for k in fuel_groups if k[0] == "FluidHeat-generator")
    print(f"  Fuel conversion variants:     {len(fuel_conv_vs):5d}  ({len(fuel_groups)} fuel groups"
          f", {n_reactor_groups} reactor, {n_generator_groups} generator)")
    print(f"  Fluid temp conversions:       {len(temp_convs):5d}")
    print(f"  Script generators:            {len(script_gen_vs):5d}")
    n_pond_np = sum(1 for v in tailings_pond_vs if "(clean)" in v.desc)
    n_pond_p  = len(tailings_pond_vs) - n_pond_np
    print(f"  Tailings-pond void vars:      {len(tailings_pond_vs):5d}"
          f"  ({n_pond_np} clean, {n_pond_p} polluting,"
          f" ALLOW_POLLUTING={TAILINGS_POND_ALLOW_POLLUTING})")
    print(f"  Total variants:               {len(variants):5d}")

    # Deduplicate variants with linearly-dependent (proportional) i/o vectors.
    # See _dedupe_proportional_variants for why this matters for GLOP stability.
    if os.environ.get("PYANO_SKIP_DEDUP") == "1":
        print(f"  [debug] skipping dedupe (PYANO_SKIP_DEDUP=1)")
    else:
        variants, n_dropped = _dedupe_proportional_variants(variants)
        if n_dropped:
            print(f"  Dropped {n_dropped} linearly-dependent variants (kept cheapest per group)")
        print(f"  Total variants after dedupe:  {len(variants):5d}")

    return variants


def _dedupe_proportional_variants(variants):
    """Drop variants whose i/o vector is proportional to another's (keep cheapest)
    and drop variants whose i/o nets to zero.

    What this does, on the current LP (~9.7k variants):
      - Drops 3 zero-column variants (e.g. `digosaurus-hidden-recipe|dino-dig-site`,
        `boiler.lrf-panel-mk01.molten-salt|lrf-panel-mk01`).  Their inputs and
        outputs cancel, so the column is identically zero — including it in any
        basis makes the basis singular by construction.
      - Drops ~33 variants whose i/o is exactly proportional to another's (e.g.
        anti-solar / hawt-turbine / solar-panel-mkN all produce 1 unit of
        electricity and nothing else; mining-mkN tiers of one resource on the same
        crafter; etc.).

    Why this is mostly redundant: GLOP's `ProportionalColumnPreprocessor` is much
    more thorough — it removes ~1300 columns by detecting numerical proportionality
    across any column layout, not just exact-good-set matches.  We catch a tiny
    subset; GLOP catches the rest in ~3 ms of presolve.

    Why we still do it: there's a measurable ~0.12s/solve speedup (deterministic
    time 0.85s → 0.97s without our dedupe; 165 extra simplex iterations).  Our 36
    drops aren't a strict subset of GLOP's 1313 — about 8 columns we drop that
    GLOP misses, plus the 3 zero columns.  These ~11 specifically-our-finds appear
    to trigger pivot degeneracy in early iterations.  Over a multi-pass TURD search
    (~500 LP solves) the savings is ~60s — small but real.  If you ever rip this
    out, expect a small wall-time regression and possibly slightly more iterations
    spent on degenerate pivots; correctness is unaffected.

    On the numpy import: it's a one-time module-cache lookup after the first call
    (microseconds; not per-variant per-solve work).  The np.argmax / np.array calls
    on the tiny per-variant arrays are arguably slower than equivalent pure Python
    for arrays this small, but the whole dedupe runs in <50 ms on 9.7k variants so
    it doesn't matter.

    Original motivation was preventing GLOP ABNORMAL; with the current fix stack
    ([[factorio-lp-glop-tolerance]] + [[factorio-lp-electricity-row-split]] +
    [[factorio-lp-highs-fallback]]) that's no longer real — this is now just a
    micro-optimization.  Set env var `PYANO_SKIP_DEDUP=1` to disable.

    Returns (deduped_variants, n_dropped).
    """
    import numpy as np
    # Skip dedupe for free-cost variants (conversions): they're already structurally
    # tight (chain-only temp conv, one-fuel-per-group fuel conv), and dedupe would
    # need to pick by obj which is 0 for all of them — tie-breaks arbitrarily.
    skip_prefixes = ("temp-conv|", "_fuel_conv_")

    sig_to_vars = defaultdict(list)
    deduped = []
    n_zero_col = 0
    zero_col_examples = []
    for v in variants:
        if any(v.var_id.startswith(p) for p in skip_prefixes):
            deduped.append(v)
            continue
        # First, check whether the per-good net is identically zero.  Recipes where
        # inputs and outputs cancel (e.g. boiler.stirling-concentrator.molten-salt
        # with 0.4 in / 0.4 out and no temperature change; spoil.time-crystal cycling
        # time-crystal → time-crystal; digosaurus-hidden-recipe with both dicts empty)
        # yield an LP column that is identically zero.  Including such a column in any
        # simplex basis makes the basis singular by construction and can trigger
        # ABNORMAL — drop them.
        net_per_good = {}
        for g, a in v.inputs.items():
            if a != 0: net_per_good[g] = net_per_good.get(g, 0.0) - float(a)
        for g, a in v.outputs.items():
            if a != 0: net_per_good[g] = net_per_good.get(g, 0.0) + float(a)
        if not any(abs(c) > 1e-15 for c in net_per_good.values()):
            if os.environ.get("PYANO_KEEP_ZERO_COLS") == "1":
                deduped.append(v); continue
            n_zero_col += 1
            if len(zero_col_examples) < 3:
                zero_col_examples.append(v.var_id)
            continue
        # Build a sorted (good, +/- amount) list as the structural signature.
        nz = []
        for g, a in v.inputs.items():
            if a != 0: nz.append((g, -float(a)))
        for g, a in v.outputs.items():
            if a != 0: nz.append((g, float(a)))
        nz.sort()
        goods = tuple(g for g, _ in nz)
        coefs = np.array([c for _, c in nz], dtype=np.float64)
        # Normalize so proportional vectors share a signature.  Divide by abs(pivot)
        # (NOT signed pivot) — signed normalization would collide anti-parallel columns
        # like "fill X → X-barrel" and "empty X-barrel → X" (they have the same goods
        # but their i/o vectors are negatives of each other, so after signed division
        # both look like the same vector).  Anti-parallel columns are linearly dependent
        # but NOT interchangeable in the LP, so they must keep distinct signatures.
        i_max = int(np.argmax(np.abs(coefs)))
        pivot_mag = abs(coefs[i_max])
        norm_coefs = coefs / pivot_mag
        sig = (goods, i_max, tuple(round(float(x), 6) for x in norm_coefs))
        sig_to_vars[sig].append((v.obj / pivot_mag, v))

    n_dropped = n_zero_col
    for sig, candidates in sig_to_vars.items():
        if len(candidates) == 1:
            deduped.append(candidates[0][1])
        else:
            # keep cheapest per-unit-flow (obj / pivot magnitude)
            candidates.sort(key=lambda x: x[0])
            deduped.append(candidates[0][1])
            n_dropped += len(candidates) - 1
    if n_zero_col:
        ex = ", ".join(zero_col_examples[:3])
        print(f"  Dropped {n_zero_col} zero-column variant(s) (LP-effect-free; e.g. {ex})")
    return deduped, n_dropped


# ---------------------------------------------------------------------------
# Patched variant generation for TURD search
# ---------------------------------------------------------------------------

_BASE_VARIANTS_CACHE = None  # populated on first patched call; reused per process


def _ensure_base_variants():
    """Generate the no-TURD baseline variant list, cached at module level."""
    global _BASE_VARIANTS_CACHE, TURD_SELECTIONS
    if _BASE_VARIANTS_CACHE is not None:
        return _BASE_VARIANTS_CACHE
    saved = TURD_SELECTIONS
    TURD_SELECTIONS = {}
    try:
        (data, crafters, modules_dict, specials, regular_beacons, diet_beacons,
         tech_prod, accessible_recipes, accessible_crafters,
         turd_module_effects, reachable_techs) = load_data()
        _BASE_VARIANTS_CACHE = generate_all_variants(
            data, crafters, modules_dict, specials,
            regular_beacons, diet_beacons, tech_prod,
            accessible_recipes, accessible_crafters,
            turd_module_effects=turd_module_effects,
            reachable_techs=reachable_techs)
    finally:
        TURD_SELECTIONS = saved
    return _BASE_VARIANTS_CACHE


def _compute_turd_diff(turd_defs, selections):
    """Return (affected_recipes, affected_crafters) — the keys whose variants need
    to be dropped from the base cache and regenerated."""
    affected_recipes = set()
    affected_crafters = set()
    for mt, st_name in selections.items():
        if not st_name:
            continue
        upgrade = turd_defs.get(mt)
        if not upgrade:
            continue
        sub_tech = upgrade["sub_techs"].get(st_name)
        if not sub_tech:
            continue
        affected_crafters.update(upgrade.get("affected_entities", []))
        for eff in sub_tech["effects"]:
            etype = eff.get("type")
            if etype == "unlock-recipe":
                if eff.get("recipe"):
                    affected_recipes.add(eff["recipe"])
            elif etype == "recipe-replacement":
                if eff.get("old"):
                    affected_recipes.add(eff["old"])
                if eff.get("new"):
                    affected_recipes.add(eff["new"])
            elif etype == "machine-replacement":
                if eff.get("old"):
                    affected_crafters.add(eff["old"])
                if eff.get("new"):
                    affected_crafters.add(eff["new"])
    return affected_recipes, affected_crafters


def generate_variants_patched(data, crafters, modules_dict, specials,
                              regular_beacons, diet_beacons, tech_prod,
                              accessible_recipes, accessible_crafters,
                              turd_module_effects, turd_defs, selections):
    """Cached-base + per-trial-diff variant generator for the TURD search.

    Reuses the base (no-TURD) variants cached at module level, drops only those
    whose recipe/crafter is touched by the current selection diff, and regenerates
    the small affected slice with the trial-specific module-effects bonuses.

    Non-recipe variants (lab, fuel-conv, fluid-temp, tailings, script-gen) are
    treated as TURD-invariant — they have recipe_name=crafter_name=None so the
    affected-set filter passes them through unchanged.  This is exact for the
    typical TURD that only swaps recipes/machines in its own building family;
    edge case (e.g. a TURD that changes a turbine effectivity, creating a new
    FluidHeat-generator fuel group) would silently keep stale variants.
    """
    base = _ensure_base_variants()
    affected_recipes, affected_crafters = _compute_turd_diff(turd_defs, selections)
    if not affected_recipes and not affected_crafters:
        return list(base)

    kept = [v for v in base if v.crafter_name not in affected_crafters
                            and v.recipe_name not in affected_recipes]

    # Re-derive the per-call inputs needed by the recipe-variant generator.
    goods_dict = {i["name"]: i for i in data["items"]}
    goods_dict.update({f["name"]: f for f in data["fluids"]})
    for m in data.get("modules", []):
        if m.get("fuelValue"):
            goods_dict[m["name"]] = m
    fuel_groups = _build_fuel_groups(crafters, goods_dict, accessible_crafters)
    sample_b = (next(iter(regular_beacons.values())) if regular_beacons
                else next(iter(diet_beacons.values())) if diet_beacons
                else None)
    speed_mod = best_speed_module(modules_dict, sample_b) if sample_b else None
    mining_names = {m["name"] for m in data.get("mechanics", [])
                    if m.get("category", "").startswith("mining")}
    mining_names |= {r["name"] for r in data.get("recipes", [])
                     if r["name"].startswith("nexelit-from-")}
    all_recipes = list(data["recipes"]) + list(data.get("mechanics", []))

    new_vs, _, _, _ = _generate_recipe_variants(
        all_recipes, crafters, modules_dict, regular_beacons, diet_beacons,
        speed_mod, specials, mining_names, tech_prod, goods_dict, fuel_groups,
        accessible_recipes, accessible_crafters, turd_module_effects,
        recipe_filter=affected_recipes, crafter_filter=affected_crafters,
    )
    # The base cache was already deduped (in generate_all_variants).  Newly-
    # generated affected-slice variants might re-introduce proportional columns
    # that the dropped-from-base ones used to absorb, so dedupe the merged set.
    merged, _ = _dedupe_proportional_variants(kept + new_vs)
    return merged


# ---------------------------------------------------------------------------
# LP solver
# ---------------------------------------------------------------------------

STATUS_MAP = {
    pywraplp.Solver.OPTIMAL:    "OPTIMAL",
    pywraplp.Solver.FEASIBLE:   "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED:  "UNBOUNDED",
    pywraplp.Solver.ABNORMAL:   "ABNORMAL",
}


class _HighsResult:
    """Solver-like façade over a pickle returned by _highs_helper.py.

    The HIGHS subprocess gives us status + objective + per-variant flow +
    per-good dual / orphan-slack values.  The rest of the pipeline talks to a
    pywraplp.Solver, so we wrap the dicts in objects that mimic the methods it
    calls: .Objective().Value(), .Lb()/.Ub() on constraints, .solution_value()
    on variables and slacks, .dual_value() on rows.  Only the methods actually
    invoked downstream are implemented; everything else is intentionally absent
    so misuse fails loudly.
    """
    class _Var:
        __slots__ = ("_v",)
        def __init__(self, v): self._v = v
        def solution_value(self): return self._v
        # reduced_cost is unreliable from OR-Tools' HIGHS bridge anyway — return
        # 0 so downstream "dominated variant" diagnostics treat all variants as
        # non-dominated.  Real reduced-cost analysis requires GLOP.
        def reduced_cost(self): return 0.0
    class _Cons:
        __slots__ = ("_d", "_lb", "_ub")
        def __init__(self, d, lb=0.0, ub=0.0):
            self._d = d; self._lb = lb; self._ub = ub
        def dual_value(self): return self._d
        def lb(self): return self._lb
        def ub(self): return self._ub
    class _Obj:
        __slots__ = ("_v",)
        def __init__(self, v): self._v = v
        def Value(self): return self._v

    # Set by callers after construction (mirrors what _do_build_and_solve stashes on
    # the real pywraplp.Solver — declared here so pyright accepts the dynamic assignment).
    _split_info: dict
    _used_highs: bool
    _disposal_relaxed: frozenset
    _disposal_slacks: dict

    def __init__(self, obj_val, n_vars=0, n_cons=0):
        self._obj = self._Obj(obj_val)
        self._n_vars = n_vars
        self._n_cons = n_cons
    def Objective(self):
        return self._obj
    def NumVariables(self): return self._n_vars
    def NumConstraints(self): return self._n_cons
    def ExportModelAsLpFormat(self, _obfuscate=False):
        # HIGHS ran in a subprocess; no in-memory model to export.  Returning an
        # empty string preserves the call-site contract (the caller wraps the call
        # in try/except for non-fatal export failures).
        return ""


def _highs_subprocess(variants, lp_produced, lp_consumed, per_good_eps, default_eps,
                      disposal_goods: set[str] | frozenset[str] = frozenset(),
                      critical_orphan_goods: set[str] | frozenset[str] = frozenset(),
                      timeout=300):
    """Re-solve the LP in a fresh subprocess using HIGHS.

    In-process fallback is unsafe: OR-Tools' HIGHS bridge has a known issue
    when created after a GLOP solver (row-index warnings flooded to fd-1 and,
    on Windows, an access violation that crashes the whole process before any
    result comes back).  Spawning a clean Python with PYANO_LP_SOLVER=HIGHS
    avoids the conflict entirely — fresh OR-Tools state, no GLOP loaded.

    Returns a 5-tuple shaped like _do_build_and_solve's: (solver, flow, cons,
    orphan_slacks, status).  solver is a _HighsResult façade; flow/cons/orphan
    are dicts of similar façades.  Returns None on subprocess failure.
    """
    import pickle, tempfile, subprocess
    payload = {
        "variants": variants,
        "lp_produced": list(lp_produced),
        "lp_consumed": list(lp_consumed),
        "per_good_eps": per_good_eps,
        "default_eps": default_eps,
        "disposal_goods": list(disposal_goods),
        "critical_orphan_goods": list(critical_orphan_goods),
        "production_targets": PRODUCTION_TARGETS,
    }
    fin = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
    fin.close()
    fout_path = fin.name + ".out"
    try:
        with open(fin.name, "wb") as f:
            pickle.dump(payload, f)
        helper = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "_highs_helper.py")
        r = subprocess.run(
            [sys.executable, helper, fin.name, fout_path],
            capture_output=True, timeout=timeout,
        )
        if r.returncode != 0 or not os.path.exists(fout_path):
            err_file = fout_path + ".err"
            if os.path.exists(err_file):
                with open(err_file) as f:
                    print(f"  [HIGHS subprocess] error:\n{f.read()}")
                try: os.unlink(err_file)
                except OSError: pass
            else:
                print(f"  [HIGHS subprocess] rc={r.returncode}, no output file")
            return None
        with open(fout_path, "rb") as f:
            out = pickle.load(f)
    finally:
        for p in (fin.name, fout_path):
            try: os.unlink(p)
            except OSError: pass

    status = out["status"]
    obj_val = out["obj"]
    solver = _HighsResult(obj_val if obj_val is not None else 0.0,
                          n_vars=out.get("n_vars", 0),
                          n_cons=out.get("n_cons", 0))
    flow = {vid: _HighsResult._Var(v) for vid, v in out["flows"].items()}
    cons = {g: _HighsResult._Cons(cd["dual"], cd["lb"], cd["ub"])
            for g, cd in out["cons_data"].items()}
    orph = {g: _HighsResult._Var(v) for g, v in out["orphan_slacks"].items()}
    # Pad flow/cons/orph for every variant/good so downstream lookups don't KeyError
    # — the subprocess only emits non-zero entries when infeasible, but parent code
    # expects a complete dict.  Use 0/None for missing values.
    for v in variants:
        flow.setdefault(v.var_id, _HighsResult._Var(0.0))
    return solver, flow, cons, orph, status


def _compute_forcing_risk(net, lp_produced, lp_consumed):
    """No-consumer goods that NEED a disposal slack: those with ≥1 JOINT producer (a recipe
    that also NET-produces a consumed good).  A strict pin (net=0 or net=ε) caps every NET
    producer of a no-consumer good; capping a joint producer would starve its consumed
    co-product → infeasible, so those goods get a slack.  Dead-end-only no-consumer goods (no
    joint producer) are safe with a strict pin — their dead-end producer just runs to the
    target (0 at net=0).  Uses NET coefficients, so a catalyst recipe that consumes==produces
    a good (e.g. dig-site creatures, *-turd) is correctly NOT counted as that good's producer.

    The same set is used by the main LP and by both Phase-1 detectors, so Phase-1 stays a
    faithful relaxation of the main LP (it must model dead-end-only goods at net=0 exactly as
    the main LP does — otherwise it would think a dead-end CONSUMER can run and absorb a
    surplus that the main LP actually forces to zero).
    """
    joint_vids = {vid for g in lp_consumed for vid, c in net[g].items() if c > 0}
    forcing = set()
    for g, coeffs in net.items():
        if (g in lp_produced and g not in lp_consumed and not g.startswith("_")
                and g not in PRODUCTION_TARGETS
                and any(vid in joint_vids for vid, c in coeffs.items() if c > 0)):
            forcing.add(g)
    return forcing


def _do_build_and_solve(variants, lp_produced, lp_consumed, per_good_eps, default_eps,
                        verbose=True,
                        disposal_goods: set[str] | frozenset[str] = frozenset(),
                        allow_highs_fallback=True,
                        critical_orphan_goods: set[str] | frozenset[str] = frozenset(),
                        glop_params: str | None = None):
    """One LP build+solve pass.  Internal helper — `build_and_solve` is the entry point.

    per_good_eps: dict mapping good_name → ε override.
      • If a good is in this dict, its ε is taken from here.
      • If a good is NOT in this dict, default_eps is used (=0 disables ε-targeting).
      • An entry with value 0 means "skip ε-targeting for this good" (demoted).

    disposal_goods: frozenset of balanced goods to treat as pure byproducts (net >= 0).
      Used when the main LP is infeasible due to unavoidable byproduct production surplus:
      the Phase-1 LP identifies these goods and build_and_solve retries with them relaxed.

    critical_orphan_goods: set of goods that are orphan inputs but on the critical path
      to PRODUCTION_TARGETS.  These use ORPHAN_PENALTY/100 instead of full ORPHAN_PENALTY
      to avoid extreme objective coefficient ratios causing GLOP ABNORMAL.
    """
    solver_name = os.environ.get("PYANO_LP_SOLVER", "GLOP").strip()
    solver = pywraplp.Solver.CreateSolver(solver_name)
    if solver is None:
        raise RuntimeError(f"OR-Tools doesn't recognize solver name {solver_name!r}")
    if solver_name == "GLOP":
        # Dual simplex handles this LP's basis condition (~3.6e+12) reliably for the
        # original variant set.  With mining recipes for mega-farm fluids enabled
        # (mova/native-flora/kicalk/...), dual simplex sometimes returns IMPRECISE
        # → ABNORMAL on the final post-perturbation residual check while primal
        # simplex solves cleanly.  Default to primal; allow override via env var
        # PYANO_GLOP_PARAMS for cases where dual is preferable.
        #
        # dual_feasibility_tolerance / solution_feasibility_tolerance: 1e-5 (default 1e-7).
        # Relaxed because GLOP otherwise flags IMPRECISE → ABNORMAL on TURD configurations
        # where the unperturbed dual residual sits between 1e-7 and 1e-6.  Empirically the
        # resulting objective matches the strict-tolerance solve to 11 digits, so solution
        # quality is unaffected; we just stop GLOP from gratuitously rejecting valid optima
        # AND let GLOP detect true infeasibility (e.g. korlex-upgrade=nx-heat-pump in
        # PyHardMode) instead of hitting numerical limits before reaching that conclusion.
        # Keeping primal_feasibility_tolerance at default — relaxing it caused regressions.
        # `glop_params` (caller override) lets ε-pinning passes request DUAL simplex: GLOP's
        # primal simplex is numerically unstable on the mass of tight ε-equality rows and
        # falsely reports INFEASIBLE (verified hmpb L11 — dual solves the identical LP), the
        # mirror image of why the no-ε main LP defaults to primal (dual ABNORMALs there).
        default_params = glop_params or ("use_dual_simplex: false; "
                                         "dual_feasibility_tolerance: 1e-5; "
                                         "solution_feasibility_tolerance: 1e-4")
        # NB: `basis_refactorization_period: 16` (refactor the basis LU more often) was tested
        # here as a general drift-resistance lever — it fixes PRIMAL's false-INFEASIBLE on the
        # tight ε system, but gives NO sweep benefit because the ε passes use DUAL simplex
        # (which avoids that failure) and refactor↓ doesn't touch dual's IMPRECISE→ABNORMAL;
        # net +1.7% time, 11→11 escalation events.  Not adopted.  See [[factorio-lp-glop-refactorization]].
        if verbose:
            default_params += "; log_search_progress: true"
        # Env var still wins (the ABNORMAL escalation cascade sets it).
        params = os.environ.get("PYANO_GLOP_PARAMS", default_params)
        if params:
            solver.SetSolverSpecificParametersAsString(params)
    inf = solver.infinity()
    flow = {v.var_id: solver.NumVar(0.0, inf, v.var_id) for v in variants}

    n_orphan = n_byprod = n_eps_balanced = n_balanced = n_disposal = 0
    orphan_list = []
    orphan_slacks = {}
    disposal_slacks = {}
    constraints = {}
    split_info = {}   # good → {tau, n_big, n_small, z_var, big_cons, small_cons}

    net = _build_net(variants)

    # Which no-consumer goods NEED a disposal slack (forcing-risk: ≥1 joint producer).  Shared
    # with both Phase-1 detectors so they stay faithful relaxations.  Balanced-good surplus is
    # handled separately by _find_phase1_surplus_goods_detailed.
    forcing_risk = _compute_forcing_risk(net, lp_produced, lp_consumed)

    for good, coeffs in net.items():
        is_orphan = False
        is_disposal = False
        # Resolve per-good ε.  Underscore-prefixed virtual goods and PRODUCTION_TARGETS
        # never receive ε-targeting.
        if good.startswith("_") or good in PRODUCTION_TARGETS:
            eps = 0
        else:
            eps = per_good_eps.get(good, default_eps)
        if good in PRODUCTION_TARGETS:
            lb, ub = PRODUCTION_TARGETS[good], inf
        elif good not in lp_produced:
            # No producer: orphan input.  Phantom supply penalised at ORPHAN_PENALTY.
            # Applies to synthetic goods too (e.g. a fuel group consumed by a burner
            # that has no available fuel — last-resort phantom fuel, never free).
            lb, ub = 0.0, inf
            n_orphan += 1
            orphan_list.append(good)
            is_orphan = True
        elif good.startswith("_"):
            # Synthetic connector good (fuel groups, etc.): NOT a physical item — it
            # only links fuel producers to fuel consumers.  Must balance exactly
            # (net=0); "energy produced that no machine burns" is meaningless.  This
            # is the load-bearing guard against free disposal of a *constrained* good:
            # without it, a balanced good like coke could be dumped at no cost by
            # converting it into a fuel group that has no burner (the group would be
            # classed as a pure byproduct → ub=inf).  With net=0 the conversion variant
            # can only run up to genuine burner demand.  Phase-1 makes the same
            # assumption (see _find_phase1_surplus_goods_detailed), so this keeps the
            # main LP consistent with the relaxation detector.
            lb, ub = 0.0, 0.0
            n_balanced += 1
        elif good in disposal_goods:
            # Balanced good identified by Phase-1 as having unavoidable production
            # surplus.  Keep the equality constraint (lb=ub=0) and add a slack column
            # `sd >= 0` with -1 coefficient, so the LP can absorb the surplus through
            # `sd` instead of failing.  Objective gets DISPOSAL_PENALTY * sd, so the
            # main LP overproduces these goods only as much as constraints actually
            # require — never gratuitously, never preferring free disposal over a
            # real recycling chain.
            lb, ub = 0.0, 0.0
            is_disposal = True
            n_disposal += 1
        elif good not in lp_consumed:
            # No-consumer (pure-byproduct) good — single principled scheme for both modes.
            # Pin it at net=0 (or ε in --epsilon mode, so it gets a shadow price), and add a
            # DISPOSAL_PENALTY slack ONLY for forcing-risk goods (≥1 joint producer): a strict
            # pin caps that joint recipe at target/coeff and starves its consumed co-product →
            # PRIMAL_INFEASIBLE (the "Forcing/ImpliedFree constraint" failure, verified at
            # hmpb L9).  The slack lets the recipe overproduce the byproduct (disposed at
            # DISPOSAL_PENALTY) while the pin still prices/closes it.  Dead-end-only no-consumer
            # goods (≈368/375) need NO slack — their dead-end producer satisfies the strict pin
            # harmlessly (forced to 0 at net=0, equivalent to the retired dead-end prune; to ε
            # at net=ε).  This closes the free-sink leak (overproduction always costs 100k) AND
            # lets --epsilon price every pure byproduct, with ≈4-7 slack columns instead of 375.
            lb, ub = (eps, eps) if eps > 0 else (0.0, 0.0)
            if good in forcing_risk:
                is_disposal = True
                n_byprod += 1          # forcing-risk no-consumer goods get a disposal slack
            elif eps > 0:
                n_eps_balanced += 1     # dead-end-only: strict ε-pin (no slack), like balanced
            else:
                n_balanced += 1
        else:
            # Balanced (producers + consumers): forced net = 0 (ε in ε-mode), NO slack —
            # Pyanodons forced-reprocessing model.  Phase-1 relaxes genuinely-unbalanceable
            # balanced goods via the `disposal_goods` branch above; anything it hasn't
            # relaxed must balance exactly.
            if eps > 0:
                lb, ub = eps, eps
                n_eps_balanced += 1
            else:
                lb, ub = 0.0, 0.0
                n_balanced += 1

        # Row-split for high-dynamic-range goods (electricity).  Replace the single
        # constraint with two rows joined by a free auxiliary variable z:
        #   <good>_big:   Σ_{|c|≥τ} c·x + z = 0          (always balanced)
        #   <good>_small: Σ_{|c|<τ} c·x − z = (lb, ub)   (inherits original bounds)
        # Sum reproduces the original constraint; z is free so the two rows are
        # equivalent to the original LP but each row has ~√(max/min) tighter
        # internal coefficient ratio.  Skipped for orphan goods (slack column lives
        # on the original row) and goods with too few non-zero coefficients.
        if good in ROW_SPLIT_GOODS and not is_orphan and len(coeffs) > 10:
            abs_vals = [abs(c) for c in coeffs.values() if c != 0]
            cmin, cmax = min(abs_vals), max(abs_vals)
            tau = math.sqrt(cmin * cmax)
            big_coeffs   = {vid: c for vid, c in coeffs.items() if abs(c) >= tau}
            small_coeffs = {vid: c for vid, c in coeffs.items() if abs(c) <  tau}
            z = solver.NumVar(-inf, inf, f"_split_z_{good}")
            big   = solver.Constraint(0.0, 0.0,     f"{good}_big")
            small = solver.Constraint(lb,  ub,      f"{good}_small")
            for vid, c in big_coeffs.items():
                big.SetCoefficient(flow[vid], c)
            for vid, c in small_coeffs.items():
                small.SetCoefficient(flow[vid], c)
            big.SetCoefficient(z, 1.0)
            small.SetCoefficient(z, -1.0)
            split_info[good] = {
                "tau": tau, "cmin": cmin, "cmax": cmax,
                "n_big": len(big_coeffs), "n_small": len(small_coeffs),
                "z_var": z, "big_cons": big, "small_cons": small,
                "lb": lb, "ub": ub,
            }
            # constraints[good] points at the small row so shadow_price lookups
            # via the original good name keep working; the big row's dual equals
            # the small row's dual at any optimum (free-z reduced-cost identity).
            constraints[good] = small
            continue

        cons = solver.Constraint(lb, ub, good)
        for var_id, c in coeffs.items():
            cons.SetCoefficient(flow[var_id], c)
        if is_orphan:
            slack = solver.NumVar(0.0, inf, f"_orphan_{good}")
            cons.SetCoefficient(slack, 1.0)   # +1: phantom supply (deficit absorber)
            orphan_slacks[good] = slack
        if is_disposal:
            slack = solver.NumVar(0.0, inf, f"_disposal_{good}")
            cons.SetCoefficient(slack, -1.0)  # -1: phantom disposal (surplus absorber)
            disposal_slacks[good] = slack
        constraints[good] = cons

    obj = solver.Objective()
    # _CONSOLIDATION_EXTRA_OBJ adds a per-recipe consolidation penalty on top of v.obj when set
    # (None on every non-consolidate path).  v.obj itself is left pristine, so cost-breakdown
    # reporting (cost_* fields, obj_share) reflects real cost, not the penalty.
    _extra = _CONSOLIDATION_EXTRA_OBJ
    for v in variants:
        coeff = v.obj if _extra is None else v.obj + _extra.get(v.var_id, 0.0)
        obj.SetCoefficient(flow[v.var_id], coeff)
    for good, slack in orphan_slacks.items():
        # All orphan slack columns get the same high penalty.  The historical
        # /100 discount for "critical-path" orphans was a numerical workaround
        # for GLOP ABNORMAL on extreme objective ranges; with the ABNORMAL retry
        # path now handling tolerance issues, the discount masked rather than
        # avoided real costs.
        obj.SetCoefficient(slack, ORPHAN_PENALTY)
    for good, slack in disposal_slacks.items():
        # Symmetric to the orphan slack: phantom-disposal penalty so the main LP
        # overproduces a disposal-relaxed good only as much as Phase-1 proved is
        # structurally necessary, never more.
        obj.SetCoefficient(slack, DISPOSAL_PENALTY)
    obj.SetMinimization()
    status = solver.Solve()

    if verbose:
        # n_byprod = no-consumer goods on penalised disposal; n_disposal = Phase-1-relaxed
        # balanced goods (also penalised disposal).  Both are overproduced/unbalanced.
        disp_tag = (f"  |  No-consumer disposal: {n_byprod:4d}"
                    + (f"  |  Phase-1 relaxed: {n_disposal:3d}" if n_disposal else ""))
        if n_eps_balanced > 0:
            print(f"  Orphan: {n_orphan:4d}  |  Balanced: {n_balanced+n_eps_balanced:4d} "
                  f"({n_eps_balanced} ε-pinned){disp_tag}")
        else:
            print(f"  Orphan: {n_orphan:4d}  |  Balanced: {n_balanced:4d}  (no ε){disp_tag}")
        for good, info in split_info.items():
            print(f"  Row split [{good}]: τ={info['tau']:.3g} MJ/run  "
                  f"big={info['n_big']} (≥τ)  small={info['n_small']} (<τ)  "
                  f"coeff range [{info['cmin']:.3g}, {info['cmax']:.3g}]")
        print(f"  Status: {STATUS_MAP.get(status, 'UNKNOWN')}  "
              f"Objective: {solver.Objective().Value():.4f}")

    # HIGHS fallback: GLOP occasionally reports ABNORMAL on configurations where the
    # cost perturbation slightly exceeds tolerance.  HIGHS handles those cleanly but is
    # ~60s/solve.  Gated by HIGHS_FALLBACK so the TURD search (which just discards
    # ABNORMAL trials as "skip") doesn't pay the HIGHS cost.  Only fire when we
    # ourselves were GLOP (the recursive _highs_in_process call sets
    # PYANO_LP_SOLVER=HIGHS, so this branch is skipped on the inner solve).
    # NOTE: OR-Tools' HIGHS bridge returns wrong dual_value() / reduced_cost() — see
    # [[factorio-ortools-quirks]].  We mark the solver `_used_highs=True` so downstream
    # writers can drop shadow_prices.json / reduced_costs.json to avoid confusion.
    if (HIGHS_FALLBACK and allow_highs_fallback
            and status == pywraplp.Solver.ABNORMAL
            and solver_name == "GLOP"
            and os.environ.get("PYANO_LP_SOLVER", "GLOP").upper() == "GLOP"):
        print(f"  [HIGHS fallback] GLOP ABNORMAL → retrying with HIGHS subprocess...")
        hi = _highs_subprocess(variants, lp_produced, lp_consumed,
                               per_good_eps=per_good_eps, default_eps=default_eps,
                               disposal_goods=disposal_goods,
                               critical_orphan_goods=critical_orphan_goods)
        if hi is not None:
            hi_solver, hi_flow, hi_cons, hi_orph, hi_status = hi
            hi_obj = (hi_solver.Objective().Value() if hi_status in (
                pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE) else None)
            print(f"  [HIGHS fallback] result: {STATUS_MAP.get(hi_status, 'UNKNOWN')}"
                  + (f"  Objective: {hi_obj:.4f}" if hi_obj is not None else ""))
            hi_solver._split_info = split_info
            hi_solver._used_highs = True
            return hi_solver, hi_flow, hi_cons, hi_orph, hi_status
        print(f"  [HIGHS fallback] subprocess failed — returning original GLOP ABNORMAL")

    # Stash split info on the solver for downstream sanity checks (anomalies.txt).
    solver._split_info = split_info
    # Stash disposal slacks so write_outputs can report which goods actually had
    # nonzero overproduction (analogous to orphan_slacks reporting).
    solver._disposal_slacks = disposal_slacks
    # Also flag _used_highs for primary-HIGHS path (PYANO_LP_SOLVER=HIGHS), since
    # its duals are equally wrong and should be suppressed in the output JSON.
    solver._used_highs = (solver_name != "GLOP")
    return solver, flow, constraints, orphan_slacks, status


def _build_net(variants):
    """Build the signed coefficient dict: good → {var_id → net_amt}."""
    net = defaultdict(lambda: defaultdict(float))
    for v in variants:
        for good, amt in v.outputs.items():
            net[good][v.var_id] += amt
        for good, amt in v.inputs.items():
            net[good][v.var_id] -= amt
    return net


def _filter_orphan_consumers(variants):
    """Drop variants that consume goods with no producer, iterated to fixpoint.

    Returns (kept_variants, dropped_variants, orphan_goods).  An orphan good is one
    that appears as an input but no variant produces it — keeping such variants
    would either make the LP infeasible (without slack) or require a high-penalty
    slack column that widens the objective dynamic range.  PRODUCTION_TARGETS are
    never considered orphan (they are produced by definition of the LP goal).

    Critical variants — those backward-reachable from PRODUCTION_TARGETS — are
    exempt from the cascade.  Their orphan inputs become LP orphan-slack variables
    (penalised at ORPHAN_PENALTY/unit) rather than causing the LP's production
    targets to become unachievable.  This handles raw resources that have no recipe
    in the data (e.g. rich-biocrud from PyAlienLife creature harvesting) without
    breaking science-pack production chains.
    """
    # Step 1: Run the standard cascade filter (no critical-path exemption).
    kept = list(variants)
    dropped_std = []
    all_orphans = set()
    while True:
        produced = set()
        for v in kept:
            for g, amt in v.outputs.items():
                if amt > 0:
                    produced.add(g)
        orphans_this_pass = set()
        for v in kept:
            for g, amt in v.inputs.items():
                if amt > 0 and g not in produced and g not in PRODUCTION_TARGETS:
                    orphans_this_pass.add(g)
        if not orphans_this_pass:
            break
        all_orphans |= orphans_this_pass
        new_kept, new_dropped = [], []
        for v in kept:
            if any(g in orphans_this_pass and amt > 0 for g, amt in v.inputs.items()):
                new_dropped.append(v)
            else:
                new_kept.append(v)
        dropped_std.extend(new_dropped)
        if len(new_kept) == len(kept):
            break
        kept = new_kept

    # Step 2: Check if any PRODUCTION_TARGET lost all its producers.
    # If the standard filter leaves every production target achievable, we're done —
    # no critical-path exemption is needed (this is the common case at lower levels).
    produced_after_std = set()
    for v in kept:
        for g, amt in v.outputs.items():
            if amt > 0:
                produced_after_std.add(g)
    unachievable = {g for g in PRODUCTION_TARGETS if g not in produced_after_std}

    if not unachievable:
        return kept, dropped_std, sorted(all_orphans), set()

    # Step 3: Some production targets are unachievable — restore the dropped variants
    # that are on the backward-reachable path from those targets, using a reduced
    # orphan penalty (ORPHAN_PENALTY / 100) instead of 100k to avoid GLOP ABNORMAL.
    # Only variants NOT already in `kept` are candidates.
    by_output_all: dict = {}
    for v in variants:
        for g, amt in v.outputs.items():
            if amt > 0:
                by_output_all.setdefault(g, []).append(v)

    critical_ids: set = set()
    visited: set = set(unachievable)
    queue: list = list(unachievable)
    while queue:
        good = queue.pop()
        for v in by_output_all.get(good, []):
            if v.var_id not in critical_ids:
                critical_ids.add(v.var_id)
                for inp, amt in v.inputs.items():
                    if amt > 0 and inp not in visited:
                        visited.add(inp)
                        queue.append(inp)

    # Re-add only the dropped variants that are on the critical path.
    restored = [v for v in dropped_std if v.var_id in critical_ids]
    kept = kept + restored
    # Remove restored variants from dropped list.
    restored_ids = {v.var_id for v in restored}
    dropped = [v for v in dropped_std if v.var_id not in restored_ids]

    # Step 4: Compute the final set of critical-path orphan goods (inputs of restored
    # variants that have no producer in the full kept set).  These get the reduced penalty.
    produced_final = set()
    for v in kept:
        for g, amt in v.outputs.items():
            if amt > 0:
                produced_final.add(g)
    critical_orphan_goods: set = set()
    for v in restored:
        for g, amt in v.inputs.items():
            if amt > 0 and g not in produced_final and g not in PRODUCTION_TARGETS:
                critical_orphan_goods.add(g)

    return kept, dropped, sorted(all_orphans), critical_orphan_goods


def _filter_pure_byproduct_producers(variants):
    """Drop variants whose every output is a pure byproduct, iterated to fixpoint.

    A pure byproduct is a good that no kept variant consumes and that is not a
    PRODUCTION_TARGET.  This is the forward mirror of _filter_orphan_consumers:
    instead of removing variants that CONSUME a good with no producer, it removes
    variants that only PRODUCE goods with no consumer (dead-end producers), then
    cascades upward — once a dead-end producer is gone, its inputs may lose their
    last consumer and become pure byproducts themselves, so their producers go too.

    Why this closes the free-sink leak: a recipe whose sole purpose is to convert a
    constrained good into a no-consumer byproduct (e.g. hotair-casting-niobium-pipe-
    underground → niobium-pipe-to-ground, which the LP runs only to dump hot-air) has
    all-dead output → it is removed, so the constrained good can no longer be dumped
    through it.  Unlike net=0-hard this only DELETES columns (shrinks the LP, helps
    conditioning) and never adds tight equality rows, so GLOP stays stable.

    Kept regardless:
      • variants with NO outputs (costed void sinks: pyvoid / tailings-pond) — these
        are legitimate disposal, not dead-end production.
      • joint-production byproducts — a recipe whose OTHER outputs are still consumed
        (e.g. carbolic-oil produced alongside needed ash) stays; those byproducts are
        unavoidable and remain free-disposed (a much smaller residual leak).

    Returns (kept_variants, dropped_variants, removed_goods).
    """
    kept = list(variants)
    dropped = []
    removed_goods: set = set()
    while True:
        consumed = set()
        for v in kept:
            for g, amt in v.inputs.items():
                if amt > 0:
                    consumed.add(g)
        new_kept, new_dropped = [], []
        for v in kept:
            outs = [g for g, amt in v.outputs.items() if amt > 0]
            if outs and all(g not in consumed and g not in PRODUCTION_TARGETS for g in outs):
                new_dropped.append(v)
                removed_goods.update(outs)
            else:
                new_kept.append(v)
        if not new_dropped:
            break
        dropped.extend(new_dropped)
        kept = new_kept
    return kept, dropped, sorted(removed_goods)


def _find_eps_infeasible_goods(net, lp_produced, lp_consumed):
    """Find balanced goods that cannot receive epsilon constraints without causing LP infeasibility.

    Root cause: fluid-handling technology unlocks barrel/canister recipes for every fluid, but
    at early science levels those fluids have no real producers or consumers — only the barrel
    fill/empty and canister fill/empty recipes exist (plus virtual LP constructs like fuel-group
    sinks and tailings-pond overflow voids).  With eps targeting both the fluid AND its
    container items are forced to have a small positive net flow simultaneously, which is
    impossible: the only operations are exact inverses of each other.

    Algorithm (structural fixed-point, no LP):
      1. Seed: collect all balanced goods whose every PRODUCING variant (positive coefficient
         in net[G]) is a container recipe (barrel/canister fill or empty) or a virtual LP
         construct (_fuel_group_*, tailings-pond).  Using producing variants only handles the
         case where a TURD adds a non-container recipe that CONSUMES the good (e.g. refsyngas
         gaining a moondrop recipe that uses it as fuel) — such a good still has no real
         producer and must remain excluded.
      2. Propagate: repeatedly drop G from the candidate set if G has a producing variant V
         where all balanced goods consumed by V are NOT in the candidate set.  Only consumed
         goods matter: an input being stranded blocks the recipe; a co-produced good being
         stranded does not.  This handles barrel items like acetylene-barrel: its fill variant
         produces acetylene-barrel and consumes acetylene (non-stranded, has gasifier) and
         empty-barrel (non-stranded, craftable), so acetylene-barrel is removable.
      3. The fixed point is the maximal self-consistent set of "stranded" goods.

    Returns the set of good names to exclude from epsilon targeting (→ lb=ub=0 in main LP).
    """
    balanced = {g for g in net if g in lp_produced and g in lp_consumed
                and not g.startswith("_") and g not in PRODUCTION_TARGETS}
    if not balanced:
        return set()

    def _is_container_or_virtual(vid):
        recipe = vid.split("|")[0]
        return (vid.startswith("_") or                    # fuel groups, other virtual
                "barrel"  in recipe or                    # barrel fill/empty
                "canister" in recipe or                   # canister fill/empty
                vid.startswith("tailings-pond-overflow-")) # tailings-pond void

    # variant → set of balanced goods that reference it (for neighbour lookup)
    vid_to_balanced = defaultdict(set)
    for g in balanced:
        for vid in net[g]:
            vid_to_balanced[vid].add(g)

    # Step 1: seed with goods whose every PRODUCING variant is container/virtual.
    #   A producing variant for G is one with a positive coefficient in net[G].
    #   Using only producing variants (not all variants) correctly handles goods
    #   like refsyngas that gain a TURD recipe which CONSUMES them (non-container
    #   consumer) but still have no non-container PRODUCER.
    stranded = {g for g in balanced
                if all(_is_container_or_virtual(v)
                       for v, c in net[g].items() if c > 0)}

    # Step 2: propagate — remove G from stranded if G has a PRODUCING variant V
    #   where every balanced good CONSUMED by V is NOT stranded.
    #   "Producing" means net[g][vid] > 0.  Only consumed goods matter because
    #   an input being stranded blocks the recipe; other produced goods being
    #   stranded does not (they're additional outputs, not requirements).
    #   Example: acetylene-barrel's fill variant produces acetylene-barrel and
    #   consumes acetylene (non-stranded, has gasifier) + empty-barrel (non-
    #   stranded, craftable) → acetylene-barrel can be removed.
    #   Xenon-barrel's fill variant consumes xenon-gas which IS stranded →
    #   xenon-barrel cannot be removed.
    changed = True
    while changed:
        changed = False
        remove = set()
        for g in stranded:
            for vid, coeff_g in net[g].items():
                if coeff_g <= 0:
                    continue  # this variant doesn't produce g, skip
                # V produces g; check whether all balanced goods consumed by V are non-stranded
                feasible = True
                for g2 in vid_to_balanced[vid]:
                    if g2 == g:
                        continue
                    if net[g2][vid] < 0 and g2 in stranded:
                        feasible = False
                        break
                if feasible:
                    remove.add(g)
                    break
        if remove:
            stranded -= remove
            changed = True

    return stranded


def _detect_barrel_form_goods(net):
    """Identify goods whose only producers are barrel-machine or canister-machine
    recipes (i.e. the barreled/canistered fluid forms).

    These goods participate in closed fill/empty inverse-recipe cycles.  With
    deficit slack allowed in Phase-1, the LP exploits the cycle as a "magic
    supplier": running empty-X-barrel without X-barrel being produced upstream.
    This produces a misleading bottleneck identification (e.g. crude-enzyme-barrel
    flagged as surplus when the real byproducts are downstream).

    Returns the set of good names where deficit slack should be disallowed in
    Phase-1.  The exact same constraint type (`[0, 0]` with only surplus slack)
    forces the LP to use legitimate upstream production for the barrel cycle.
    """
    barrel_forms = set()
    for g, coeffs in net.items():
        producers = [vid for vid, c in coeffs.items() if c > 0]
        if not producers:
            continue
        if all("barrel-machine" in vid or "canister-machine" in vid for vid in producers):
            barrel_forms.add(g)
    return barrel_forms


def _find_phase1_surplus_goods_detailed(net, lp_produced, lp_consumed):
    """Identify balanced goods with unavoidable production surplus (joint-production
    byproducts that have a nominal consumer but can't be fully consumed at the
    requested production-target rate).

    Phase-1 LP per balanced good g (with sn >= 0):
        Σ outputs − Σ inputs − sn = 0        (i.e. production − consumption = sn)
        objective: minimize Σ sn

    No deficit-absorber slack (`sp`): adding one would let Phase-1 "succeed" by
    materialising phantom supply, masking real chain breakages.  Without `sp`:
      • Phase-1 OPTIMAL, sn[g] > 0 → unavoidable surplus → relax g to net >= 0
        in the main LP (caller adds to `disposal_goods`).
      • Phase-1 INFEASIBLE → production targets are unreachable even with infinite
        free disposal on every balanced good — a real recipe-chain breakage that
        no slack relaxation can paper over.  Caller can report this as a
        diagnostic (which recipes are missing? wrong accessibility flag? etc.).

    Iterates the outer loop because relaxing one surplus good can free recipe
    choices that reveal additional surpluses elsewhere.

    Returns frozenset of goods to relax to net >= 0 in the main LP.
    """
    THRESHOLD = 1e-6
    disposal = set()
    # Sorted only for REPRODUCIBILITY (deterministic objective run-to-run) — it is NOT the
    # stability fix.  Iterating an unordered set made the build order hash-seed-dependent, which
    # only mattered because the PRIMAL path was unstable on this LP (see the dual-simplex note
    # below); the real fix is dual simplex, which solves it correctly for EVERY order.
    all_vids = sorted({vid for g in net for vid in net[g]})
    forcing_risk = _compute_forcing_risk(net, lp_produced, lp_consumed)

    for _ in range(len(net)):
        phase1 = pywraplp.Solver.CreateSolver("GLOP")
        if phase1 is None:
            break
        # Match main-LP GLOP tolerances.  GLOP's defaults (dual=1e-7, primal=1e-7)
        # are too tight for the wide coefficient range in Phase-1 (fuel-group MJ
        # coefficients in 10^4 + recipe ratios in 10^0), so default presolve
        # sometimes mis-detects feasible LPs as INFEASIBLE_OR_UNBOUNDED.  The main
        # LP uses these looser tolerances for the same reason.
        # DUAL simplex — the actual stability fix (order-INDEPENDENT, verified OPTIMAL with
        # identical objective across all PYTHONHASHSEEDs).  Root cause (found by bisection):
        # spoilage cycles like wood-seeds ↔ wood-seedling (botanical-nursery makes seedlings
        # from seeds; spoilage rots seedlings back into seeds) put each cycle recipe in exactly
        # two net=0 rows — DOUBLETON columns — which GLOP's PRIMAL `ImpliedFreePreprocessor`
        # substitutes out; with the `sn` slacks on both goods and the wide coefficient range
        # (~1e6) that substitution is ill-conditioned → false PRIMAL_INFEASIBLE/ABNORMAL on some
        # orderings.  Dual simplex doesn't take that substitution path and solves the identical
        # LP correctly (the main no-ε LP keeps primal — it has no `sn` slacks, so no doubletons).
        phase1.SetSolverSpecificParametersAsString(
            "use_dual_simplex: true; "
            "dual_feasibility_tolerance: 1e-5; solution_feasibility_tolerance: 1e-4")
        inf = phase1.infinity()
        flow = {vid: phase1.NumVar(0.0, inf, vid) for vid in all_vids}

        obj = phase1.Objective()
        obj.SetMinimization()
        slack_neg = {}   # sn: surplus absorber

        for g, coeffs in net.items():
            if g in PRODUCTION_TARGETS:
                con = phase1.Constraint(PRODUCTION_TARGETS[g], inf, g)
            elif g not in lp_produced:
                con = phase1.Constraint(-inf, inf, g)
            elif g in disposal:
                # Already flagged for relaxation: free disposal so the next iteration
                # can surface further surpluses unlocked by relaxing this one.
                con = phase1.Constraint(0.0, inf, g)
            elif g.startswith("_"):
                # Synthetic LP good (fuel groups, …): main LP pins ALL of them at net=0
                # (no slack), so mirror that here — no free disposal (which would let Phase-1
                # hide a real-good surplus through meaningless synthetic disposal), no sn.
                con = phase1.Constraint(0.0, 0.0, g)
            elif g not in lp_consumed and g in forcing_risk:
                # Forcing-risk no-consumer good: the main LP gives it a disposal slack, so it
                # can overproduce freely → model as free disposal (net>=0), no sn detector
                # (moving it into disposal_goods would re-pin it at net=0 and drop its ε price).
                con = phase1.Constraint(0.0, inf, g)
            else:
                # Balanced good, OR a dead-end-only no-consumer good.  Both get an sn detector:
                # net − sn = 0 (so net ≥ 0, with sn penalised in the objective).  For a balanced
                # good, sn>0 flags genuine surplus.  For a dead-end-only no-consumer good (e.g.
                # the waste output of a dead-end CONSUMER like meat→waste), the sn lets that
                # consumer run only at the cost of sn — so the minimiser surfaces the food-chain
                # surplus as either the balanced input OR the waste byproduct; whichever it
                # flags, the main LP's disposal_goods branch slacks it and becomes feasible.
                # NB: this must NOT be a strict net=0 pin — ~368 strict equality rows here
                # destabilise GLOP's preprocessor after the ε-pass dual-simplex solve (false
                # PRIMAL_INFEASIBLE → empty result).  The sn relaxation is the pre-refactor
                # keep-pure behaviour that was sweep-stable.
                sn = phase1.NumVar(0.0, inf, f"_sn_{g}")
                slack_neg[g] = sn
                obj.SetCoefficient(sn, 1.0)
                con = phase1.Constraint(0.0, 0.0, g)
                con.SetCoefficient(sn, -1.0)
            for vid, c in coeffs.items():
                if vid in flow:
                    con.SetCoefficient(flow[vid], c)

        status = phase1.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            # Phase-1 itself infeasible → main LP is structurally broken.
            break

        new_surplus = {g for g, sn in slack_neg.items() if sn.solution_value() > THRESHOLD}
        if not new_surplus:
            break   # fixed point reached
        disposal |= new_surplus

    return frozenset(disposal)


def _find_eps_phase1_exclusions(net, lp_produced, lp_consumed, disposal, eps):
    """Find balanced goods that need eps=0 due to eps-level ratio infeasibility.

    Runs an eps-aware Phase-1: balanced non-disposal goods get lb=ub=eps with slack.
    Goods with non-zero slack can't satisfy the eps constraint simultaneously with
    the rest of the system → they need eps=0 (returned for addition to
    eps_base_exclusions).  Iterates to a fixed point since excluding one good
    may allow others to satisfy their eps target.

    Returns frozenset of goods to add to eps_base_exclusions.  An empty result means
    eps-Phase-1 found no good that structurally needs ε=0 (either every good can reach ε,
    or — under GLOP flakiness on this tight system — its own LP failed); in both cases the
    caller treats a still-INFEASIBLE Pass-1 as numerical and falls back, letting the ε=0
    solve be the real arbiter.
    """
    THRESHOLD = 1e-6
    all_vids = sorted({vid for g in net for vid in net[g]})   # deterministic build order
    all_zeros: set = set()
    forcing_risk = _compute_forcing_risk(net, lp_produced, lp_consumed)

    for _ in range(len(net)):
        phase1 = pywraplp.Solver.CreateSolver("GLOP")
        if phase1 is None:
            break
        # Same loose tolerances as the main LP and main Phase-1 — eps-Phase-1 has
        # the additional ε pinning which can amplify numerical issues at default
        # tolerances.
        # DUAL simplex — the actual stability fix (order-INDEPENDENT, verified OPTIMAL with
        # identical objective across all PYTHONHASHSEEDs).  Root cause (found by bisection):
        # spoilage cycles like wood-seeds ↔ wood-seedling (botanical-nursery makes seedlings
        # from seeds; spoilage rots seedlings back into seeds) put each cycle recipe in exactly
        # two net=0 rows — DOUBLETON columns — which GLOP's PRIMAL `ImpliedFreePreprocessor`
        # substitutes out; with the `sn` slacks on both goods and the wide coefficient range
        # (~1e6) that substitution is ill-conditioned → false PRIMAL_INFEASIBLE/ABNORMAL on some
        # orderings.  Dual simplex doesn't take that substitution path and solves the identical
        # LP correctly (the main no-ε LP keeps primal — it has no `sn` slacks, so no doubletons).
        phase1.SetSolverSpecificParametersAsString(
            "use_dual_simplex: true; "
            "dual_feasibility_tolerance: 1e-5; solution_feasibility_tolerance: 1e-4")
        inf = phase1.infinity()
        flow = {vid: phase1.NumVar(0.0, inf, vid) for vid in all_vids}
        obj = phase1.Objective()
        obj.SetMinimization()
        slack: dict = {}

        for g, coeffs in net.items():
            if g.startswith("_"):
                continue
            if g in PRODUCTION_TARGETS:
                con = phase1.Constraint(PRODUCTION_TARGETS[g], inf, g)
            elif g not in lp_produced:
                con = phase1.Constraint(-inf, inf, g)
            elif g in disposal:
                con = phase1.Constraint(0.0, inf, g)
            elif g not in lp_consumed and g in forcing_risk:
                # Forcing-risk no-consumer good: the main LP's disposal slack lets it
                # overproduce, so it is never ε-infeasible (a joint byproduct CAN be forced
                # above ε, but the slack absorbs that) → free disposal, never flagged.  Must
                # NOT carry an sp+sn check, which could wrongly exclude it and drop its ε price.
                con = phase1.Constraint(0.0, inf, g)
            elif g in all_zeros:
                # Already identified as needing eps=0: exact net=0, no slack.
                con = phase1.Constraint(0.0, 0.0, g)
            else:
                sp = phase1.NumVar(0.0, inf, f"_sp_{g}")
                sn = phase1.NumVar(0.0, inf, f"_sn_{g}")
                slack[g] = (sp, sn)
                obj.SetCoefficient(sp, 1.0)
                obj.SetCoefficient(sn, 1.0)
                con = phase1.Constraint(eps, eps, g)
                con.SetCoefficient(sp,  1.0)
                con.SetCoefficient(sn, -1.0)
            for vid, c in coeffs.items():
                if vid in flow:
                    con.SetCoefficient(flow[vid], c)

        status = phase1.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            break

        new_zeros = {g for g, (sp, sn) in slack.items()
                     if sp.solution_value() > THRESHOLD or sn.solution_value() > THRESHOLD}
        if not new_zeros:
            break
        all_zeros |= new_zeros

    return frozenset(all_zeros)


def _consolidation_capital(v):
    """One-time build effort of a variant (logistics + size + modules + ports), matching
    pyano_planner's capital/operating split.  Excludes cost_raw (ongoing operating cost) so
    the consolidation penalty taxes *build* fragmentation, not throughput."""
    return v.cost_logistics + v.cost_size + v.cost_mods + v.cost_port


def _consolidation_extra_obj(variants, flow_vars, strength, delta_frac):
    """Build the per-variant consolidation penalty {var_id: extra_coeff} from a reference solve.

    Reweighted-L1 surrogate for a fixed charge per recipe: each recipe r is assigned a weight
    w_r = α/(a_r + δ) where a_r = Σ_{v∈r} flow_v · capital_v is its total build effort in the
    reference solution.  α and δ scale with the mean active-recipe capital so the knobs are
    unit-free.  A low-usage recipe (small a_r) gets a large w_r → its variants are taxed hard
    per unit of capital (≈α/δ·capital), strongly discouraging the LP from keeping it as its own
    little build; a heavily-used recipe gets w_r→0 → essentially free to scale up.  Penalty is
    grouped by recipe_name and applied to every variant of that recipe; infrastructure variants
    (recipe_name None — labs, fuel/temp conversions, script-gen, tailings-pond) are exempt.

    Returns (extra_obj, activity) where activity maps recipe_name → a_r (used for reporting)."""
    activity = defaultdict(float)
    for v in variants:
        if v.recipe_name is None:
            continue
        fv = flow_vars.get(v.var_id)
        if fv is None:
            continue
        f = fv.solution_value()
        if f > 1e-9:
            activity[v.recipe_name] += f * _consolidation_capital(v)
    active = [a for a in activity.values() if a > 1e-9]
    if not active:
        return {}, dict(activity)
    cap_mean = sum(active) / len(active)
    alpha = strength * cap_mean
    delta = max(delta_frac * cap_mean, 1e-12)
    extra = {}
    for v in variants:
        if v.recipe_name is None:
            continue
        cap = _consolidation_capital(v)
        if cap <= 0:
            continue
        a_r = activity.get(v.recipe_name, 0.0)
        extra[v.var_id] = (alpha / (a_r + delta)) * cap
    return extra, dict(activity)


def _solve_with_consolidation(variants, want_eps, critical_orphan_goods):
    """Solve, then re-solve with a per-recipe consolidation penalty (see _consolidation_extra_obj).

    Pass 0 (no penalty, no ε) measures each recipe's build effort.  Each subsequent pass taxes
    low-usage recipes and re-solves, so the LP shifts sliver production into fewer larger builds;
    weights are recomputed from the latest solve (reweighting).  The final pass carries ε if the
    caller asked for it.  The penalty is SOFT (objective-only, no constraint change), so the LP
    stays feasible — a recipe truly needed for byproduct balance survives, just at a cost.  On any
    failure we revert to the clean Pass-0 result.  Returns the usual build_and_solve 5-tuple."""
    global _CONSOLIDATION_EXTRA_OBJ
    print("\n[consolidate] Pass 0/{}: baseline solve (no penalty)...".format(CONSOLIDATION_ITERS))
    base = build_and_solve(variants, epsilon_targets=False,
                           critical_orphan_goods=critical_orphan_goods)
    if base[4] not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        print("[consolidate] baseline solve failed — skipping consolidation.")
        return base
    base_obj = base[0].Objective().Value()
    extra_obj, base_activity = _consolidation_extra_obj(
        variants, base[1], CONSOLIDATION_STRENGTH, CONSOLIDATION_DELTA_FRAC)
    if not extra_obj:
        print("[consolidate] no active recipes to penalise — keeping baseline.")
        return base

    result = base
    try:
        for i in range(CONSOLIDATION_ITERS):
            is_last = (i == CONSOLIDATION_ITERS - 1)
            print(f"[consolidate] Pass {i+1}/{CONSOLIDATION_ITERS}: penalised re-solve"
                  f"{' (+ε)' if (is_last and want_eps) else ''}...")
            _CONSOLIDATION_EXTRA_OBJ = extra_obj
            try:
                result = build_and_solve(variants, epsilon_targets=(want_eps and is_last),
                                         critical_orphan_goods=critical_orphan_goods)
            finally:
                _CONSOLIDATION_EXTRA_OBJ = None
            if result[4] not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
                print("[consolidate] penalised solve failed — reverting to baseline.")
                return base
            if not is_last:
                extra_obj, _ = _consolidation_extra_obj(
                    variants, result[1], CONSOLIDATION_STRENGTH, CONSOLIDATION_DELTA_FRAC)
    finally:
        _CONSOLIDATION_EXTRA_OBJ = None

    # Report: penalty-excluded real cost + how many distinct builds were consolidated away.
    solver, flow_vars = result[0], result[1]
    penalty_total = sum(extra_obj.get(vid, 0.0) * fv.solution_value()
                        for vid, fv in flow_vars.items())
    real_cost = solver.Objective().Value() - penalty_total
    _, final_activity = _consolidation_extra_obj(
        variants, flow_vars, CONSOLIDATION_STRENGTH, CONSOLIDATION_DELTA_FRAC)
    # "Build" = recipe carrying non-trivial capital (> 0.1% of an average build); slivers
    # squeezed below that are effectively gone even if the soft penalty leaves ε-flow.
    act0 = [a for a in base_activity.values() if a > 1e-9]
    floor = 1e-3 * (sum(act0) / len(act0)) if act0 else 0.0
    before = {r for r, a in base_activity.items() if a > floor}
    after = {r for r, a in final_activity.items() if a > floor}
    eliminated = sorted(before - after)
    premium = (real_cost - base_obj) / base_obj if base_obj else 0.0
    eps_note = "  (real cost still includes ε-inflation)" if want_eps else ""
    print(f"[consolidate] builds: {len(before)} → {len(after)} (−{len(before) - len(after)})   "
          f"real cost {base_obj:.2f} → {real_cost:.2f} ({premium:+.2%})   "
          f"penalty {penalty_total:.2f}{eps_note}")
    if eliminated:
        shown = ", ".join(eliminated[:12]) + (", …" if len(eliminated) > 12 else "")
        print(f"[consolidate] consolidated away ({len(eliminated)}): {shown}")
    solver._consolidation = {
        "strength":               CONSOLIDATION_STRENGTH,
        "delta_frac":             CONSOLIDATION_DELTA_FRAC,
        "iters":                  CONSOLIDATION_ITERS,
        "builds_before":          len(before),
        "builds_after":           len(after),
        "baseline_real_cost":     base_obj,
        "consolidated_real_cost": real_cost,
        "penalty_total":          penalty_total,
        "premium_pct":            100 * premium,
        "eliminated":             eliminated,
    }
    return result


def build_and_solve(variants, epsilon_targets=False,
                    eps_pass1=1e-4, eps_min=1e-7, target_inflation_per_good=1.0,
                    critical_orphan_goods: set[str] | frozenset[str] | None = None):
    """Build and solve the LP, returning (solver, flow_vars, constraints, orphan_slacks, status).

    epsilon_targets=False (default) → no ε-targets, single pass.  Used by TURD
      search trials and the default CLI path.  Shadow prices are direct LP duals;
      goods with zero primal flow may get dual=0 (degenerate LP).

    epsilon_targets=True (--epsilon) → two-pass per-good ε for shadow-price pinning:
      • Pass 1 solves with uniform ε = eps_pass1 (1e-4 default) to estimate duals.
      • Pass 2 sets per-good ε_g = clamp(target_inflation_per_good/|π_g|, eps_min, eps_pass1)
        so high-dual goods get tiny ε (just enough to pin) and low-dual goods keep
        the floor.  Cuts inflation from ~17% (uniform 1e-4) to ~0.6% on PyAnodons.
      Both passes use GLOP exclusively — no HIGHS fallback / dual recovery needed.
      See [[factorio-lp-per-good-eps]] memory for the underlying analysis.

    critical_orphan_goods: set of goods preserved by the critical-path exemption
      in _filter_orphan_consumers.  These receive a reduced orphan penalty
      (ORPHAN_PENALTY / 100) instead of the full 100k to avoid GLOP ABNORMAL
      from extreme objective coefficient ratios.
    """
    if critical_orphan_goods is None:
        critical_orphan_goods = set()
    # Initialise so the ε-inflation report below sees a bound dict on the no-ε path
    # (where it is never read but pyright doesn't know that).
    per_good_eps: dict[str, float] = {}
    # Diagnostic — print LP matrix coefficient range once, before any solves.
    _min_c, _max_c = float("inf"), 0.0
    _min_v = _max_v = ("?", "?")
    for v in variants:
        for good, amt in list(v.outputs.items()) + list(v.inputs.items()):
            if amt != 0:
                a = abs(amt)
                if a < _min_c:
                    _min_c = a; _min_v = (good, v.var_id)
                if a > _max_c:
                    _max_c = a; _max_v = (good, v.var_id)
    if VERBOSE:
        if _max_c > 0:
            print(f"  LP coefficient range: [{_min_c:.2e}, {_max_c:.2e}]  ratio={_max_c/_min_c:.2e}"
                  f"  (max: {_max_v[0][:30]} | min: {_min_v[0][:30]})")
        print(f"  LP size: {len(variants):,} variants × ? constraints")

    net = _build_net(variants)
    lp_produced = {good for good, coeffs in net.items()
                   if any(c > 0 for c in coeffs.values())}
    lp_consumed = {good for good, coeffs in net.items()
                   if any(c < 0 for c in coeffs.values())}

    orphan_goods = sorted(g for g in net if g not in lp_produced)
    if VERBOSE:
        print(f"  Orphan input goods: {', '.join(orphan_goods) if orphan_goods else '(none)'}")

    # DISABLED: the structural ε-infeasible pre-pass (_find_eps_infeasible_goods) is no longer
    # called.  It excluded barrel/canister inverse-pair fluids from ε-pinning upfront, but
    # proper milestone export reduced it to 0 hits at every clean level tested, and any
    # genuinely ε-infeasible good is caught anyway by _find_eps_phase1_exclusions (the sp+sn
    # Phase-1 backstop) as a Pass-1-INFEASIBLE retry.  Kept defined for now; re-enable by
    # restoring the call if a barrel-cycle level ever needs the cheaper upfront exclusion.
    eps_base_exclusions: dict = {}
    global _last_eps_excluded
    _last_eps_excluded = set()

    if not epsilon_targets:
        if VERBOSE: print(f"  Solving with ε = 0 (no ε-targets)...")
        result = _do_build_and_solve(variants, lp_produced, lp_consumed,
                                     per_good_eps={}, default_eps=0, verbose=VERBOSE,
                                     critical_orphan_goods=critical_orphan_goods)
        # GLOP returns ABNORMAL when the rhs perturbation needed to find a feasible basis,
        # or the final unscaled IMPRECISE residual, exceeds solution_feasibility_tolerance.
        # The underlying solve is usually fine (objective matches HIGHS) — GLOP just rejects
        # it on the precision check.  Escalate the tolerance in steps and stop at the first
        # that resolves ABNORMAL; the tightest one that works minimises masking risk.  The
        # set of cases that need each tier shifts with any LP change (row-split, decay
        # filter, …), so the cascade is what makes GLOP reliable here without HIGHS (whose
        # OR-Tools bridge crashes the parent on Windows — see HIGHS_FALLBACK).
        for _abn_tol in ("1e-3", "1e-2"):
            if result[-1] != pywraplp.Solver.ABNORMAL:
                break
            if VERBOSE: print(f"  LP ABNORMAL — retrying with solution_feasibility_tolerance={_abn_tol}...")
            os.environ["PYANO_GLOP_PARAMS"] = (
                "use_dual_simplex: false; "
                "dual_feasibility_tolerance: 1e-5; "
                f"solution_feasibility_tolerance: {_abn_tol}"
                + ("; log_search_progress: true" if VERBOSE else ""))
            try:
                result = _do_build_and_solve(variants, lp_produced, lp_consumed,
                                             per_good_eps={}, default_eps=0, verbose=VERBOSE,
                                             critical_orphan_goods=critical_orphan_goods)
            finally:
                os.environ.pop("PYANO_GLOP_PARAMS", None)
        if result[-1] == pywraplp.Solver.INFEASIBLE:
            # GLOP's PRIMAL simplex sometimes false-reports INFEASIBLE on a degenerate
            # but feasible basis (sum_primal_infeasibilities ~1e-8) — the mirror of why
            # the ε / Phase-1 paths use dual.  Re-solve the main LP with DUAL simplex
            # first; if it solves, the infeasibility was numerical (no real surplus).  A
            # GENUINELY infeasible LP (strict net=0 unmeetable) stays infeasible under
            # dual too and falls through to the Phase-1 surplus relaxation.
            if VERBOSE: print("  LP INFEASIBLE — retrying main solve with dual simplex...")
            os.environ["PYANO_GLOP_PARAMS"] = (
                "use_dual_simplex: true; dual_feasibility_tolerance: 1e-5; "
                "solution_feasibility_tolerance: 1e-4"
                + ("; log_search_progress: true" if VERBOSE else ""))
            try:
                dual_result = _do_build_and_solve(
                    variants, lp_produced, lp_consumed, per_good_eps={}, default_eps=0,
                    verbose=VERBOSE, critical_orphan_goods=critical_orphan_goods)
            finally:
                os.environ.pop("PYANO_GLOP_PARAMS", None)
            if dual_result[-1] in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
                result = dual_result                       # numerical false-infeasible
            else:
                # Phase-1 auto-relax: find balanced goods with unavoidable production
                # surplus or single-consumer ratio bottlenecks, and retry with those
                # goods' constraints relaxed from net=0 to net>=0 (disposal allowed).
                disposal = _find_phase1_surplus_goods_detailed(net, lp_produced, lp_consumed)
                if disposal:
                    print(f"  LP INFEASIBLE — Phase-1 found {len(disposal)} disposal good(s),"
                          f" retrying: {', '.join(sorted(disposal))}")
                    result = _do_build_and_solve(variants, lp_produced, lp_consumed,
                                                 per_good_eps={}, default_eps=0, verbose=VERBOSE,
                                                 disposal_goods=disposal,
                                                 critical_orphan_goods=critical_orphan_goods)
                    # Store relaxation metadata on the solver for diagnostics output.
                    result[0]._disposal_relaxed = disposal
    else:
        # Epsilon mode: same Phase-1 disposal detection as the no-epsilon path.
        # Disposal goods get net>=0 in both passes and are excluded from ε calibration.
        # ε-pinning solves use DUAL simplex: GLOP's primal simplex falsely reports INFEASIBLE
        # on the mass of tight ε-equality rows (verified hmpb L11 — dual solves the identical
        # LP, robustly), the mirror of why the no-ε path uses primal (dual ABNORMALs there).
        DUAL_EPS_PARAMS = ("use_dual_simplex: true; dual_feasibility_tolerance: 1e-5; "
                           "solution_feasibility_tolerance: 1e-4")
        disposal_eps = frozenset()
        new_eps_zeros: set = set()      # goods eps-Phase-1 flagged for ε=0 this round
        pass1_zero_eps = False          # did Pass 1 fall back to ε=0 (numerical false-infeasible)?

        # Pass 1: uniform ε to estimate shadow prices.
        if VERBOSE: print(f"  Pass 1/2: uniform ε = {eps_pass1:g}...")
        p1_result = _do_build_and_solve(
            variants, lp_produced, lp_consumed,
            per_good_eps=eps_base_exclusions, default_eps=eps_pass1, verbose=VERBOSE,
            critical_orphan_goods=critical_orphan_goods, glop_params=DUAL_EPS_PARAMS)
        p1_solver, p1_flow, p1_cons, p1_orph, p1_status = p1_result

        # Same escalating ABNORMAL retry as the no-epsilon path (ε constraints push GLOP's
        # rhs perturbation / IMPRECISE residual past tolerance more often).
        for _abn_tol in ("1e-3", "1e-2"):
            if p1_status != pywraplp.Solver.ABNORMAL:
                break
            if VERBOSE: print(f"  Pass 1 ABNORMAL — retrying with solution_feasibility_tolerance={_abn_tol}...")
            os.environ["PYANO_GLOP_PARAMS"] = (
                "use_dual_simplex: false; "
                "dual_feasibility_tolerance: 1e-5; "
                f"solution_feasibility_tolerance: {_abn_tol}"
                + ("; log_search_progress: true" if VERBOSE else ""))
            try:
                p1_result = _do_build_and_solve(
                    variants, lp_produced, lp_consumed,
                    per_good_eps=eps_base_exclusions, default_eps=eps_pass1, verbose=VERBOSE,
                    critical_orphan_goods=critical_orphan_goods)
            finally:
                os.environ.pop("PYANO_GLOP_PARAMS", None)
            p1_solver, p1_flow, p1_cons, p1_orph, p1_status = p1_result

        if p1_status == pywraplp.Solver.INFEASIBLE:
            disposal_eps = _find_phase1_surplus_goods_detailed(
                net, lp_produced, lp_consumed)
            if disposal_eps:
                print(f"  Pass 1 INFEASIBLE — Phase-1 found {len(disposal_eps)} disposal"
                      f" good(s), retrying: {', '.join(sorted(disposal_eps))}")
                p1_result = _do_build_and_solve(
                    variants, lp_produced, lp_consumed,
                    per_good_eps=eps_base_exclusions, default_eps=eps_pass1, verbose=VERBOSE,
                    disposal_goods=disposal_eps,
                    critical_orphan_goods=critical_orphan_goods, glop_params=DUAL_EPS_PARAMS)
                p1_solver, p1_flow, p1_cons, p1_orph, p1_status = p1_result

            if p1_status == pywraplp.Solver.INFEASIBLE:
                # Either disposal was not enough, or no disposal was needed but eps constraints
                # on balanced goods create ratio infeasibilities not present at eps=0.
                # Run eps-aware Phase-1 to find which goods need eps=0 and retry.
                eps_extra = _find_eps_phase1_exclusions(
                    net, lp_produced, lp_consumed, disposal_eps, eps_pass1)
                new_eps_zeros = set(eps_extra) - set(eps_base_exclusions)
                if new_eps_zeros:
                    _qualifier = "still " if disposal_eps else ""
                    print(f"  Pass 1 {_qualifier}INFEASIBLE — eps-Phase-1 found"
                          f" {len(new_eps_zeros)} extra goods needing eps=0, retrying")
                    print(f"    [{', '.join(sorted(new_eps_zeros))}]")
                    eps_base_exclusions = dict(eps_base_exclusions)
                    for g in new_eps_zeros:
                        eps_base_exclusions[g] = 0
                    _last_eps_excluded = set(_last_eps_excluded) | new_eps_zeros
                    p1_result = _do_build_and_solve(
                        variants, lp_produced, lp_consumed,
                        per_good_eps=eps_base_exclusions, default_eps=eps_pass1,
                        verbose=VERBOSE, disposal_goods=disposal_eps,
                        critical_orphan_goods=critical_orphan_goods, glop_params=DUAL_EPS_PARAMS)
                    p1_solver, p1_flow, p1_cons, p1_orph, p1_status = p1_result

        if p1_status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            # Numerical false-infeasible fallback.  Pass-1 (hard uniform ε) failed and
            # eps-Phase-1 found NO good that structurally needs ε=0 (`new_eps_zeros` empty).
            # That means the failure isn't a real ε-ratio conflict — it's GLOP unable to
            # reach an existing ε-point on the tight slackless equality system (presolve/
            # basis instability, same class as net=0-hard; not fixable by looser tolerance,
            # verified at 1e-4/1e-3/1e-2; the slacked eps-Phase-1 LP solves at obj≈0).  Don't
            # abort: fall back to a ε=0 Pass 1 (the default LP, which solves reliably).  KEY
            # INSIGHT: the ε=0 solve already gives a correct non-zero dual to every good that
            # carries flow — only the GENUINELY degenerate goods (dual≈0, zero-flow / tied
            # basis) lack a price, and *those* are exactly what --epsilon exists to recover.
            # So Pass 2 ε-pins ONLY the degenerate goods (a small set — ~10 at hmpb L11),
            # leaving the already-priced goods at ε=0.  That both dodges the numerical wall
            # (pinning ~10 rows, not ~2700) AND delivers full shadow-price coverage.  If
            # eps-Phase-1 DID find exclusions (genuine ε-conflict) and the retry still failed,
            # `new_eps_zeros` is non-empty → skip the fallback and abort honestly below.  The
            # ε=0 solve is the final arbiter: if even it fails, it's a real chain breakage.
            if not new_eps_zeros:
                if VERBOSE:
                    print(f"  Pass 1 {STATUS_MAP.get(p1_status, '?')} with no eps-Phase-1 "
                          f"exclusions — numerical false-infeasible (GLOP stuck on the tight "
                          f"ε-equality system)")
                    print(f"  — falling back to ε=0 Pass 1; Pass 2 will ε-pin only the goods "
                          f"left unpriced at ε=0 (degenerate duals).")
                p1_result = _do_build_and_solve(
                    variants, lp_produced, lp_consumed,
                    per_good_eps=eps_base_exclusions, default_eps=0, verbose=VERBOSE,
                    disposal_goods=disposal_eps,
                    critical_orphan_goods=critical_orphan_goods)
                p1_solver, p1_flow, p1_cons, p1_orph, p1_status = p1_result
                pass1_zero_eps = True

            # Genuine ε-infeasibility (eps-Phase-1 itself infeasible), or even the ε=0
            # fallback failed: report failure honestly rather than silently degrading
            # while pretending we computed pinned shadow prices.  Callers should re-run
            # without --epsilon if they want a result without shadow-price guarantees.
            if p1_status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
                if VERBOSE:
                    print(f"  Pass 1 with ε failed ({STATUS_MAP.get(p1_status, '?')}); "
                          f"epsilon mode cannot pin shadow prices on this LP — aborting.")
                    print(f"  Final status: {STATUS_MAP.get(p1_status, 'UNKNOWN')}  "
                          f"Objective: 0.0000")
                return p1_result

        # In the ε=0 fallback we must decide which goods to ε-pin in Pass 2 by FLOW, not
        # by dual value.  A zero-flow good's net=0 row is non-binding, so its ε=0 dual is a
        # degenerate artifact (arbitrary vertex of a feasible range — e.g. mdh and
        # long-handed-inserter both come back at -1.2566); you CANNOT identify the unpriced
        # goods by |dual|≈0.  The only reliable signal is actual flow: a dual is trustworthy
        # iff the good carries flow.  So compute the set of flow-carrying goods from the ε=0
        # Pass-1 primal and ε-pin exactly the goods at ZERO flow (force the cheapest producer
        # into the basis → real marginal-cost dual); flow goods are already reliably priced.
        flow_goods: set = set()
        if pass1_zero_eps:
            for g, coeffs in net.items():
                tot = 0.0
                for vid, cf in coeffs.items():
                    fv = p1_flow.get(vid)
                    if fv is not None:
                        tot += abs(cf) * fv.solution_value()
                        if tot > 1e-9:
                            flow_goods.add(g)
                            break

        # Per-good ε from Pass 1 duals.  Goods with negligible shadow price keep
        # the floor (eps_pass1); high-dual goods scale down toward eps_min so
        # their ε×π contribution to inflation stays near target_inflation_per_good.
        # Excluded goods (eps_base_exclusions) and disposal goods stay out of ε entirely.
        per_good_eps = dict(eps_base_exclusions)
        for g, c in p1_cons.items():
            if g in eps_base_exclusions or g in disposal_eps:
                continue
            api = abs(c.dual_value())
            if pass1_zero_eps:
                # FALLBACK: ε-pin the ZERO-FLOW goods (their ε=0 dual is garbage); leave
                # flow-carrying goods at ε=0 (already reliably priced).  Pin by flow, NOT dual.
                per_good_eps[g] = 0 if g in flow_goods else eps_pass1
            elif api < 1e-9:
                per_good_eps[g] = eps_pass1
            else:
                per_good_eps[g] = max(eps_min, min(eps_pass1, target_inflation_per_good / api))
        if VERBOSE:
            from collections import Counter
            buckets = Counter()
            for e in per_good_eps.values():
                if e > 0:
                    buckets[round(math.log10(e))] += 1
            bucket_str = "  ".join(f"1e{b:+d}:{n}" for b, n in sorted(buckets.items()))
            print(f"  Pass 2/2: per-good ε  ({bucket_str})")
        # Pass 2 does NOT use HIGHS fallback: if GLOP ABNORMALs on the per-good ε
        # LP (which can happen when the coefficient range from tiny per-good ε values
        # is too large), we fall back to the Pass 1 result rather than calling HIGHS
        # (which can crash on large LPs with extreme ε ranges).  Pass 1 is already
        # OPTIMAL and provides usable shadow prices via uniform ε.
        result = _do_build_and_solve(variants, lp_produced, lp_consumed,
                                     per_good_eps=per_good_eps, default_eps=eps_pass1,
                                     verbose=VERBOSE, disposal_goods=disposal_eps,
                                     allow_highs_fallback=False,
                                     critical_orphan_goods=critical_orphan_goods,
                                     glop_params=DUAL_EPS_PARAMS)
        if result[4] not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            if VERBOSE:
                print(f"  Pass 2 {STATUS_MAP.get(result[4], '?')} — falling back to Pass 1 result")
            result = p1_result
            # Reset per_good_eps to what Pass 1 actually used (uniform eps_pass1 for all
            # non-excluded goods) so the ε-inflation report below is accurate.
            per_good_eps = eps_base_exclusions
        if disposal_eps and result[4] in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            result[0]._disposal_relaxed = disposal_eps

    solver, flow, cons, orph, status = result

    if VERBOSE and solver is not None:
        os.makedirs(OUT_DIR, exist_ok=True)
        lp_path = os.path.join(OUT_DIR, "lp_model.lp")
        try:
            with open(lp_path, "w", encoding="utf-8") as fh:
                fh.write(solver.ExportModelAsLpFormat(False))
            print(f"  LP model: {lp_path}")
        except Exception as e:
            print(f"  LP export failed: {e}")

    # Report ε-inflation decomposition.
    # signed_inflation = Σ ε_g × dual_g  is the exact cost difference between this
    # eps-targeted LP and an otherwise-identical no-ε LP at the same primal solution:
    # by LP duality, perturbing rhs by ε on row g changes the objective by ε × dual_g.
    # |epsilon-effect| = Σ ε_g × |dual_g|  is the unsigned magnitude — when it diverges
    # from |signed_inflation| we know some duals are negative (joint-production cases
    # where forcing ε of a byproduct is actually beneficial).
    if (epsilon_targets and solver is not None
            and status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)):
        signed_inflation = 0.0
        abs_effect       = 0.0
        n_neg = 0
        for g, c in cons.items():
            if g in PRODUCTION_TARGETS or g in orph or g.startswith("_") or c.lb() <= 0:
                continue
            eps_g = per_good_eps.get(g, eps_pass1)
            dual  = c.dual_value()
            signed_inflation += eps_g * dual
            abs_effect       += eps_g * abs(dual)
            if dual < 0:
                n_neg += 1
        obj_val = solver.Objective().Value()
        real_cost = obj_val - signed_inflation
        if abs(real_cost) > 1e-9:
            tag = ""
            if abs(abs_effect - abs(signed_inflation)) > 1e-9 * max(1.0, abs(signed_inflation)):
                tag = f"  |ε-effect|={abs_effect:.4f}  ({n_neg} negative-dual goods)"
            print(f"  Objective: {obj_val:.4f}  =  real cost {real_cost:.4f}"
                  f"  +  ε-inflation {signed_inflation:+.4f}  "
                  f"({100*signed_inflation/abs(real_cost):+.3f}%){tag}")

    if VERBOSE:
        final_obj = (solver.Objective().Value()
                     if solver is not None and status in (
                         pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)
                     else 0.0)
        print(f"  Final status: {STATUS_MAP.get(status, 'UNKNOWN')}  "
              f"Objective: {final_obj:.4f}")
    return result


# ---------------------------------------------------------------------------
# Output and validation
# ---------------------------------------------------------------------------

# Goods whose orphan-input status is known/legitimate.  Anything else in the orphan
# list is a regression worth investigating.  See factorio_personal_fusion_cell
# and factorio_yafc_export_gaps memories.
EXPECTED_ORPHAN_INPUTS = frozenset({"personal-fusion-cell-used", "science"})


def _check_invariants(flow_vars, constraints, variants, orphan_slacks, *,
                      accessible_recipes=None, accessible_crafters=None,
                      lab_weights=None, fuel_groups=None,
                      turd_module_effects=None, epsilon_targets=False,
                      coverage_ledger=None, disposal_slacks=None,
                      production_targets=None, objective=None):
    """Layer-1 consistency checks over the solved LP.  Pure (no side effects on the
    solver), cheap (<100ms on full-size LP), and silent on PASS — only WARN/FAIL
    findings are printed.  Returns the findings list so callers can act on them.

    Each finding is `(level, code, message)` where level ∈ {WARN, FAIL}.  FAIL means
    a hard invariant the LP shouldn't violate; WARN means "expected but verify."

    `coverage_ledger` — the dict generate_all_variants populated during this run's
    FULL variant generation (see _generate_recipe_variants).  The recipe/crafter
    coverage checks read the generator's OWN emit/skip decisions from it; this is
    what keeps them from false-FAILing on every tier-filtered crafter
    (RECIPES_HIGHEST_TIER_ONLY), placeholder recipe (empty I/O), dead crafter
    (baseCraftingSpeed<=0), or variant later removed by dedupe / orphan-filter.
    None on the patched TURD-search path → coverage checks are skipped there (the
    base cache they reuse was already validated when first generated).

    `disposal_slacks` — {good: slack_var} for goods given a penalised disposal
    column (forcing-risk no-consumer byproducts + Phase-1-relaxed balanced goods).
    Those are the ONLY balanced goods allowed a positive net; the free-sink check
    flags surplus on any other good.
    """
    findings = []
    production_targets = production_targets or {}
    disposal_slacks = disposal_slacks or {}
    FLOW_EPS = 1e-9

    # ---- Shared flow aggregation (used by coverage-independent checks) ----
    supply = defaultdict(float)        # realised production per good (flow-weighted)
    demand = defaultdict(float)        # realised consumption per good
    structural_producers = defaultdict(int)   # how many variants CAN output a good
    for v in variants:
        for g in v.outputs:
            structural_producers[g] += 1
        f = flow_vars[v.var_id].solution_value()
        if f < FLOW_EPS:
            continue
        for g, a in v.outputs.items():
            supply[g] += a * f
        for g, a in v.inputs.items():
            demand[g] += a * f

    # 1+2. RECIPE / CRAFTER COVERAGE (ledger-based).
    #   recipe_eligible  = recipes where ≥1 functional crafter reached
    #                      _make_crafter_variants → emitting nothing is a real bug
    #                      (the wpu-turd / sawblades zero-variants signature).
    #   crafter_eligible = functional crafters offered to _make_crafter_variants.
    # Tier-filtered crafters, placeholder/decayed recipes, SKIP_CRAFTERS, dead
    # (zero-speed) crafters, etc. never enter these sets, so they can't false-FAIL.
    if coverage_ledger is not None:
        rec_missing = sorted(coverage_ledger["recipe_eligible"]
                             - coverage_ledger["recipe_emitted"])
        if rec_missing:
            findings.append(("FAIL", "recipe_coverage",
                             f"{len(rec_missing)} recipe(s) had an eligible crafter but "
                             f"_make_crafter_variants produced NO variant: {rec_missing[:50]}"
                             + (f" (+{len(rec_missing)-50} more)" if len(rec_missing) > 50 else "")))
        crf_missing = sorted(coverage_ledger["crafter_eligible"]
                             - coverage_ledger["crafter_emitted"])
        if crf_missing:
            findings.append(("FAIL", "crafter_coverage",
                             f"{len(crf_missing)} functional crafter(s) eligible for a recipe "
                             f"but yielded NO variant: {crf_missing[:50]}"
                             + (f" (+{len(crf_missing)-50} more)" if len(crf_missing) > 50 else "")))

    # 3. TARGET PRODUCER — every production-target good must have ≥1 variant that can
    #    output it.  Without one the LP never builds the target's balance row and
    #    silently solves at 0 production while reporting OPTIMAL (very confusing).
    for tgt in production_targets:
        if structural_producers.get(tgt, 0) == 0:
            findings.append(("FAIL", "target_producer",
                             f"production target '{tgt}' has NO producer variant in the LP "
                             f"(LP would solve at 0 and report OPTIMAL)"))

    # 4. TARGET PRODUCTION — the realised output of each target must meet its lb.
    #    The LP enforces lb=target, so a shortfall means the solve didn't actually
    #    satisfy the target (status mis-reported, or target unreachable).
    for tgt, rate in production_targets.items():
        got = supply.get(tgt, 0.0)
        if got < rate * (1 - 1e-6) - 1e-9:
            findings.append(("FAIL", "target_production",
                             f"target '{tgt}' produced {got:.6g}/s < required {rate:g}/s"))

    # 5+6. BALANCE — balanced goods carry net≈0 by design (forced reprocessing).
    #    A positive net (surplus) on a good with NO disposal slack is a free-sink
    #    leak (the LP found a way to dump a good without paying DISPOSAL_PENALTY —
    #    exactly what the disposal-slack scheme exists to prevent).  A negative net
    #    (deficit) on a non-orphan good is a phantom-supply leak (a real chain break
    #    the solver masked).  Tolerances clear ε-pinning (≤1e-4) and GLOP noise.
    SURPLUS_ABS = 1e-3        # above ε Pass-1 pin (1e-4) and feasibility tol (1e-4)
    SURPLUS_REL = 1e-5        # 0.001% of throughput — a real leak dwarfs this
    DEFICIT_ABS = 1e-3
    DEFICIT_REL = 1e-5        # symmetric with SURPLUS_REL: a real chain break dwarfs 0.001% of
                              # throughput, while GLOP's no-ε feasibility-tolerance noise on a
                              # high-flow good (e.g. oxygen ≈ -0.001 on a multi-thousand/s flow at
                              # hardmode L11) does NOT — require BOTH abs and rel, like surplus.
    leaks, deficits = [], []
    for g in set(supply) | set(demand):
        if g == RESEARCH_GOOD or g in production_targets:
            continue
        net = supply.get(g, 0.0) - demand.get(g, 0.0)
        scale = max(supply.get(g, 0.0), demand.get(g, 0.0), 1.0)
        if net > SURPLUS_ABS and net > SURPLUS_REL * scale and g not in disposal_slacks:
            leaks.append((g, net))
        elif net < -DEFICIT_ABS and net < -DEFICIT_REL * scale and g not in orphan_slacks:
            deficits.append((g, net))
    if leaks:
        leaks.sort(key=lambda x: -x[1])
        findings.append(("FAIL", "free_sink",
                         f"{len(leaks)} balanced good(s) overproduced with NO disposal slack "
                         f"(free-sink leak): {[(g, round(n, 4)) for g, n in leaks[:10]]}"))
    if deficits:
        deficits.sort(key=lambda x: x[1])
        findings.append(("FAIL", "balance_deficit",
                         f"{len(deficits)} balanced good(s) with net deficit (phantom supply / "
                         f"chain break): {[(g, round(n, 4)) for g, n in deficits[:10]]}"))

    # 7. OBJECTIVE SANITY — the factory always costs something; a non-positive or
    #    non-finite objective means an unbounded/empty solve slipped through.
    if objective is not None:
        if not math.isfinite(objective):
            findings.append(("FAIL", "objective",
                             f"objective is not finite: {objective}"))
        elif objective <= 0:
            findings.append(("FAIL", "objective",
                             f"objective is non-positive: {objective:.6g} (expected > 0)"))

    # 8. FUEL GROUP — a fuel group CONSUMED by a crafter but PRODUCED by no fuel-
    #    conversion variant means that crafter can't be fuelled (a real gap).  The
    #    reverse (producer-only) is benign: the consuming crafter was tier-filtered
    #    away, leaving a harmless flow-0 conversion column — so it is NOT flagged.
    if fuel_groups is not None:
        fg_names = set(fuel_groups.values())
        producers = {g for v in variants for g in v.outputs if g in fg_names}
        consumers = {g for v in variants for g in v.inputs if g in fg_names}
        for fg in sorted(consumers - producers):
            findings.append(("WARN", "fuel_group",
                             f"{fg} is consumed by a crafter but produced by no fuel-conversion "
                             f"variant (crafter cannot be fuelled)"))

    # 9. LAB WEIGHTS — must only contain science packs.  Catches the
    #    synthesize_lab_recipe regression (raw plates from bootstrap techs).
    if lab_weights is not None:
        non_sci = [g for g in lab_weights if "science-pack" not in g]
        if non_sci:
            findings.append(("WARN", "lab_weights",
                             f"lab_weights contains non-science-pack ingredients: {sorted(non_sci)}"))

    # 10. ORPHAN WHITELIST — orphan inputs must be subset of known-legitimate set.
    unexpected = set(orphan_slacks.keys()) - EXPECTED_ORPHAN_INPUTS
    if unexpected:
        findings.append(("WARN", "orphan_whitelist",
                         f"unexpected orphan inputs (not in EXPECTED_ORPHAN_INPUTS): "
                         f"{sorted(unexpected)}"))

    # 11. SHADOW PRICE SIGN on PRODUCTION TARGETS.  A target good has an inequality
    #    lb constraint (lb=target, ub=inf), so at a min-cost optimum its dual is the
    #    positive marginal cost of producing one more unit — a negative/zero dual means
    #    the target is free or the LP returned a degenerate basis.  Only checked under
    #    epsilon (at ε=0 a zero-flow good's dual is a degenerate artifact).
    #    NB: do NOT check balanced intermediates here — their net=0 EQUALITY row leaves
    #    the dual sign unconstrained, so a negative dual is legitimate joint-production /
    #    byproduct-credit economics (e.g. brain-cartridge-04 at hmpb L7-L9 ≈ -61700), not
    #    a bug.  Targets are the only goods with a sign guarantee.
    if epsilon_targets:
        for g in production_targets:
            c = constraints.get(g)
            if c is None:
                continue
            dual = c.dual_value()
            if dual <= 0:
                findings.append(("FAIL", "shadow_price_sign",
                                 f"target {g} shadow_price={dual:.4f}, expected > 0"))

    # 12. LAB VARIANT CHOICE — research production must come from lab|base or lab|t{T}r{RRR},
    #    not from lab-item construction recipes (lab|assembling-machine-N, etc.).
    #    With epsilon_targets the lab building ITEM is a pure byproduct pinned at net=ε,
    #    so its construction recipe legitimately runs at ε-rate (observed ≤~3e-3 = a few
    #    ×ε_pass1=1e-4, independent of the research target).  A real "research leaks through
    #    a construction variant" regression would instead carry research-scale flow
    #    (O(target/coeff) ≥ O(1) even at L0).  So the threshold must clear the ε-cascade
    #    (hence 0.05 in ε mode) while staying far below any genuine research flow.  The old
    #    1e-4 threshold predated the ε=1e-4 two-pass (it assumed ε=1e-10 → 100×ε=1e-8) and
    #    false-WARNed on every ε run.
    construction_threshold = 0.05 if epsilon_targets else 1e-4
    construction_flow_anomalies = []
    for v in variants:
        if not v.var_id.startswith("lab|"):
            continue
        # Synthesized lab OPERATION variants have recipe_name=None (lab|base,
        # lab|t{T}r{RRR}, and the frontier-mode lab|science / lab|f{i}t{T}) and
        # are legitimate; only real lab-ITEM construction recipes (recipe_name
        # set, e.g. lab|assembling-machine-N) should be flagged here.
        if v.recipe_name is None:
            continue
        f = flow_vars[v.var_id].solution_value()
        if f > construction_threshold:
            construction_flow_anomalies.append((v.var_id, f))
    if construction_flow_anomalies:
        findings.append(("WARN", "lab_construction_flow",
                         f"lab-item construction recipes have material flow (>{construction_threshold}): "
                         f"{construction_flow_anomalies[:3]}"))

    # Print summary if anything fires.
    if findings:
        n_fail = sum(1 for f in findings if f[0] == "FAIL")
        n_warn = sum(1 for f in findings if f[0] == "WARN")
        print(f"\nInvariant checks: {n_fail} FAIL, {n_warn} WARN")
        for level, code, msg in findings:
            print(f"  [{level}] {code}: {msg}")

    return findings


def validate_solution(flow_vars, constraints, variants, orphan_slacks, *,
                      accessible_recipes=None, accessible_crafters=None,
                      lab_weights=None, fuel_groups=None,
                      turd_module_effects=None, epsilon_targets=False,
                      coverage_ledger=None, disposal_slacks=None,
                      production_targets=None, objective=None):
    """Print a short sanity check on the solution."""
    # Check lab variant used (only research-producing variants, not lab-item construction)
    lab_active = [(v, flow_vars[v.var_id].solution_value())
                  for v in variants
                  if RESEARCH_GOOD in v.outputs and flow_vars[v.var_id].solution_value() > 1e-9]
    lab_active.sort(key=lambda x: -x[1])
    print("\nActive lab variants:")
    for v, f in lab_active[:5]:
        print(f"  flow={f:.4f}  {v.desc}")

    if RESEARCH_GOOD in PRODUCTION_TARGETS:
        # Check production target
        research_prod = sum(
            v.outputs.get(RESEARCH_GOOD, 0) * flow_vars[v.var_id].solution_value()
            for v in variants
        )
        print(f"\nResearch production: {research_prod:.6f} (target: {PRODUCTION_TARGETS[RESEARCH_GOOD]})")

    # Orphan penalty check — any non-zero slack means the LP paid to use an orphan good.
    used_orphans = [(g, slk.solution_value())
                    for g, slk in orphan_slacks.items()
                    if slk.solution_value() > 1e-9]
    if used_orphans:
        used_orphans.sort(key=lambda x: -x[1])
        print(f"\nWARNING: {len(used_orphans)} orphan goods consumed despite penalty "
              f"(penalty={ORPHAN_PENALTY:.0f}/unit; "
              f"critical-path goods: {ORPHAN_PENALTY//100:.0f}/unit):")
        for g, sv in used_orphans[:15]:
            print(f"  {sv:.6f}/s deficit  {g}")
        if len(used_orphans) > 15:
            print(f"  ... and {len(used_orphans) - 15} more")
    else:
        print("\nOrphan check: OK — no orphan goods consumed.")

    # Balance check — balanced goods (lb=ub=0) should have zero net.
    supply = defaultdict(float)
    demand = defaultdict(float)
    for v in variants:
        f = flow_vars[v.var_id].solution_value()
        if f < 1e-12:
            continue
        for g, a in v.outputs.items():
            supply[g] += a * f
        for g, a in v.inputs.items():
            demand[g] += a * f

    imbalanced = []
    all_goods = set(supply) | set(demand)
    for g in all_goods:
        if g == RESEARCH_GOOD or g in orphan_slacks:
            continue
        exc = supply.get(g, 0.0) - demand.get(g, 0.0)
        if exc < -1e-5:
            imbalanced.append((g, exc))

    if imbalanced:
        imbalanced.sort(key=lambda x: x[1])
        print(f"\nAnomalous deficits ({len(imbalanced)}) — balanced goods with net < 0:")
        for g, ex in imbalanced[:15]:
            print(f"  {ex:+.6f}/s  {g}")
    else:
        print("\nAll balanced goods: OK (no deficit).")

    # Science pack flows — only research-producing lab variants (lab|base, lab|t{T}r{RRR}),
    # NOT lab-item construction recipes (lab|assembling-machine-N, lab|automated-factory-mkN).
    sci_flows = {}
    for v in variants:
        if RESEARCH_GOOD not in v.outputs:
            continue
        f = flow_vars[v.var_id].solution_value()
        if f > 1e-9:
            for g, a in v.inputs.items():
                sci_flows[g] = sci_flows.get(g, 0) + a * f
    if sci_flows:
        print("\nScience pack flows (input to labs per second):")
        for g, a in sorted(sci_flows.items(), key=lambda x: -x[1]):
            print(f"  {a:.5f}/s  {g}")

    # Layer-1 invariant checks (silent on PASS; prints WARN/FAIL).
    return _check_invariants(flow_vars, constraints, variants, orphan_slacks,
                             accessible_recipes=accessible_recipes,
                             accessible_crafters=accessible_crafters,
                             lab_weights=lab_weights, fuel_groups=fuel_groups,
                             turd_module_effects=turd_module_effects,
                             epsilon_targets=epsilon_targets,
                             coverage_ledger=coverage_ledger,
                             disposal_slacks=disposal_slacks,
                             production_targets=production_targets,
                             objective=objective)

    # ε-inflation decomposition is now printed by build_and_solve itself (it knows
    # the per-good ε values from the two-pass algorithm).  No duplicate here.


def _write_all_variants(variants):
    """Write all variants to out/all_variants.txt for inspection.

    Each variant is one block: recipe, crafter, et, modifiers (modules/beacons),
    per-machine outputs (output/et), ongoing inputs, construction inputs, and obj.
    Variants are sorted by recipe → crafter → var_id.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "all_variants.txt")

    def _fmt(d, top=15):
        if not d:
            return "(none)"
        items = sorted(d.items(), key=lambda x: -abs(x[1]))[:top]
        return ", ".join(f"{a:.4g} {g}" for g, a in items)

    all_vs = sorted(
        variants,
        key=lambda v: (v.var_id.split("|")[0], v.var_id.split("|")[1], v.var_id),
    )
    n_base = sum(1 for v in variants if v.var_id.count("|") == 1)

    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# All variants ({len(all_vs)} total, {n_base} base; sorted by recipe|crafter)\n")
        fh.write(f"# cost breakdown: all terms are per recipe run (per LP flow unit x_r)\n")
        fh.write(f"#   logistics = item_flow*{ITEM_LOGISTICS_COST} + fluid_flow*{FLUID_LOGISTICS_COST}"
                 f" + heat_flow*{HEAT_LOGISTICS_COST}  "
                 f"port = n_ports*et*{PORT_COST}  size = tiles*et*{SIZE_COST}  "
                 f"mods = slots*et*{MODULE_COST}  raw = output*penalty*{RAW_RESOURCE_COST}\n\n")
        for v in all_vs:
            parts = v.var_id.split("|")
            crafter_tag = parts[1] if len(parts) > 1 else ""
            _, _, pref_fuel = crafter_tag.partition("~")
            # per_sec_out = {g: a / v.et for g, a in v.outputs.items()} if v.et > 0 else v.outputs
            # per_sec_in  = {g: a / v.et for g, a in v.inputs.items()}  if v.et > 0 else v.inputs
            fh.write(f"[{v.var_id}]  et={v.et:.4g}s\n")
            if pref_fuel:
                fh.write(f"  fuel:          {pref_fuel}\n")
            fh.write(f"  output: {_fmt(v.outputs)}\n")
            if v.inputs:
                fh.write(f"  input:  {_fmt(v.inputs)}\n")
            # Cost breakdown
            breakdown_parts = []
            if v.cost_logistics:
                sub = []
                if v.cost_item:  sub.append(f"items={v.cost_item:.4g}")
                if v.cost_fluid: sub.append(f"fluid={v.cost_fluid:.4g}")
                if v.cost_heat:  sub.append(f"heat={v.cost_heat:.4g}")
                sub_str = f"  [{', '.join(sub)}]" if sub else ""
                breakdown_parts.append(f"logistics={v.cost_logistics:.4g}{sub_str}")
            if v.cost_size:      breakdown_parts.append(f"size={v.cost_size:.4g}")
            if v.cost_mods:      breakdown_parts.append(f"mods={v.cost_mods:.4g}")
            if v.cost_port:      breakdown_parts.append(f"port={v.cost_port:.4g}")
            if v.cost_raw:       breakdown_parts.append(f"raw={v.cost_raw:.4g}")
            breakdown_str = "  ".join(breakdown_parts) if breakdown_parts else "(zero)"
            fh.write(f"  obj: {v.obj:.4g}  ({breakdown_str})\n\n")

    print(f"  All variants:  {len(all_vs)} total ({n_base} base) → {path}")


def _write_anomalies(flow_vars, constraints, variants, orphan_slacks, *,
                     turd_module_effects=None, accessible_recipes=None,
                     turd_selections=None, split_info=None):
    """Layer-2 diagnostic report — writes out/anomalies.txt with patterns worth
    investigating but not severe enough to be invariant failures.  Only called
    on the main optimizer path (write_files=True), so its cost (scanning all
    variants for dominated / joint-production patterns) doesn't hit TURD-search
    trials.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "anomalies.txt")
    var_by_id = {v.var_id: v for v in variants}
    lines = []
    lines.append("# anomalies.txt — patterns that *might* indicate bugs or missed opportunities.")
    lines.append("# Findings here are not invariant violations (see optimizer console for those);")
    lines.append("# they're a curated set of 'look at this' items written after every main solve.")
    lines.append("")

    # 1. DOMINATED VARIANTS — high reduced cost AND zero flow.
    #    The LP found a strictly cheaper alternative for the same role.  If a
    #    sub_tech we expected to be competitive lands here, modeling is off.
    DOM_THRESHOLD = 10.0   # reduced_cost in objective units
    dominated = []
    for var_id, fvar in flow_vars.items():
        f = fvar.solution_value()
        rc = fvar.reduced_cost()
        if f < 1e-12 and rc > DOM_THRESHOLD:
            dominated.append((var_id, rc))
    dominated.sort(key=lambda x: -x[1])
    lines.append(f"## Dominated variants ({len(dominated)} with flow=0 and reduced_cost>{DOM_THRESHOLD})")
    lines.append(f"## A variant whose reduced cost is HUGE compared to its obj is being aggressively")
    lines.append(f"## rejected — review if it 'should' be in the running.")
    lines.append("")
    for var_id, rc in dominated[:30]:
        v = var_by_id.get(var_id)
        obj = v.obj if v else float("nan")
        lines.append(f"  rc={rc:>10.2f}  obj={obj:>8.3f}  {var_id}")
    if len(dominated) > 30:
        lines.append(f"  ... and {len(dominated)-30} more")
    lines.append("")

    # 2. JOINT-PRODUCTION BYPRODUCTS — active recipes producing items the LP also
    #    voids/launches.  Each one is a "byproduct disposal decision" the LP made.
    #    Useful to verify the disposal path matches in-game reality.
    pyvoid_consumers = {}   # good -> list of (variant, amount) that void it
    for v in variants:
        for g in v.inputs:
            if "pyvoid" in v.var_id or "launch." in v.var_id or v.var_id.startswith("tailings"):
                pyvoid_consumers.setdefault(g, []).append(v.var_id)

    active_byprod = []
    for var_id, fvar in flow_vars.items():
        f = fvar.solution_value()
        if f < 1e-9:
            continue
        v = var_by_id.get(var_id)
        if v is None or len(v.outputs) <= 1:
            continue
        for g in v.outputs:
            if g in pyvoid_consumers and constraints.get(g):
                c = constraints[g]
                if c.dual_value() <= 0:   # byproduct is being voided (≤0 marginal value)
                    active_byprod.append((var_id, g, c.dual_value(), f * v.outputs[g]))

    active_byprod.sort(key=lambda x: x[2])   # most-negative first
    lines.append(f"## Joint-production byproducts ({len(active_byprod)} routes)")
    lines.append("## Active recipes where one output has dual ≤ 0 AND a pyvoid/launch path.")
    lines.append("## Verify in-game reality: is the byproduct really useless / voided?")
    lines.append("")
    for var_id, g, dual, supply in active_byprod[:25]:
        lines.append(f"  {var_id}  →  {g}  (shadow={dual:>8.3f}, supply={supply:.4f}/s)")
    if len(active_byprod) > 25:
        lines.append(f"  ... and {len(active_byprod)-25} more")
    lines.append("")

    # 3. SHADOW-PRICE AUDIT — clustered values + negative non-byproduct items.
    duals = {g: c.dual_value() for g, c in constraints.items()
             if abs(c.dual_value()) > 1e-9 and not g.startswith("_")}
    # Cluster by rounded value to spot degenerate basis
    bucket = defaultdict(list)
    for g, d in duals.items():
        bucket[round(d, 4)].append(g)
    clusters = [(d, goods) for d, goods in bucket.items() if len(goods) >= 5]
    clusters.sort(key=lambda x: -len(x[1]))
    lines.append(f"## Shadow-price clusters ({len(clusters)} clusters of ≥5 goods at identical dual)")
    lines.append("## Likely degenerate-basis artefact (multiple optimal duals; simplex picked one).")
    lines.append("")
    for d, goods in clusters[:10]:
        lines.append(f"  dual={d:>10.4f}  ({len(goods)} goods): {sorted(goods)[:5]}"
                     + (f" +{len(goods)-5} more" if len(goods) > 5 else ""))
    lines.append("")

    # 4. TURD EFFECT REALISATION — for selected sub_techs with module-effects,
    #    confirm the bonus actually shows up in the affected variants' prod/speed.
    if turd_module_effects:
        lines.append(f"## TURD module-effect realisation ({len(turd_module_effects)} affected crafters)")
        lines.append("## Sanity check: does each affected crafter have at least one active variant?")
        lines.append("")
        active_crafters = {var_by_id[var_id].crafter_name
                           for var_id, fv in flow_vars.items()
                           if fv.solution_value() > 1e-9 and var_by_id.get(var_id)
                           and var_by_id[var_id].crafter_name}
        for crafter, (sp, pr, co) in sorted(turd_module_effects.items()):
            n_vars = sum(1 for v in variants if v.crafter_name == crafter)
            if n_vars == 0:
                # No variants → either the crafter is YAFC-inaccessible (tech-gated
                # below the current milestone) or a real generation bug.  Mark
                # distinctly so the reader doesn't have to investigate every entry.
                status_tag = "TECH-GATED (no variants — crafter inaccessible)"
            elif crafter in active_crafters:
                status_tag = "active"
            else:
                status_tag = "inactive (dominated by other tier)"
            lines.append(f"  {crafter:35s}  bonus=(speed={sp:+.2f}, prod={pr:+.3f}, cons={co:+.2f})"
                         f"  variants={n_vars:>4d}  ({status_tag})")
        lines.append("")

    # 5. INACCESSIBLE-LOOKING RECIPES — recipes in accessible_recipes whose variants
    #    are all dominated.  May indicate a recipe that's accessible by tech but
    #    only barely useful (or a modeling error making them too expensive).
    if accessible_recipes is not None:
        unused_recipes = []
        recipe_to_var_ids = {}
        for v in variants:
            if v.recipe_name:
                recipe_to_var_ids.setdefault(v.recipe_name, []).append(v.var_id)
        for r in accessible_recipes:
            vids = recipe_to_var_ids.get(r, [])
            if not vids:
                continue
            if all(flow_vars[vid].solution_value() < 1e-9 for vid in vids):
                unused_recipes.append(r)
        lines.append(f"## Unused accessible recipes ({len(unused_recipes)} of {len(accessible_recipes)})")
        lines.append("## Tech-unlocked recipes with variants but zero LP flow on any of them.")
        lines.append("## Most are legitimately suboptimal; scan for surprises.")
        lines.append("")
        for r in sorted(unused_recipes)[:20]:
            lines.append(f"  {r}")
        if len(unused_recipes) > 20:
            lines.append(f"  ... and {len(unused_recipes)-20} more")
        lines.append("")

    # 6. ROW-SPLIT SANITY CHECKS — for each good whose balance row was split into
    #    {good_big, good_small} joined by a free aux variable z, verify at the LP
    #    optimum:  (a) dual(big) ≈ dual(small) — required by z's reduced-cost = 0;
    #             (b) Σ all coefficients × primal x ≈ original bound — the two
    #                 rows must sum back to the original constraint;
    #             (c) primal z = -Σ_big × x = +Σ_small × x — z absorbs partition
    #                 mismatch.  Mismatches here mean GLOP returned an inconsistent
    #                 basis or our split wiring is wrong.
    n_split_anomalies = 0
    if split_info:
        lines.append(f"## Row-split sanity checks ({len(split_info)} split goods)")
        lines.append("## All three checks must hold at any LP optimum; failures here")
        lines.append("## indicate solver state inconsistency or wiring bugs.")
        lines.append("")
        for good, info in split_info.items():
            big_cons   = info["big_cons"]
            small_cons = info["small_cons"]
            z_var      = info["z_var"]
            pi_big   = big_cons.dual_value()
            pi_small = small_cons.dual_value()
            z_val    = z_var.solution_value()

            # Recompute partitioned sums from the primal.
            sum_big = sum_small = 0.0
            for v in variants:
                f = flow_vars[v.var_id].solution_value()
                if f == 0:
                    continue
                c = v.outputs.get(good, 0) - v.inputs.get(good, 0)
                if c == 0:
                    continue
                if abs(c) >= info["tau"]:
                    sum_big += c * f
                else:
                    sum_small += c * f
            total = sum_big + sum_small
            target = info["lb"] if abs(info["lb"] - info["ub"]) < 1e-9 else None

            lines.append(f"  [{good}]  tau={info['tau']:.3g}  "
                         f"n_big={info['n_big']}  n_small={info['n_small']}")
            lines.append(f"    dual(big)={pi_big:.6g}  dual(small)={pi_small:.6g}  "
                         f"|diff|={abs(pi_big-pi_small):.3g}")
            lines.append(f"    sum_big*x={sum_big:.6g}  sum_small*x={sum_small:.6g}  "
                         f"total={total:.6g}  z={z_val:.6g}")
            if target is not None:
                lines.append(f"    expected total={target:g}  residual={total-target:.3g}")

            # Tolerance: dual mismatch should be tiny (free-z reduced-cost identity).
            # Use a relative tolerance scaled by the larger dual, since shadow
            # prices range from ~10^-1 to ~10^6.
            tol_dual  = max(1e-4, 1e-6 * max(abs(pi_big), abs(pi_small)))
            tol_resid = 1e-4   # primal feasibility tolerance — GLOP's default
            tol_z     = max(1e-4, 1e-6 * max(abs(sum_big), abs(sum_small)))

            if abs(pi_big - pi_small) > tol_dual:
                lines.append(f"    [ANOMALY] dual mismatch exceeds tol={tol_dual:.3g}")
                n_split_anomalies += 1
            if target is not None and abs(total - target) > tol_resid:
                lines.append(f"    [ANOMALY] sum-of-rows residual exceeds tol={tol_resid:.3g}")
                n_split_anomalies += 1
            if abs(z_val + sum_big) > tol_z:
                lines.append(f"    [ANOMALY] z+Σ_big mismatch — z should equal -Σ_big "
                             f"(diff={z_val+sum_big:.3g}, tol={tol_z:.3g})")
                n_split_anomalies += 1
            lines.append("")

    # 7. CONSTRAINT FEASIBILITY CHECK — at relaxed GLOP tolerances
    #    (solution_feasibility_tolerance: 1e-4, dual_feasibility_tolerance: 1e-5)
    #    the solver may return a primal that violates row bounds by up to ~1e-4.
    #    That's invisible for goods whose total flow is O(10^4) (relative 1e-8),
    #    but can be a meaningful imbalance for low-flow goods.  Compute the actual
    #    net flow per row and report the worst absolute and relative imbalances.
    #    "Significant" relative imbalance hint: the consumption/production rates
    #    in factory_summary.json may be slightly wrong for this good.
    ABS_TOL = 1e-3       # 10x GLOP's solution_feasibility_tolerance (some slack)
    REL_TOL = 1e-3       # 0.1% imbalance
    PROD_FLOOR = 1e-6    # below this total flow, relative is noisy — only abs check

    # Track production and consumption separately so we can use the standard
    # relative-error normalization  |P - C| / max(|P|, |C|)  rather than dividing
    # by P + C (which halves the intuitive value for balanced rows).
    per_good_prod = {}   # sum of positive contributions (outputs)
    per_good_cons = {}   # sum of |negative| contributions (inputs)
    for v in variants:
        f = flow_vars[v.var_id].solution_value()
        if f == 0:
            continue
        for g, a in v.outputs.items():
            if a == 0: continue
            per_good_prod[g] = per_good_prod.get(g, 0.0) + a * f
        for g, a in v.inputs.items():
            if a == 0: continue
            per_good_cons[g] = per_good_cons.get(g, 0.0) + a * f
    # Orphan slack contributions — treat as "production" since the slack lets the
    # constraint be satisfied as if the orphan good was produced.
    for g, slk in orphan_slacks.items():
        per_good_prod[g] = per_good_prod.get(g, 0.0) + slk.solution_value()

    # Per-constraint error = distance from net to feasible region [lb, ub].
    # all_errors holds every constraint (even zero-error ones) for top-K reporting.
    TOP_K = 10           # rows to show in each top-K table
    all_errors = []      # (abs_err, rel_err, good, lb, ub, prod, cons, kind)
    for g, c in constraints.items():
        # Skip the synthetic _big half of a row-split good — it's joined to the
        # main row by aux z and gets handled in section 6.  We check the underlying
        # original good via the small-row constraint which inherits the bounds.
        if g.endswith("_big") and g[:-4] in split_info:
            continue
        prod = per_good_prod.get(g, 0.0)
        cons = per_good_cons.get(g, 0.0)
        net = prod - cons
        lb, ub = c.lb(), c.ub()
        if net < lb:
            abs_err, kind = lb - net, "shortfall"
        elif net > ub:
            abs_err, kind = net - ub, "excess"
        else:
            abs_err, kind = 0.0, "ok"
        # Standard relative-error normalization: divide by the larger of the two
        # sides (or the bound for one-sided rows).  PROD_FLOOR keeps the relative
        # number meaningful when both sides are below numerical noise.
        denom = max(prod, cons, abs(lb), abs(ub), PROD_FLOOR)
        rel_err = abs_err / denom
        all_errors.append((abs_err, rel_err, g, lb, ub, prod, cons, kind))

    findings = [t for t in all_errors if t[0] > ABS_TOL or t[1] > REL_TOL]

    lines.append(f"## Constraint feasibility (relaxed-tolerance sanity)")
    lines.append(f"## Per-row error = distance from net flow to feasible region [lb, ub].")
    lines.append(f"## Flags goods where |abs_err| > {ABS_TOL:g} OR rel_err > {REL_TOL:g} of total flow")
    lines.append(f"## magnitude.  At GLOP solution_feasibility_tolerance=1e-4, sub-1e-4 errors are")
    lines.append(f"## expected; bigger ones mean the relaxed tolerances are letting through")
    lines.append(f"## measurable imbalances.")
    lines.append("")

    hdr = f"  {'rel_err':>10}  {'abs_err':>10}  {'prod':>14}  {'cons':>14}  {'kind':<10}  good"

    if not findings:
        lines.append(f"  All {len(all_errors)} constraints satisfied within tolerance.  OK.")
    else:
        findings.sort(key=lambda x: -x[1])
        lines.append(f"  *** {len(findings)} good(s) above threshold: ***")
        lines.append(hdr)
        for abs_e, rel_e, g, lb, ub, prod, cons, kind in findings[:30]:
            lines.append(f"  {rel_e:10.3e}  {abs_e:10.3e}  {prod:14.6e}  {cons:14.6e}  {kind:<10}  {g}")
        if len(findings) > 30:
            lines.append(f"  ... and {len(findings)-30} more")
    lines.append("")

    # Top-K reports — always shown, useful as a baseline even when nothing is flagged.
    # Filter out perfect-zero rows from the absolute ranking so we see the *worst* errors,
    # not the first 10 zeros in dict order.
    nonzero_abs = [t for t in all_errors if t[0] > 0]
    nonzero_rel = [t for t in all_errors if t[1] > 0]

    lines.append(f"  Top {TOP_K} goods by ABSOLUTE constraint error:")
    if not nonzero_abs:
        lines.append(f"    (all rows satisfied exactly — no nonzero absolute errors)")
    else:
        nonzero_abs.sort(key=lambda x: -x[0])
        lines.append(hdr)
        for abs_e, rel_e, g, lb, ub, prod, cons, kind in nonzero_abs[:TOP_K]:
            lines.append(f"  {rel_e:10.3e}  {abs_e:10.3e}  {prod:14.6e}  {cons:14.6e}  {kind:<10}  {g}")
    lines.append("")

    lines.append(f"  Top {TOP_K} goods by RELATIVE constraint error:")
    if not nonzero_rel:
        lines.append(f"    (all rows satisfied exactly — no nonzero relative errors)")
    else:
        nonzero_rel.sort(key=lambda x: -x[1])
        lines.append(hdr)
        for abs_e, rel_e, g, lb, ub, prod, cons, kind in nonzero_rel[:TOP_K]:
            lines.append(f"  {rel_e:10.3e}  {abs_e:10.3e}  {prod:14.6e}  {cons:14.6e}  {kind:<10}  {g}")
    lines.append("")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"  Anomalies:     {len(dominated)} dominated, "
          f"{len(active_byprod)} joint-byproducts"
          + (f", {n_split_anomalies} split-row" if split_info else "")
          + (f", {len(findings)} feasibility" if findings else "")
          + f" → {path}")


def write_outputs(solver, flow_vars, constraints, variants, status, orphan_slacks, *,
                  turd_module_effects=None, accessible_recipes=None,
                  turd_selections=None, eps_excluded=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    var_by_id = {v.var_id: v for v in variants}

    active = []
    for var_id, fvar in flow_vars.items():
        f = fvar.solution_value()
        if f > 1e-9:
            v = var_by_id[var_id]
            machines = f * v.et if v.et else '?'
            active.append({
                "var_id":    var_id,
                "flow":      f,
                "machines":  machines,
                "input":     {g: a * f for g, a in v.inputs.items()},
                "output":    {g: a * f for g, a in v.outputs.items()},
                "obj_coeff": v.obj,
                "obj_share": f * v.obj,
                "desc":      v.desc,
            })
    active.sort(key=lambda x: -x["machines"] if isinstance(x["machines"], float) else 0)

    shadow = {g: c.dual_value() for g, c in constraints.items() if abs(c.dual_value()) > 1e-9}

    factory = defaultdict(lambda: {"supply": {}, "demand": {}})
    for var_id, fvar in flow_vars.items():
        f = fvar.solution_value()
        if f < 1e-9:
            continue
        v = var_by_id[var_id]
        for g, a in v.outputs.items():
            factory[g]["supply"][var_id] = a * f
        for g, a in v.inputs.items():
            factory[g]["demand"][var_id] = a * f

    # Segregate shadow prices by reliability.  A shadow price is trustworthy ONLY for a
    # good that carries flow: a zero-flow good's net=0 row is non-binding, so GLOP returns
    # a DEGENERATE dual (an arbitrary vertex of a feasible range, e.g. mdh and
    # long-handed-inserter both -1.2566 — not the production cost).  Reliable (flow-carrying)
    # prices go in the main dict; the zero-flow ones are kept in a separate appended dict so
    # downstream consumers don't mistake degenerate artifacts for real prices.  (--epsilon
    # recovers real prices for these goods by forcing ε-flow → see build_and_solve.)
    def _good_has_flow(g):
        e = factory.get(g)
        return bool(e) and (sum(e["supply"].values()) > 1e-9 or sum(e["demand"].values()) > 1e-9)
    shadow_sorted = dict(sorted(((g, d) for g, d in shadow.items() if _good_has_flow(g)),
                                key=lambda x: -x[1]))
    shadow_unreliable = dict(sorted(((g, d) for g, d in shadow.items() if not _good_has_flow(g)),
                                    key=lambda x: -x[1]))

    # factory_summary.json is always written — it's the primary output.
    with open(os.path.join(OUT_DIR, "factory_summary.json"), "w", encoding="utf-8") as f:
        json.dump(factory, f, indent=2, ensure_ascii=False)

    # lp_relaxations.json — structured record of every LP relaxation applied to
    # produce this solution.  Always written so external sweep / diagnostic tools
    # can aggregate without parsing stdout.
    disposal_relaxed = getattr(solver, "_disposal_relaxed", frozenset())
    disposal_slacks  = getattr(solver, "_disposal_slacks",  {})
    eps_excluded_set = set(eps_excluded or set())
    orphan_used   = {g: float(slk.solution_value())
                     for g, slk in orphan_slacks.items() if slk.solution_value() > 1e-9}
    # disposal_slacks_used now covers EVERY overproduced good — both Phase-1-relaxed balanced
    # goods and no-consumer terminal byproducts (all get the penalised sd slack; nothing is
    # free-disposed anymore).  Together with orphan_slacks_used (under-produced / phantom-
    # supplied goods) this is the full list of unbalanced goods in the solution.
    disposal_used = {g: float(slk.solution_value())
                     for g, slk in disposal_slacks.items() if slk.solution_value() > 1e-9}
    relaxations = {
        "data_file":            os.path.basename(DATA_FILE),
        "pyblock_loaded":       not ALLOW_MINING_RECIPES,
        "allow_mining_recipes": ALLOW_MINING_RECIPES,
        "science_level":        SCIENCE_LEVEL,
        "science_milestone":    list(SCIENCE_MILESTONE) if SCIENCE_MILESTONE else None,
        "science_target":       list(SCIENCE_TARGET) if SCIENCE_TARGET else None,
        "epsilon_mode":         EPSILON_TARGETS,
        "production_targets":   dict(PRODUCTION_TARGETS),
        "status":               STATUS_MAP.get(status, "UNKNOWN"),
        "objective":            (solver.Objective().Value() if status in
                                 (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)
                                 else None),
        "disposal_relaxed":     sorted(disposal_relaxed),
        "disposal_slacks_used": {g: disposal_used[g] for g in sorted(disposal_used)},
        "eps_excluded":         sorted(eps_excluded_set),
        "orphan_slacks_used":   {g: orphan_used[g] for g in sorted(orphan_used)},
        "turds_held_back":      dict(sorted(_last_turds_held.items())),
    }
    consolidation = getattr(solver, "_consolidation", None)
    if consolidation is not None:
        relaxations["consolidation"] = consolidation
    with open(os.path.join(OUT_DIR, "lp_relaxations.json"), "w", encoding="utf-8") as f:
        json.dump(relaxations, f, indent=2, ensure_ascii=False)

    print("\nTop 20 recipes by objective share:")
    for rec in active[:20]:
        print(f"  {rec['obj_share']:8.4f}  flow={rec['flow']:.4f}  {rec['desc'][:75]}")

    print("\nTop 20 shadow prices (marginal cost of goods):")
    for g, p in list(shadow_sorted.items())[:20]:
        print(f"  {p:10.4f}  {g}")

    # Debug / analysis outputs — only written in verbose mode.  These are useful for
    # inspecting an LP run (which recipes are active, which goods price highest, full
    # variant list, anomaly patterns) but they're expensive in time and disk for the
    # routine `--turds auto` path.
    if VERBOSE:
        with open(os.path.join(OUT_DIR, "active_recipes.json"), "w", encoding="utf-8") as f:
            json.dump(active, f, indent=2, ensure_ascii=False)
        # OR-Tools' HIGHS bridge returns wrong dual_value() / reduced_cost(); when the
        # solve went through HIGHS (primary or fallback), drop those JSONs rather than
        # writing nonsense numbers downstream consumers would treat as real.  The empty
        # files make the "no usable duals" state explicit instead of stale-from-last-run.
        if getattr(solver, "_used_highs", False):
            sp_payload = {"_warning": "HIGHS solve — OR-Tools dual bridge returns wrong values, file intentionally empty"}
            with open(os.path.join(OUT_DIR, "shadow_prices.json"), "w", encoding="utf-8") as f:
                json.dump(sp_payload, f, indent=2, ensure_ascii=False)
            with open(os.path.join(OUT_DIR, "reduced_costs.json"), "w", encoding="utf-8") as f:
                json.dump(sp_payload, f, indent=2, ensure_ascii=False)
            print("  shadow_prices.json / reduced_costs.json: cleared (HIGHS solve)")
        else:
            # Reliable (flow-carrying) prices first; zero-flow goods' degenerate duals in a
            # separate appended dict so they're available but clearly not trustworthy.
            sp_out = dict(shadow_sorted)
            if shadow_unreliable:
                sp_out["_zero_flow_unreliable"] = shadow_unreliable
            with open(os.path.join(OUT_DIR, "shadow_prices.json"), "w", encoding="utf-8") as f:
                json.dump(sp_out, f, indent=2, ensure_ascii=False)
            reduced = {vid: fvar.reduced_cost() for vid, fvar in flow_vars.items()}
            reduced_sorted = dict(sorted(reduced.items(), key=lambda x: x[1]))
            with open(os.path.join(OUT_DIR, "reduced_costs.json"), "w", encoding="utf-8") as f:
                json.dump(reduced_sorted, f, indent=2, ensure_ascii=False)
        _write_diagnostics(solver, flow_vars, constraints, variants, status, factory, orphan_slacks,
                           active, var_by_id, eps_excluded=eps_excluded or set(),
                           disposal_relaxed=getattr(solver, "_disposal_relaxed", frozenset()),
                           turd_selections=turd_selections)
        _write_anomalies(flow_vars, constraints, variants, orphan_slacks,
                         turd_module_effects=turd_module_effects,
                         accessible_recipes=accessible_recipes,
                         turd_selections=turd_selections,
                         split_info=getattr(solver, "_split_info", None))
    print(f"\nOutputs written to {OUT_DIR}/")


def _write_diagnostics(solver, flow_vars, constraints, variants, status, factory,
                        orphan_slacks, active, var_by_id, eps_excluded=None,
                        disposal_relaxed=frozenset(),
                        turd_selections=None):
    """Write out/diagnostics.txt with LP summary, cost shares, and orphan/byproduct lists."""
    from datetime import datetime

    orphan_goods = sorted(orphan_slacks.keys())
    # Overproduced goods: every good with a nonzero DISPOSAL_PENALTY slack (no good is
    # free-disposed anymore).  Split by whether anything consumes the good — an empty
    # demand map means it's a no-consumer terminal byproduct; otherwise it's a Phase-1-
    # relaxed balanced good (also surfaced in the Disposal-relaxed section below).
    disposal_slacks = getattr(solver, "_disposal_slacks", {})
    byproduct_flow = {
        g: float(slk.solution_value())
        for g, slk in disposal_slacks.items()
        if not factory.get(g, {}).get("demand") and slk.solution_value() > 1e-9
    }
    byproduct_goods = sorted(byproduct_flow)

    # Mark orphans where penalty slack was non-zero (LP paid to consume them)
    used_orphans = {g for g, slk in orphan_slacks.items() if slk.solution_value() > 1e-9}

    stat_label = STATUS_MAP.get(status, "UNKNOWN")
    n_base = sum(1 for v in variants if v.var_id.count("|") == 1)
    total_obj = solver.Objective().Value()

    # Cost share: sum x_r * cost_component across active variants
    share_names = ["logistics", "  items", "  fluid", "  heat", "size", "mods", "port", "raw"]
    totals = {k: 0.0 for k in share_names}
    for rec in active:
        v = var_by_id.get(rec["var_id"])
        if v is None:
            continue
        f = rec["flow"]
        totals["logistics"] += f * v.cost_logistics
        totals["  items"]   += f * v.cost_item
        totals["  fluid"]   += f * v.cost_fluid
        totals["  heat"]    += f * v.cost_heat
        totals["size"]      += f * v.cost_size
        totals["mods"]      += f * v.cost_mods
        totals["port"]      += f * v.cost_port
        totals["raw"]       += f * v.cost_raw

    path = os.path.join(OUT_DIR, "diagnostics.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"Pyanodon LP Diagnostics\n")
        fh.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        fh.write(f"=== LP Structure ===\n")
        fh.write(f"Variants (base):  {n_base}\n")
        fh.write(f"Variants (total): {len(variants)}\n")
        fh.write(f"Variables:        {solver.NumVariables()}\n")
        fh.write(f"Constraints:      {solver.NumConstraints()}\n")
        fh.write(f"Status:           {stat_label}\n")
        fh.write(f"Objective:        {total_obj:.6f}\n\n")

        fh.write(f"=== Cost shares (total objective = {total_obj:.4f}) ===\n")
        fh.write(f"# Each row: sum of x_r * cost_component across all active variants.\n")
        fh.write(f"# logistics = items + fluid + heat  (sum of three components below)\n")
        fh.write(f"#   items   = item_flow * {ITEM_LOGISTICS_COST} per run\n")
        fh.write(f"#   fluid   = fluid_flow * {FLUID_LOGISTICS_COST} per run\n")
        fh.write(f"#   heat    = heat_flow * {HEAT_LOGISTICS_COST} per run\n")
        fh.write(f"# size      = tiles * et * {SIZE_COST} per run\n")
        fh.write(f"# mods      = module-slots * et * {MODULE_COST} per run\n")
        fh.write(f"# port      = n_i/o_ports * et * {PORT_COST} per run\n")
        fh.write(f"# raw       = output * mining_penalty * {RAW_RESOURCE_COST} per run\n\n")
        for name in share_names:
            val = totals[name]
            pct = 100.0 * val / total_obj if total_obj > 0 else 0.0
            fh.write(f"  {name:<10}  {val:10.4f}  ({pct:5.1f}%)\n")
        fh.write("\n")

        fh.write(f"=== Orphan inputs ({len(orphan_goods)}) ===\n")
        fh.write(f"# No accessible recipe produces these goods.\n")
        fh.write(f"# Usage is penalised at {ORPHAN_PENALTY:.0f}/unit in the objective.\n")
        if used_orphans:
            fh.write(f"# Starred (*) goods were consumed despite the penalty - investigate.\n")
        fh.write("\n")
        for g in orphan_goods:
            sv = orphan_slacks[g].solution_value()
            marker = f" * ({sv:.4g}/s)" if g in used_orphans else ""
            fh.write(f"  {g}{marker}\n")

        fh.write(f"\n=== No-consumer byproducts overproduced ({len(byproduct_goods)}) ===\n")
        fh.write(f"# Goods no recipe consumes that the LP still produced (unavoidable joint\n")
        fh.write(f"# outputs).  Penalised at {DISPOSAL_PENALTY:.0f}/unit — a nonzero rate means a\n")
        fh.write(f"# real consumer/void recipe may be missing or mis-gated.\n\n")
        for g in byproduct_goods:
            fh.write(f"  {g}  ({byproduct_flow[g]:.4g}/s)\n")

        if disposal_relaxed:
            fh.write(f"\n=== Disposal-relaxed goods ({len(disposal_relaxed)}) ===\n")
            fh.write(f"# The main LP was initially INFEASIBLE due to unavoidable byproduct\n")
            fh.write(f"# surplus.  Phase-1 LP (sn-only) identified these balanced goods as\n")
            fh.write(f"# having production strictly greater than consumption no matter how\n")
            fh.write(f"# recipes are scaled; their constraints were relaxed from net=0 to\n")
            fh.write(f"# net>=0 (excess accumulates in storage / requires real disposal).\n\n")
            for g in sorted(disposal_relaxed):
                fh.write(f"  {g}\n")

        # TURD selections currently in effect.  Useful for verifying which
        # sub_techs are actually applied (None = not selected; missing master_tech
        # also means not selected — both treated as "not chosen" by apply_turd_selections).
        if turd_selections is not None:
            selected = sorted((m, s) for m, s in turd_selections.items() if s)
            unselected = sorted(m for m, s in turd_selections.items() if not s)
            fh.write(f"\n=== TURD selections ({len(selected)} chosen, "
                     f"{len(unselected)} explicit None) ===\n")
            fh.write(f"# Loaded from turd_selections.json.  None / missing master_tech\n")
            fh.write(f"# means no sub_tech chosen for that TURD (default state).\n\n")
            if selected:
                width = max(len(m) for m, _ in selected)
                for master, sub in selected:
                    fh.write(f"  {master:<{width}}  →  {sub}\n")
            if unselected:
                fh.write(f"\n  Explicit None (chosen but no sub_tech):\n")
                for m in unselected:
                    fh.write(f"    {m}\n")

        if eps_excluded:
            excl_sorted = sorted(eps_excluded)
            fh.write(f"\n=== Epsilon-excluded goods ({len(excl_sorted)}) ===\n")
            fh.write(f"# These balanced goods were excluded from epsilon-targeting because\n")
            fh.write(f"# forcing net_flow=ε on them (jointly) makes the LP infeasible.\n")
            fh.write(f"# Typical causes: closed barrel/canister cycles, 3-good production\n")
            fh.write(f"# loops, or cascading constraints from other excluded goods.\n")
            fh.write(f"# Shadow prices for these goods are unpinned (may be 0 if flow=0).\n\n")
            for g in excl_sorted:
                fh.write(f"  {g}\n")

    print(f"  Diagnostics:   {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_optimizer(turd_selections=None, write_files=True, use_patched=False,
                  return_solution=False, pre_solve_hook=None):
    """Run one full optimization pass.

    Reads TURD_SELECTIONS from the module global if turd_selections is None.
    When use_patched=True, reuses the cached base (no-TURD) variant list and
    regenerates only the slice affected by the current selection — much faster
    for the coordinate-descent search but skips cascade effects on TURD-invariant
    variant types (fuel conv, fluid temp, etc.).
    Returns (objective_value, status); objective_value is None if the LP fails.

    When return_solution=True, returns (objective_value, status, solution) where
    solution is a dict with the live solver objects (solver, flow_vars,
    constraints, variants, accessible_recipes, accessible_crafters, data) so an
    in-process caller (e.g. pyano_planner) can read per-variant flows and cost
    breakdowns without a JSON round-trip.  solution is None on LP failure.
    """
    if turd_selections is not None:
        global TURD_SELECTIONS
        TURD_SELECTIONS = turd_selections

    print("Loading data...")
    (data, crafters, modules_dict, specials, regular_beacons, diet_beacons,
     tech_prod, accessible_recipes, accessible_crafters,
     turd_module_effects, reachable_techs) = load_data()
    if SCIENCE_MILESTONE is not None:
        milestone_label = "packs: " + (", ".join(sorted(SCIENCE_MILESTONE)) or "(none)")
    else:
        milestone_label = "YAFC-accessible technologies"
    if SCIENCE_TARGET is not None:
        milestone_label += " → target: " + ", ".join(sorted(SCIENCE_TARGET))
    n_turd_direct   = sum(1 for t in data["technologies"] if t["name"].startswith("turd-"))
    n_inaccessible  = len(data["technologies"]) - len(reachable_techs)
    print(f"  {len(data['recipes'])} recipes, {len(data.get('mechanics', []))} mechanics, "
          f"{len(crafters)} crafters, {len(regular_beacons)} regular + "
          f"{len(diet_beacons)} diet AM/FM beacons")
    print(f"  YAFC inaccessible: {n_turd_direct} turd-* + {n_inaccessible - n_turd_direct} other "
          f"= {n_inaccessible} techs excluded (incl. turd chains, legacy, unreachable)")
    print(f"  Tech filter: {milestone_label} "
          f"→ {len(accessible_recipes)} accessible recipes, "
          f"{len(accessible_crafters)} accessible crafters")
    print(f"  TURD selections: {len(TURD_SELECTIONS)} chosen, "
          f"{len(turd_module_effects)} crafter(s) with module-effects bonuses")

    print("\nGenerating variants...")
    if use_patched:
        turd_defs = load_turd_definitions()
        variants = generate_variants_patched(
            data, crafters, modules_dict, specials,
            regular_beacons, diet_beacons, tech_prod,
            accessible_recipes, accessible_crafters,
            turd_module_effects, turd_defs, TURD_SELECTIONS)
        print(f"  Patched variants:             {len(variants):5d} "
              f"(base cache + {len(_compute_turd_diff(turd_defs, TURD_SELECTIONS)[0])} "
              f"affected recipes / "
              f"{len(_compute_turd_diff(turd_defs, TURD_SELECTIONS)[1])} crafters)")
    else:
        variants = generate_all_variants(data, crafters, modules_dict, specials,
                                         regular_beacons, diet_beacons, tech_prod,
                                         accessible_recipes, accessible_crafters,
                                         turd_module_effects=turd_module_effects,
                                         reachable_techs=reachable_techs)

    # Orphan handling — default is filter; --orphan re-enables penalty behaviour.
    # Filtering drops variants that consume goods with no producer in the LP, iterated
    # to fixpoint.  Removes the ORPHAN_PENALTY=1e5 slack column (the lone outlier in c).
    # Critical-path variants (backward-reachable from PRODUCTION_TARGETS) are exempt
    # from the cascade; their orphan inputs get reduced-penalty LP slack instead.
    critical_orphan_goods: set = set()
    if not KEEP_ORPHAN_PENALTY:
        kept, dropped, orphans, critical_orphan_goods = _filter_orphan_consumers(variants)
        if orphans:
            print(f"  Orphan filter: dropped {len(dropped)} variant(s) consuming "
                  f"{len(orphans)} orphan good(s) "
                  f"[{', '.join(orphans[:5])}{', ...' if len(orphans) > 5 else ''}]")
            if critical_orphan_goods:
                print(f"  Critical-path orphan goods (raw-resource slack at "
                      f"{ORPHAN_PENALTY//100:.0f}/unit): "
                      f"[{', '.join(sorted(critical_orphan_goods)[:5])}"
                      f"{', ...' if len(critical_orphan_goods) > 5 else ''}]")
            variants = kept

    # NB: the dead-end pure-byproduct prune (_filter_pure_byproduct_producers) has been
    # retired — no-consumer goods are now kept in the LP and handled by the forcing-risk
    # disposal-slack scheme in _do_build_and_solve (one path for both --epsilon and default
    # mode).  Dead-end-only no-consumer goods get pinned at net=0 with no slack, which forces
    # their dead-end producers to zero exactly as the prune did, so the no-ε optimum is
    # unchanged, while --epsilon can now price every pure byproduct.

    # Write all_variants.txt after orphan filtering so the file matches the LP exactly.
    # The filter's console output ("dropped N variant(s)") documents what was removed.
    if VERBOSE and write_files:
        _write_all_variants(variants)

    # # Check that every production target good has at least one producer variant.
    # # If not, the LP constraint for that good is never built → LP silently solves
    # # at 0 production and reports OPTIMAL, which is very confusing to diagnose.
    # for target_good in PRODUCTION_TARGETS:
    #     if not any(target_good in v.outputs for v in variants):
    #         print(f"\nERROR: No variant produces '{target_good}' after orphan filtering.")
    #         if target_good == RESEARCH_GOOD:
    #             print("  All lab variants were dropped — likely an orphan cascade in the")
    #             print("  science-pack supply chain. Run _diag_find_missing_techs.py to")
    #             print("  identify which RESEARCHED_TECHNOLOGIES entries are still needed.")
    #         return None, None

    print("\nSolving LP...")
    # Epsilon targets pin shadow prices on every LP good (strict lb=ub=ε for balanced,
    # lb=ε/ub=inf for pure byproducts) at the cost of ~Σ ε×dual inflation in the
    # objective.  TURD search trials run with use_patched=True and skip the epsilon
    # machinery — search only ranks objectives between trials and doesn't need duals,
    # so the small inflation isn't worth the extra LP setup.
    # Optional caller hook to perturb variant objective coefficients in place
    # before the LP is built (e.g. pyano_planner's continuity tie-break, which
    # discounts variants whose structure was used at the previous milestone).
    # Cost-breakdown fields (cost_*) are left untouched, so downstream reporting
    # off those fields is unaffected by the perturbation.
    if pre_solve_hook is not None:
        pre_solve_hook(variants)

    want_eps = (not use_patched) and EPSILON_TARGETS
    if CONSOLIDATE and not use_patched:
        # Solve once, then re-solve taxing low-usage recipes so production consolidates into
        # fewer, larger builds (soft penalty — never infeasible).  Off the TURD-search path
        # (use_patched), which ranks raw objectives between trials.
        solver, flow_vars, constraints, orphan_slacks, status = _solve_with_consolidation(
            variants, want_eps, critical_orphan_goods)
    else:
        solver, flow_vars, constraints, orphan_slacks, status = build_and_solve(
            variants, epsilon_targets=want_eps,
            critical_orphan_goods=critical_orphan_goods)
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        print("No solution found.")
        return (None, status, None) if return_solution else (None, status)

    # Re-derive context for Layer-1 invariant checks.  These functions are cheap
    # (≪10 ms) and the duplication is preferable to plumbing them through every
    # variant-generation path.
    goods_dict = {i["name"]: i for i in data["items"]}
    goods_dict.update({f["name"]: f for f in data["fluids"]})
    fuel_groups = _build_fuel_groups(crafters, goods_dict, accessible_crafters)
    lab_weights, _ = synthesize_lab_recipe(data["technologies"])

    # The coverage ledger reflects the most recent FULL generation; on the patched
    # TURD-search path it doesn't match the trial's variant set, so pass None there
    # (skip the coverage checks — the base cache was validated when first built).
    validate_solution(flow_vars, constraints, variants, orphan_slacks,
                      accessible_recipes=accessible_recipes,
                      accessible_crafters=accessible_crafters,
                      lab_weights=lab_weights, fuel_groups=fuel_groups,
                      turd_module_effects=turd_module_effects,
                      epsilon_targets=want_eps,
                      coverage_ledger=(None if use_patched else _GENERATION_LEDGER),
                      disposal_slacks=getattr(solver, "_disposal_slacks", {}),
                      production_targets=PRODUCTION_TARGETS,
                      objective=solver.Objective().Value())
    if write_files:
        write_outputs(solver, flow_vars, constraints, variants, status, orphan_slacks,
                      turd_module_effects=turd_module_effects,
                      accessible_recipes=accessible_recipes,
                      turd_selections=TURD_SELECTIONS,
                      eps_excluded=_last_eps_excluded)
    if return_solution:
        solution = {
            "solver": solver,
            "flow_vars": flow_vars,
            "constraints": constraints,
            "variants": variants,
            "orphan_slacks": orphan_slacks,
            "accessible_recipes": accessible_recipes,
            "accessible_crafters": accessible_crafters,
            "data": data,
        }
        return solver.Objective().Value(), status, solution
    return solver.Objective().Value(), status


def _resolve_turd_selections(spec):
    """Resolve the --turds CLI value into a {master_tech: sub_tech} dict.

    spec values:
      'none'  → empty dict (no TURDs)
      'saved' → load out/turd_selections.json (error if missing)
      'auto'  → saved if file exists, else empty (default)
      PATH    → load from the given JSON file
    """
    saved_path = os.path.join(os.path.dirname(__file__), "out", "turd_selections.json")
    # utf-8-sig tolerates BOMs that some editors / `Out-File -Encoding utf8` add.
    if spec == "none":
        return {}
    if spec == "saved":
        if not os.path.exists(saved_path):
            sys.exit(f"--turds saved: {saved_path} does not exist; "
                     f"run pyano_turd_search.py first.")
        with open(saved_path, encoding="utf-8-sig") as f:
            return json.load(f)
    if spec == "auto":
        if os.path.exists(saved_path):
            print(f"Loading TURD selections from {saved_path} (override with --turds none).")
            with open(saved_path, encoding="utf-8-sig") as f:
                return json.load(f)
        return {}
    with open(spec, encoding="utf-8-sig") as f:
        return json.load(f)


def main():
    global VERBOSE, EPSILON_TARGETS, KEEP_ORPHAN_PENALTY, DATA_FILE, OUT_DIR
    global CONSOLIDATE, CONSOLIDATION_STRENGTH, CONSOLIDATION_DELTA_FRAC, CONSOLIDATION_ITERS
    global ALLOW_VARIABLE_POWER_SOURCES, LAB_FRONTIER_PATH
    global MAX_CREATURE_LEVEL_DEFAULT, MAX_CREATURE_LEVEL
    import argparse
    parser = argparse.ArgumentParser(description="Pyanodon factory LP optimizer")
    parser.add_argument("--turds", default="auto", metavar="SRC",
                        help="TURD selections: 'none' (empty), 'saved' "
                             "(out/turd_selections.json), 'auto' (saved if exists, default), "
                             "or a JSON file path.")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress extra diagnostic files: all_variants.txt, "
                             "anomalies.txt, diagnostics.txt, shadow_prices.json, "
                             "reduced_costs.json, active_recipes.json, lp_model.lp. "
                             "factory_summary.json is always written.")
    parser.add_argument("--orphan", action="store_true",
                        help="Restore ORPHAN_PENALTY=1e5 slack-column behaviour for "
                             "orphan-input goods (no producer in LP).  Default is to "
                             "filter such variants out (smaller objective dynamic range, "
                             "better GLOP conditioning).  Use --orphan to debug LPs where "
                             "the filter cascades unexpectedly.")
    parser.add_argument("--keep-pure", action="store_true",
                        help="DEPRECATED / no-op: keeping no-consumer (pure-byproduct) goods "
                             "in the LP is now always on (the dead-end prune was retired).  "
                             "No-consumer goods are pinned at net=0 (or ε under --epsilon) with "
                             "a DISPOSAL_PENALTY slack only on forcing-risk joint byproducts.  "
                             "Accepted for backward compatibility but has no effect.")
    parser.add_argument("--epsilon", action="store_true",
                        help="Enable epsilon-target mode: pin shadow prices by forcing "
                             "a tiny production floor (ε=1e-10) on every balanced/byproduct "
                             "good.  Without --epsilon (default), GLOP solves cleanly and "
                             "shadow prices are direct LP duals — goods with zero primal flow "
                             "may get dual 0.  With --epsilon, shadow prices are more complete "
                             "but GLOP may hit ABNORMAL, triggering HIGHS fallback + a second "
                             "GLOP solve to recover correct duals (~3 s extra).")
    parser.add_argument("--allow-variable-power", action="store_true",
                        help="Model variance-prone renewable generators (solar panels, "
                             "HAWT/VAWT/multiblade wind turbines, anti-solar, Solar Updraft "
                             "Tower) as steady-state sources.  Off by default because their "
                             "day/night & wind variance and the accumulator buffering they "
                             "require are not modelled, so the LP would treat them as "
                             "unrealistically cheap baseload.  Constant-output renewables "
                             "(tidal, microwave receiver) are modelled either way.")
    parser.add_argument("--data-file", default=DATA_FILE, metavar="PATH",
                        help="Path to Factorio data JSON export. "
                             "Default: factorio_data_hardmode_pyblock.json (PyBlock + PyHardMode). "
                             "Other exports: factorio_data_pyblock.json, "
                             "factorio_data_hardmode.json, factorio_data.json.")
    parser.add_argument("--science-level", type=int, default=None, metavar="N",
                        help=f"Override SCIENCE_LEVEL (0..{len(SCIENCE_PACK_ORDER)}). "
                             "Re-derives SCIENCE_MILESTONE, SCIENCE_TARGET, and the "
                             "L0/L1 bootstrap config (RESEARCHED_TECHNOLOGIES, "
                             "RECIPES_HIGHEST_TIER_ONLY, PRODUCTION_TARGETS).")
    parser.add_argument("--out-dir", default=OUT_DIR, metavar="PATH",
                        help="Output directory for all written files (factory_summary.json, "
                             "lp_relaxations.json, diagnostics, etc.). Default: 'out'.")
    parser.add_argument("--consolidate", nargs="?", type=float,
                        const=CONSOLIDATION_STRENGTH, default=None, metavar="STRENGTH",
                        help="Penalise low-usage recipes so production consolidates into fewer, "
                             "larger builds (soft reweighted-L1 fixed charge per recipe — the "
                             "mirror of pyano_planner's continuity discount).  Optional value = "
                             "strength α as a fraction of the mean active-recipe capital (default "
                             f"{CONSOLIDATION_STRENGTH}); higher ⇒ more aggressive consolidation "
                             "and a higher real-cost premium.  Soft penalty, so the LP never goes "
                             "infeasible (a recipe needed for byproduct balance still runs, just "
                             "pays).  Adds one extra LP solve per pass.  Off by default.")
    parser.add_argument("--consolidate-delta", type=float, default=CONSOLIDATION_DELTA_FRAC,
                        metavar="FRAC",
                        help="Sliver/real threshold δ as a fraction of mean recipe capital "
                             f"(default {CONSOLIDATION_DELTA_FRAC}).  Recipes below δ are treated "
                             "as slivers and penalised hardest.")
    parser.add_argument("--consolidate-iters", type=int, default=CONSOLIDATION_ITERS,
                        metavar="N",
                        help=f"Reweight passes (default {CONSOLIDATION_ITERS}; each adds one LP "
                             "solve).  1 is usually enough.")
    parser.add_argument("--lab-frontier", default=LAB_FRONTIER_DEFAULT, metavar="PATH",
                        help=f"Lab-layout frontier file (P5; default ON, {LAB_FRONTIER_DEFAULT}). "
                             "The LP picks the cheapest buildable vat-brain/lab layout per level "
                             "(a _lab_science pack-bundle recipe + a layout×cartridge-tier family).")
    parser.add_argument("--no-lab-frontier", action="store_true",
                        help="Disable the layout frontier; use the legacy single vat-brain density.")
    parser.add_argument("--max-creature-level", type=int, default=None, metavar="N",
                        help=f"Cap PyAlienLife animal/plant module tiers at mkN "
                             f"(default {MAX_CREATURE_LEVEL_DEFAULT}).  Sets the default for "
                             "every creature family (higher tiers need deep bootstrap loops "
                             "in-game).  Does NOT affect regular speed/prod/efficiency modules, "
                             "py-sawblade, or vatbrain.  N must be >= 1.")
    args = parser.parse_args()
    VERBOSE = not args.quiet
    EPSILON_TARGETS = args.epsilon
    KEEP_ORPHAN_PENALTY = args.orphan
    # No-consumer goods are always kept in the LP now (the dead-end prune was retired); the
    # forcing-risk disposal-slack scheme handles them in both default and --epsilon mode, so
    # --keep-pure is a no-op (accepted for backward compatibility).
    if args.keep_pure and VERBOSE:
        print("[info] --keep-pure is now the default behaviour (flag has no effect)")
    DATA_FILE = args.data_file
    OUT_DIR = args.out_dir
    ALLOW_VARIABLE_POWER_SOURCES = args.allow_variable_power
    if args.consolidate is not None:
        CONSOLIDATE = True
        CONSOLIDATION_STRENGTH = args.consolidate
        CONSOLIDATION_DELTA_FRAC = args.consolidate_delta
        CONSOLIDATION_ITERS = max(1, args.consolidate_iters)
    # Frontier is default ON; the actual load is lazy (_ensure_lab_frontier at
    # lab-variant generation).  --no-lab-frontier reverts to the legacy density.
    LAB_FRONTIER_PATH = None if args.no_lab_frontier else args.lab_frontier
    if args.max_creature_level is not None:
        if args.max_creature_level < 1:
            sys.exit(f"--max-creature-level: must be >= 1 (got {args.max_creature_level})")
        MAX_CREATURE_LEVEL_DEFAULT = args.max_creature_level
        MAX_CREATURE_LEVEL = {fam: MAX_CREATURE_LEVEL_DEFAULT
                              for fam in _CREATURE_MODULE_FAMILIES}
    if args.science_level is not None:
        if not 0 <= args.science_level <= len(SCIENCE_PACK_ORDER):
            sys.exit(f"--science-level: must be in 0..{len(SCIENCE_PACK_ORDER)} "
                     f"(got {args.science_level})")
        _apply_science_level(args.science_level)
    selections = _resolve_turd_selections(args.turds)
    run_optimizer(turd_selections=selections)


if __name__ == "__main__":
    main()



