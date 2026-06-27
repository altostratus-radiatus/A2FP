# A2FP — Automated Factory Planner for Pyanodon's

A linear-programming optimizer that designs the **cheapest factory** for the
[PyAnodons](https://github.com/pyanodon) Factorio modpack. Given a science
target, it chooses recipes, crafting machines, module/beacon loadouts, and
raw-resource extraction rates to minimise a weighted build-and-operate cost —
then turns the per-tier optima into a single **min-player-time build plan** you
can view in [YAFC](https://github.com/have-fun-was-taken/yafc-ce).

It targets the full Py stack: **Pyanodon's base + PyHighTech +
PyAlternativeEnergy + PyAlienLife + PyBlock + PyHardMode** (PyStarExpedition is
not modelled).

> ⚠️ **This is a research/optimization tool, not a mod.** It reads a JSON dump of
> Factorio's prototype data, solves an LP, and writes results + an optional YAFC
> project. It does not run inside the game.

---

## What it answers

- **"What is the cheapest factory at one science level?"** — `pyano_optimizer.py`
  solves an LP over every `(recipe × crafter × prod-module × beacon)` combination
  to produce a target good (default: research) at minimum weighted cost.
- **"Which permanent T.U.R.D. upgrade choices are best?"** — `pyano_turd_search.py`
  runs a coordinate-descent search over PyAlienLife's per-force upgrade choices.
- **"What single factory should I actually build and grow across all 12 tiers to
  minimise total player time?"** — `pyano_planner.py` solves every milestone and
  stitches the optima into one expand-only build plan.
- **"Show me that plan in a calculator UI."** — the YAFC project exporter
  (`yafc_export/`) renders any plan tier as a viewable `.yafc` project.

---

## How it fits together (two repositories)

This optimizer consumes a JSON export of Factorio's prototype data produced by a
**companion fork of YAFC-CE**. Clone both repos as **siblings** inside any parent
directory of your choosing:

```
<any parent dir>/
├── A2FP/            ← this repo (the optimizer)
└── yafc-ce/         ← the data-export fork (clone alongside; separate repo, GPL-3.0)
```

The parent directory is just wherever you keep the two checkouts — it is not part
of either repo. Only the **sibling** relationship matters: the optimizer's default
data path is `..\yafc-ce\factorio_data_hardmode_pyblock.json`, so as long as
`yafc-ce/` sits next to this repo, it works with no configuration.

- **Export fork:** the
  [`a2fp-export` branch](https://github.com/altostratus-radiatus/yafc-ce/tree/a2fp-export)
  of [a fork of Yafc-CE/yafc-ce](https://github.com/altostratus-radiatus/yafc-ce)
  — produces `factorio_data*.json` and imports finished plans back into `.yafc`
  projects. Clone it and check out that branch:
  `git clone -b a2fp-export https://github.com/altostratus-radiatus/yafc-ce.git`
  (the fork's `master` mirrors upstream; the export tooling lives on
  `a2fp-export`). See its `FORK-NOTES.md` for what diverges from upstream.

The two programs communicate only through JSON files — they share no source code.

```
yafc-ce/CommandLineToolExample (C#)
  reads Factorio data + mods  →  factorio_data*.json   (~16 MB)

turd_parser.py
  reads PyAlienLife mod zip    →  out/turd_definitions.json

pyano_optimizer.py
  reads factorio_data.json + turd_definitions.json
  solves the LP               →  out/factory_summary.json + diagnostics

pyano_turd_search.py
  orchestrates many optimizer runs  →  out/turd_selections.json

pyano_planner.py
  solves the LP at every science level, builds a min-player-time plan
                              →  out/plan/

yafc_export/yafc_plan_export.py  +  yafc-ce import-plan
  renders a plan tier         →  a viewable .yafc project
```

---

## View the finished plans (no optimizer build required)

This repo ships **pre-built YAFC project files** — one per science tier — under
[`yafc_export/out/`](yafc_export/out/): `plan_L0.yafc` … `plan_L11.yafc`, where
`L<N>` is the science tier (**L0** = bootstrap factory, **L11** = full endgame).
Each project lays out that tier's cheapest factory: the chosen recipes, machines,
module/beacon loadouts, fuel splits, and building counts.

To browse them you only need the YAFC GUI and the Py modset — **no Python, .NET,
or solver**:

1. Install [YAFC-CE](https://github.com/Yafc-CE/yafc-ce) (a standalone GUI app)
   and point it at your Factorio install with the PyAnodons mods enabled — the
   same modset the plans were built against. YAFC loads that data when it opens
   the project, so the items and recipes resolve.
2. Open any `plan_L<N>.yafc` from `yafc_export/out/`.

The `-autosave-*` files YAFC writes next to them are intentionally not included.
To regenerate the projects after changing the model, run `pyano_planner.py` then
the yafc-ce `import-plan` command (see [`yafc_export/CLAUDE.md`](yafc_export/CLAUDE.md)).

---

## Prerequisites

- **Factorio** with the Py modpack installed (you need the real game data + mods).
- The **yafc-ce export fork** — its [`a2fp-export` branch](https://github.com/altostratus-radiatus/yafc-ce/tree/a2fp-export), checked out as a sibling `yafc-ce/` — and the **.NET 8 SDK** to build it.
- **Python 3.10+**.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

(`ortools` for the LP/CP-SAT solvers, `numpy` + `matplotlib` for analysis and
the planner's Pareto plots.)

---

## Quickstart

At the repo root there is a convenience PowerShell script,
[`run_tools.ps1`](run_tools.ps1) — **edit the paths at the top** to point at
your Factorio install, mods folder, and the sibling `yafc-ce/` checkout:

```powershell
# 1. Export Factorio data via the yafc-ce fork (writes factorio_data*.json)
.\run_tools.ps1 -Export        # default: PyBlock + PyHardMode variant
.\run_tools.ps1 -ExportAll     # all four mod-combination variants

# 2. Solve the LP
.\run_tools.ps1 -Optimize

# both in sequence (the default)
.\run_tools.ps1
```

Or run the pieces directly from the repo root:

```bash
python pyano_optimizer.py                 # solve the default tier
python pyano_turd_search.py               # find the best T.U.R.D. choices
python pyano_planner.py                   # build the multi-tier plan
python _check_all_levels.py               # verification sweep (all tiers × modes)
```

Results land in `out/` — start with [`out/factory_summary.json`](out/) (active
recipe flows and per-good balances).

---

## Command reference

### Optimizer — `pyano_optimizer.py`

```bash
python pyano_optimizer.py                 # --turds auto (loads out/turd_selections.json if present)
python pyano_optimizer.py --turds none    # force no TURDs
python pyano_optimizer.py --science-level N   # override science tier (0..11)
python pyano_optimizer.py --data-file PATH    # use a non-default factorio_data*.json
python pyano_optimizer.py --epsilon       # two-pass per-good ε for shadow-price pinning
python pyano_optimizer.py --consolidate   # tax low-usage recipes → fewer, larger builds
python pyano_optimizer.py --quiet         # only factory_summary.json + lp_relaxations.json
```

The default objective produces `research`/s at a tier-dependent rate. See
[CLAUDE.md](CLAUDE.md) for the full flag list and architecture.

### T.U.R.D. search — `pyano_turd_search.py`

```bash
python pyano_turd_search.py               # 4 workers (default)
python pyano_turd_search.py --workers 1   # serial (debug)
```

Saves the best upgrade combination to `out/turd_selections.json`.

### Planner — `pyano_planner.py`

```bash
python pyano_planner.py                    # baseline catalog + continuity plan
python pyano_planner.py --proactive        # also the DP rebuild-schedule plan
python pyano_planner.py --pareto           # also the effort-vs-wait Pareto curve
python pyano_planner.py --gamma 0.05       # time-vs-effort weight
```

Writes `out/plan/`. Always plans around the saved TURDs.

### Verification sweep — `_check_all_levels.py`

```bash
python _check_all_levels.py                # all 12 tiers × both ε-modes × default data file
python _check_all_levels.py --levels 5 7 8 # specific tiers only
python _check_all_levels.py --data-file A.json B.json   # parallel across data files
```

Exit code is 0 iff every solve passed. The headline correctness harness.

### YAFC project export — `yafc_export/`

Turns `out/plan/plan_level_*.json` into a viewable `.yafc` project. See
[`yafc_export/CLAUDE.md`](yafc_export/CLAUDE.md) for the full pipeline. Pre-built
results for every tier are committed under `yafc_export/out/` — see *View the
finished plans* above to open them with no build.

---

## Key outputs (`out/`)

| File | Contents |
|---|---|
| `factory_summary.json` | Main result — active recipe flows, per-good balances |
| `turd_selections.json` | Best T.U.R.D. combination found by the search |
| `lp_relaxations.json` | Every disposal/orphan slack and ε-exclusion used in the solve |
| `shadow_prices.json` | Dual value (marginal cost) per good |
| `lp_model.lp` | The full LP, for external solvers |
| `diagnostics.txt` / `anomalies.txt` | Solver stats and layer-2 diagnostics |
| `plan/` | Planner output: per-tier optima + the continuity build plan + `pareto.png` |

`out/` is git-ignored (everything in it is reproducible); only the small
`turd_selections.json` is committed so the optimizer runs out-of-the-box.

---

## How it works (in brief)

The optimizer builds one LP flow variable per
`(recipe × crafter × productivity-module level × beacon count)` combination,
constrains every good to balance (Pyanodons' "force reprocessing" design — net
production = 0 for intermediates, ≥ target for the goal, with penalised disposal
/ orphan slacks only where balance is genuinely impossible), and minimises a
weighted cost over logistics, building size, modules, ports, and raw resources.
It solves with OR-Tools GLOP and includes extensive invariant checks, a Phase-1
infeasibility-diagnosis pass, and a per-good shadow-price (`--epsilon`) mode.

The deep design rationale — the fuel/heat energy models, fluid-temperature
acceptance pools, the T.U.R.D. integratability gate, solver quirks, and the
planner's player-time model — lives in [**CLAUDE.md**](CLAUDE.md) and
[`yafc_export/CLAUDE.md`](yafc_export/CLAUDE.md).

---

## Repository scripts

| File | Role |
|---|---|
| `pyano_optimizer.py` | Main LP solver |
| `pyano_turd_search.py` | Coordinate-descent T.U.R.D. search |
| `pyano_planner.py` | Multi-milestone min-player-time build planner |
| `turd_parser.py` | Extracts T.U.R.D. definitions from the PyAlienLife mod zip |
| `_check_all_levels.py` | Parallel verification sweep |
| `_highs_helper.py` | Subprocess HIGHS solver for the optional HIGHS fallback path |
| `vatbrain_layout.py`, `vatbrain_cpsat.py` | Lab/vatbrain layout search → `out/vatbrain_frontier.json` (the LP's lab-density frontier) |
| `finite_build_export.py`, `_add_finite_to_json.py` | Finite-build export + frontier annotation for the vatbrain search |
| `yafc_export/` | YAFC project exporter |
| `tests/` | Test suite (`pytest`) |

This repository ships the toolchain above plus the vatbrain layout search. The
~190 one-off diagnostic/analysis scripts written during development (`_*.py`,
`check_*.py`, …) are intentionally **not** published.

---

## License & acknowledgements

This optimizer is released under the [MIT License](LICENSE).

- Factorio data extraction is built on
  [YAFC-CE](https://github.com/Yafc-CE/yafc-ce) (GPL-3.0); the companion export
  fork is a separate repository under its own license.
- Built for the [PyAnodons](https://github.com/pyanodon) modpack by the Py team.
- Factorio is a trademark of Wube Software.
