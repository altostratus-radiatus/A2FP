"""CP-SAT cell designer for vatbrain/lab builds.

Instead of hardcoding support-routing strategies, this lets OR-Tools CP-SAT
*design the whole cell*: labs are fixed on a swept lattice, and the solver places
vatbrains + every support entity (regular/long inserters, requester chests, power
poles) jointly, subject to the validity rules, minimising vatbrains for a target
effects/lab.  Because the supply constraints require a free tile next to every
machine, the solver is forced to leave the routing gaps itself -- the reference
build's structure falls out rather than being templated.

Built in layers (each adds constraints, all checked by vatbrain_layout.validate):
  L1  non-overlap + coverage(>=E) + minimise vatbrains          [this file, done]
  L2  cartridge supply (chest -> inserter -> vatbrain)
  L3  science supply   (chest -> inserter -> lab; daisy later)
  L4  power coverage   (pole within range of every machine/inserter)
  (connectivity + science throughput verified by validate() post-solve)
"""
from ortools.sat.python import cp_model

import vatbrain_layout as vl
from vatbrain_layout import (Placed, Cell, footprint, Throughput, DEFAULT_THROUGHPUT,
                             _NORMALS, _DROP_FOR_NORMAL, _edge_tiles)

_DIRS = vl.DIRECTIONS


def _vat(t):
    return Placed("vatbrain", t[0], t[1])


def _feeders(target, freeset, W, H):
    """Candidate feeders (inserter tile p, drop dir, reach, source s) dropping
    into `target` from outside, with the inserter tile p on a free tile."""
    for n in _NORMALS:
        drop = _DROP_FOR_NORMAL[n]
        for Te in _edge_tiles(target, n, W, H):
            for reach in (1, 2):
                p = ((Te[0] + n[0] * reach) % W, (Te[1] + n[1] * reach) % H)
                s = ((Te[0] + n[0] * 2 * reach) % W, (Te[1] + n[1] * 2 * reach) % H)
                if p in freeset:
                    yield p, drop, reach, s


def design(W, H, lab_x, E, lab_w=5, thr: Throughput = DEFAULT_THROUGHPUT,
           time_limit=300.0, workers=8, verbose=False):
    """Joint single-stage CP-SAT.  Places labs (free y in column x=lab_x),
    vatbrains (x < lab_x), AND all support (cartridge inserters+chests, science
    daisy-flow) in ONE solve, so a vatbrain/lab is only placed where its support
    can actually be routed -- no support-blind two-phase, no arbitrary gap.
    Objective: most labs, then fewest vatbrains, then lean support.  Power poles
    are added by the greedy grid post-solve; validate() confirms the whole cell.

    Science is a capacity-limited flow on lab-anchor nodes (chest-feeds +
    spacing-6 daisy edges) so chains provably terminate at chests; caps come from
    the per-level inserter throughputs.  Returns (validated Cell, status) | None.
    """
    m = cp_model.CpModel()
    vat_region = {(x, y) for x in range(lab_x) for y in range(H)}
    lab_col = {(x, y) for x in range(lab_x, lab_x + lab_w) for y in range(H)}

    # --- vatbrains (x < lab_x), non-overlapping ---
    vanch = [t for t in sorted(vat_region) if footprint(_vat(t), W, H) <= vat_region]
    vat = {t: m.NewBoolVar(f"v{t}") for t in vanch}
    vcov = {}
    for t in vanch:
        for u in footprint(_vat(t), W, H):
            vcov.setdefault(u, []).append(t)
    for ts in vcov.values():
        if len(ts) > 1:
            m.AddAtMostOne(vat[t] for t in ts)

    # --- labs (free y; no overlap; no lab touched on both sides => a free edge) ---
    lab = {y: m.NewBoolVar(f"L{y}") for y in range(H)}
    labcov = {}                                   # lab-column tile -> covering anchors
    for y in range(H):
        for u in footprint(Placed("lab", lab_x, y), W, H):
            labcov.setdefault(u, []).append(y)
    for y in range(H):
        m.Add(sum(lab[(y + k) % H] for k in range(lab_w)) <= 1)
        m.Add(lab[(y - lab_w) % H] + lab[y] + lab[(y + lab_w) % H] <= 2)

    # --- support vars in the lab column ---
    sup = sorted(lab_col)
    chest = {t: m.NewBoolVar(f"c{t}") for t in sup}
    rins = {(t, d): m.NewBoolVar(f"i{t}{d}") for t in sup for d in _DIRS}
    lins = {(t, d): m.NewBoolVar(f"l{t}{d}") for t in sup for d in _DIRS}

    def ins_var(t, d, reach):
        return rins[(t, d)] if reach == 1 else lins[(t, d)]

    for u in sup:                                  # each lab-col tile: lab|chest|inserter
        m.AddAtMostOne([lab[a] for a in labcov.get(u, [])] + [chest[u]]
                       + [rins[(u, d)] for d in _DIRS] + [lins[(u, d)] for d in _DIRS])

    # --- coverage: every placed lab gets >= E effects ---
    for y in range(H):
        cvr = sum(vl.vatbrain_lab_effect_count(_vat(t), Placed("lab", lab_x, y), W, H) * vat[t]
                  for t in vanch)
        m.Add(cvr >= E).OnlyEnforceIf(lab[y])

    # --- cartridge: every placed vatbrain fed by a corridor inserter + chest ---
    for v in vanch:
        feeds = []
        for p, drop, reach, s in _feeders(_vat(v), lab_col, W, H):
            if s not in lab_col:
                continue
            ce = m.NewBoolVar("")
            m.AddImplication(ce, ins_var(p, drop, reach))
            m.AddImplication(ce, chest[s])
            feeds.append(ce)
        m.Add(sum(feeds) >= vat[v]) if feeds else m.Add(vat[v] == 0)

    # --- science: flow on lab-anchor nodes, conservation == lab[y] ---
    cap = {1: max(1, int(thr.inserter_regular // thr.science_per_lab)),
           2: max(1, int(thr.inserter_long // thr.science_per_lab))}
    inflow = [[] for _ in range(H)]
    outflow = [[] for _ in range(H)]
    for a in range(H):
        # chest-feed: an inserter drops into lab@a sourcing a chest
        ces = []
        for p, drop, reach, s in _feeders(Placed("lab", lab_x, a), lab_col, W, H):
            if s not in lab_col:
                continue
            ce = m.NewBoolVar("")
            m.AddImplication(ce, ins_var(p, drop, reach))
            m.AddImplication(ce, chest[s])
            ces.append((ce, cap[reach]))
        if ces:
            fc = m.NewIntVar(0, sum(c for _, c in ces), "")
            m.Add(fc <= sum(c * ce for ce, c in ces))
            inflow[a].append(fc)
        # spacing-6 daisy: inserter in the gap row (a+lab_w) between lab@a and lab@b
        b = (a + lab_w + 1) % H
        gap_y = (a + lab_w) % H
        ab = [rins[((x, gap_y), "S")] for x in range(lab_x, lab_x + lab_w)]   # a feeds b
        ba = [rins[((x, gap_y), "N")] for x in range(lab_x, lab_x + lab_w)]   # b feeds a
        f_ab = m.NewIntVar(0, cap[1], "")
        m.Add(f_ab <= cap[1] * sum(ab))
        m.Add(f_ab <= cap[1] * lab[a])
        m.Add(f_ab <= cap[1] * lab[b])
        outflow[a].append(f_ab)
        inflow[b].append(f_ab)
        f_ba = m.NewIntVar(0, cap[1], "")
        m.Add(f_ba <= cap[1] * sum(ba))
        m.Add(f_ba <= cap[1] * lab[a])
        m.Add(f_ba <= cap[1] * lab[b])
        outflow[b].append(f_ba)
        inflow[a].append(f_ba)
    for y in range(H):
        m.Add(sum(inflow[y]) - sum(outflow[y]) == lab[y])

    # --- objective: most labs, then fewest vatbrains, then lean support ---
    m.Maximize(1_000_000 * sum(lab.values()) - 1_000 * sum(vat.values())
               - (sum(chest.values()) + sum(rins.values()) + sum(lins.values())))

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_search_workers = workers
    if verbose:
        s.parameters.log_search_progress = True
    st = s.Solve(m)
    name = s.StatusName(st)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, name

    ents = [Placed("lab", lab_x, y) for y in range(H) if s.Value(lab[y])]
    ents += [_vat(t) for t in vanch if s.Value(vat[t])]
    for t in sup:
        if s.Value(chest[t]):
            ents.append(Placed("chest", t[0], t[1]))
        for d in _DIRS:
            if s.Value(rins[(t, d)]):
                ents.append(Placed("inserter", t[0], t[1], d))
            if s.Value(lins[(t, d)]):
                ents.append(Placed("long_inserter", t[0], t[1], d))

    occ = {}
    for e in ents:
        for u in footprint(e, W, H):
            occ[u] = e.kind
    vl._place_power(ents, occ, W, H)
    cell = Cell(W, H, ents)
    return (cell, name) if vl.is_valid(cell, thr) else (None, name + "+invalid")


def route_support(cell, thr: Throughput = DEFAULT_THROUGHPUT, time_limit=120.0,
                  workers=8):
    """Exact CP-SAT support router for a FIXED labs+vatbrains layout.

    The proper-support generalization of `design`'s joint model to arbitrary 2-D
    machine placement (vs the conservative greedy `vl.complete`): given a Cell of
    labs+vatbrains, it places cartridge inserters+chests and the science
    daisy-flow on the FREE tiles, minimising support, then adds poles + validates.
    Returns a fully-valid Cell or None (None = genuinely not routable here).

    Cartridge: every vatbrain needs a chest-sourced inserter on a free tile.
    Science: capacity-limited integer flow on the lab nodes -- each lab is fed by
    chest-feeds (inserter sourcing a free-tile chest) and/or daisy edges (inserter
    sourcing an adjacent lab), with per-lab conservation (net inflow == 1) and
    caps = floor(inserter_rate / science_per_lab).  Dense layouts have few free
    tiles, so the model is small and fast."""
    W, H = cell.W, cell.H
    labs = [(e.x, e.y) for e in cell.entities if e.kind == "lab"]
    vats = [(e.x, e.y) for e in cell.entities if e.kind == "vatbrain"]
    occ = set()
    for e in cell.entities:
        if e.kind in ("lab", "vatbrain"):
            occ |= footprint(e, W, H)
    free = [(x, y) for x in range(W) for y in range(H) if (x, y) not in occ]
    freeset = set(free)
    lab_at = {}                                    # tile -> lab index
    for i, L in enumerate(labs):
        for u in footprint(Placed("lab", L[0], L[1]), W, H):
            lab_at[u] = i

    m = cp_model.CpModel()
    chest = {t: m.NewBoolVar(f"c{t}") for t in free}
    rins = {(t, d): m.NewBoolVar(f"r{t}{d}") for t in free for d in _DIRS}
    lins = {(t, d): m.NewBoolVar(f"l{t}{d}") for t in free for d in _DIRS}

    def ins_var(t, d, reach):
        return rins[(t, d)] if reach == 1 else lins[(t, d)]

    for t in free:                                 # one role per free tile
        m.AddAtMostOne([chest[t]] + [rins[(t, d)] for d in _DIRS]
                       + [lins[(t, d)] for d in _DIRS])

    # cartridge: each vatbrain fed by a chest-sourced inserter
    for v in vats:
        feeds = []
        for p, drop, reach, s in _feeders(_vat(v), freeset, W, H):
            if s not in freeset:
                continue
            ce = m.NewBoolVar("")
            m.AddImplication(ce, ins_var(p, drop, reach))
            m.AddImplication(ce, chest[s])
            feeds.append(ce)
        if not feeds:
            return None
        m.Add(sum(feeds) >= 1)

    # science: capacity-limited flow over arbitrary lab nodes
    cap = {1: max(1, int(thr.inserter_regular // thr.science_per_lab)),
           2: max(1, int(thr.inserter_long // thr.science_per_lab))}
    inflow = [[] for _ in labs]
    outflow = [[] for _ in labs]
    for i, L in enumerate(labs):
        ces = []
        for p, drop, reach, s in _feeders(Placed("lab", L[0], L[1]), freeset, W, H):
            if s in freeset:                       # chest-feed (supply into lab i)
                ce = m.NewBoolVar("")
                m.AddImplication(ce, ins_var(p, drop, reach))
                m.AddImplication(ce, chest[s])
                ces.append((ce, cap[reach]))
            elif s in lab_at and lab_at[s] != i:   # daisy edge j -> i
                j = lab_at[s]
                f = m.NewIntVar(0, cap[reach], "")
                m.Add(f <= cap[reach] * ins_var(p, drop, reach))
                inflow[i].append(f)
                outflow[j].append(f)
        if ces:
            fc = m.NewIntVar(0, sum(c for _, c in ces), "")
            m.Add(fc <= sum(c * ce for ce, c in ces))
            inflow[i].append(fc)
    for i in range(len(labs)):
        m.Add(sum(inflow[i]) - sum(outflow[i]) == 1)

    m.Minimize(sum(chest.values()) + sum(rins.values()) + sum(lins.values()))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_search_workers = workers
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    ents = [Placed("lab", L[0], L[1]) for L in labs] + [_vat(v) for v in vats]
    for t in free:
        if s.Value(chest[t]):
            ents.append(Placed("chest", t[0], t[1]))
        for d in _DIRS:
            if s.Value(rins[(t, d)]):
                ents.append(Placed("inserter", t[0], t[1], d))
            if s.Value(lins[(t, d)]):
                ents.append(Placed("long_inserter", t[0], t[1], d))
    occ2 = {}
    for e in ents:
        for u in footprint(e, W, H):
            occ2[u] = e.kind
    vl._place_power(ents, occ2, W, H)
    out = Cell(W, H, ents)
    return out if vl.is_valid(out, thr) else None


# ---------------------------------------------------------------------------
# Free 2-D placement engine (labs + vatbrains on any tile)
# ---------------------------------------------------------------------------

def _perimeter(p, W, H):
    """Tiles directly adjacent to (outside) an entity footprint, wrapped."""
    fp = footprint(p, W, H)
    ring = set()
    for (x, y) in fp:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            u = ((x + dx) % W, (y + dy) % H)
            if u not in fp:
                ring.add(u)
    return ring


def _to_vat_origin(cell):
    """Translate a cell so a vatbrain anchor sits at (0,0) (matches the
    break_symmetry pin), so it can serve as a design_free warm-start hint."""
    vx, vy = next((e.x, e.y) for e in cell.entities if e.kind == "vatbrain")
    W, H = cell.W, cell.H
    return Cell(W, H, [Placed(e.kind, (e.x - vx) % W, (e.y - vy) % H, e.direction)
                       for e in cell.entities])


def design_free(W, H, E, thr: Throughput = DEFAULT_THROUGHPUT, time_limit=45.0,
                workers=8, support_slack=True, hint_cell=None,
                break_symmetry=False, verbose=False, seed=None):
    """Free 2-D placement of labs + vatbrains on ANY tile (touching / gapped /
    either axis), the general-configuration engine.  lab[t]/vat[t] booleans on
    every tile; per-tile non-overlap; every placed lab gets >= E vatbrain-effects
    (torus-wrapped); optional empty-perimeter `support_slack` (a cheap stand-in
    for "support can fit" -- NOT a buildability guarantee; gate with
    route_support).  Maximises labs, then minimises vatbrains.  Returns
    (cell_with_labs_and_vats_only, status) | (None, status).

    `hint_cell`: a Cell whose lab/vatbrain layout is fed as a solution hint
    (warm start, via m.AddHint) -- advisory, floors the result at the hint's
    quality without restricting the search (a better, structurally different
    layout is still found if one exists).  Use _to_vat_origin(column_solution)
    to crack the high-E tractability wall.
    `break_symmetry`: pin a vatbrain anchor at (0,0); the torus is
    translation-invariant so this excludes no genuinely distinct layout while
    removing the W*H translational multiplicity."""
    m = cp_model.CpModel()
    tiles = [(x, y) for x in range(W) for y in range(H)]
    lab = {t: m.NewBoolVar(f"L{t[0]}_{t[1]}") for t in tiles}
    vat = {t: m.NewBoolVar(f"V{t[0]}_{t[1]}") for t in tiles}

    # non-overlap: every tile covered by at most one machine footprint
    occ = {}
    for t in tiles:
        for u in footprint(Placed("lab", t[0], t[1]), W, H):
            occ.setdefault(u, []).append(lab[t])
        for u in footprint(Placed("vatbrain", t[0], t[1]), W, H):
            occ.setdefault(u, []).append(vat[t])
    for vs in occ.values():
        if len(vs) > 1:
            m.AddAtMostOne(vs)

    # coverage: each placed lab gets >= E effects (torus-wrapped counts)
    for lt in tiles:
        terms = []
        for vt in tiles:
            c = vl.vatbrain_lab_effect_count(Placed("vatbrain", vt[0], vt[1]),
                                             Placed("lab", lt[0], lt[1]), W, H)
            if c:
                terms.append(c * vat[vt])
        if terms:
            m.Add(sum(terms) >= E).OnlyEnforceIf(lab[lt])
        else:
            m.Add(lab[lt] == 0)

    # support slack: each placed machine keeps >= 1 empty adjacent tile
    if support_slack:
        empty = {}
        for u, vs in occ.items():
            ev = m.NewBoolVar(f"e{u[0]}_{u[1]}")
            m.Add(sum(vs) == 0).OnlyEnforceIf(ev)
            m.Add(sum(vs) >= 1).OnlyEnforceIf(ev.Not())
            empty[u] = ev
        for t in tiles:
            for kind in ("lab", "vatbrain"):
                ring = [empty[u] for u in _perimeter(Placed(kind, t[0], t[1]), W, H)
                        if u in empty]
                if ring:
                    m.Add(sum(ring) >= 1).OnlyEnforceIf(
                        lab[t] if kind == "lab" else vat[t])

    if break_symmetry:                             # a vatbrain at the origin
        m.Add(vat[(0, 0)] == 1)

    m.Maximize(1_000_000 * sum(lab.values()) - sum(vat.values()))

    if hint_cell is not None:                      # warm start (advisory)
        hl = {(e.x % W, e.y % H) for e in hint_cell.entities if e.kind == "lab"}
        hv = {(e.x % W, e.y % H) for e in hint_cell.entities if e.kind == "vatbrain"}
        for t in tiles:
            m.AddHint(lab[t], 1 if t in hl else 0)
            m.AddHint(vat[t], 1 if t in hv else 0)

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_search_workers = workers
    if seed is not None:                           # diversify which optimum is returned
        s.parameters.random_seed = int(seed)
    if verbose:
        s.parameters.log_search_progress = True
    st = s.Solve(m)
    name = s.StatusName(st)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, name
    ents = [Placed("lab", t[0], t[1]) for t in tiles if s.Value(lab[t])]
    ents += [Placed("vatbrain", t[0], t[1]) for t in tiles if s.Value(vat[t])]
    if not any(e.kind == "lab" for e in ents):
        return None, name + "+no-lab"
    return Cell(W, H, ents), name


# ---------------------------------------------------------------------------
# Unified buildable-frontier sweep (free 2-D default; single-column optional)
# ---------------------------------------------------------------------------

# Curated (W, H, E) jobs.  FREE spans low-E (free-2D's strength) up to the
# warm-started big cell at high E; COLUMN is the single-column-compatible set
# (widths 5+7=12 and 5+7+7=19 only; heights = vertical lcm(6,7)=42 and variants).
# Tuned by _sweep_settings.py: 24x24 (E=4/6) and 16x24 E=6 add high-overlap
# low/mid points (6.50@0.333 dominates the old 12x12 5.33@0.333; 7.57@0.429
# fills 0.333->0.500), and warm-started 19x42 E=12/14 fill the 0.800->1.714 gap
# (free beats column at E=12: 1.125 vs 1.286).  Deep low-E (cells>=20 at E=2) is
# unbuildable (route_support rejects the over-pack) so it's intentionally absent.
FREE_JOBS = [(14, 14, 4), (16, 16, 4), (16, 16, 6), (16, 16, 8),
             (12, 24, 2), (16, 24, 4), (16, 24, 6), (16, 24, 8),
             (18, 18, 8), (24, 24, 4), (24, 24, 6),
             (19, 19, 8), (19, 19, 12),
             (19, 42, 12), (19, 42, 14), (19, 42, 16)]
COLUMN_JOBS = [(12, 42, 6), (12, 42, 8), (19, 42, 8), (19, 42, 10), (19, 42, 12),
               (19, 42, 14), (19, 42, 16), (19, 54, 6), (19, 54, 12), (19, 84, 6)]


def _pareto_points(pts):
    """Dedup by (effects, vb/lab) signature (smallest tiles wins), then keep the
    non-dominated points (max effects, min vatbrains)."""
    best = {}
    for p in pts:
        sig = (round(p["effects_per_lab"], 3), round(p["vatbrains_per_lab"], 3))
        if sig not in best or p["tiles_per_lab"] < best[sig]["tiles_per_lab"]:
            best[sig] = p
    items = list(best.values())
    kept = [p for p in items
            if not any(q["effects_per_lab"] >= p["effects_per_lab"] - 1e-9
                       and q["vatbrains_per_lab"] <= p["vatbrains_per_lab"] + 1e-9
                       and (q["effects_per_lab"] > p["effects_per_lab"] + 1e-9
                            or q["vatbrains_per_lab"] < p["vatbrains_per_lab"] - 1e-9)
                       for q in items)]
    kept.sort(key=lambda p: p["effects_per_lab"])
    return kept


def _design_robust(W, H, lab_x, E, lab_w, thr, time_limit, tries=3):
    """design() runs 8 parallel workers (non-deterministic) and occasionally
    returns None / a +invalid cell (a FEASIBLE layout whose greedy pole pass
    fails validation); retry a few times for a valid cell."""
    cell, st = None, "no-cell"
    for _ in range(tries):
        cell, st = design(W, H, lab_x, E, lab_w=lab_w, thr=thr, time_limit=time_limit)
        if cell is not None:
            return cell, st
    return cell, st


# Finite-build size for the vatbrains_per_lab_finite estimate, as a LAB-BLOCK
# AREA in tiles (not a lab count -- dense low-eff layouts pack far more labs per
# tile, so a fixed lab count would penalise them with a smaller footprint).  A
# real build can't tile infinitely, so edge labs miss the wrapped-neighbour
# vatbrains; to keep effects/lab constant you frame the block with extra
# vatbrains.  The overhead shrinks with area; ~20k tiles (~141x141) matches the
# user's reference builds (12-build 224x92, 16-ref 214x70).
LAB_BUILD_AREA = 20000


def _finite_layout(cell, target_area=LAB_BUILD_AREA, max_border=16):
    """Tile `cell` to a ~square block of ~`target_area` tiles and grow the vatbrain
    border (the cell's vatbrain pattern, period-tiled outward) until EVERY lab
    regains its full infinite-tiling effect count in the plane (no wrap).

    Self-calibrating across layouts with no column/2-D classifier: a dense 2-D
    layout restores coverage with a thin frame, a column layout needs a thick one
    -- both emerge from the same geometry.  Footprints are exact (vatbrain 7x7 /
    23x23 effect area, lab 5x5).  Returns (Mx, My, labs, vats): block size in
    cells, lab (x,y) anchors, and vatbrain (x,y) anchors (interior + grown
    border).  None if the cell has no labs/vatbrains.  Shared by
    finite_vatbrains_per_lab (counts) and finite_build (entities)."""
    W, H = cell.W, cell.H
    cl = [(e.x, e.y) for e in cell.entities if e.kind == "lab"]
    cv = [(e.x, e.y) for e in cell.entities if e.kind == "vatbrain"]
    if not cl or not cv:
        return None
    R, vw, lw = vl.VATBRAIN_RANGE, vl.VATBRAIN.w, vl.LAB.w

    def covers(vx, vy, lx, ly):              # vatbrain 23x23 area overlaps lab 5x5 footprint?
        return (vx + vw - 1 + R >= lx and lx + lw - 1 >= vx - R
                and vy + vw - 1 + R >= ly and ly + lw - 1 >= vy - R)

    # Per-cell-lab infinite effect count = the target each tiled copy must regain.
    tgt = [sum(vl.vatbrain_lab_effect_count(Placed("vatbrain", vx, vy),
                                            Placed("lab", lx, ly), W, H) for (vx, vy) in cv)
           for (lx, ly) in cl]

    # Tile to a roughly SQUARE lab block of ~target_area tiles (Mx*W ~= My*H ~=
    # sqrt(area)); lab count is emergent, so layouts are compared at equal area.
    side = target_area ** 0.5
    Mx = max(1, round(side / W))
    My = max(1, round(side / H))
    bx1, by1 = Mx * W, My * H
    labs = [(lx + i * W, ly + j * H, tgt[k])
            for k, (lx, ly) in enumerate(cl)
            for i in range(Mx) for j in range(My)]
    reach = R + vw                           # only labs within reach of an edge can be deficient
    edge = [L for L in labs if L[0] < reach or L[0] > bx1 - reach
            or L[1] < reach or L[1] > by1 - reach] or labs

    vats = []
    for r in range(max_border + 1):
        k = r // min(W, H) + 1
        vats = [(vx + i * W, vy + j * H) for (vx, vy) in cv
                for i in range(-k, Mx + k + 1) for j in range(-k, My + k + 1)
                if -r <= vx + i * W < bx1 + r and -r <= vy + j * H < by1 + r]
        if all(sum(1 for (vx, vy) in vats if covers(vx, vy, lx, ly)) >= t
               for (lx, ly, t) in edge):
            break
    return Mx, My, [(lx, ly) for (lx, ly, _) in labs], vats


def finite_vatbrains_per_lab(cell, target_area=LAB_BUILD_AREA, max_border=16):
    """ACTUAL (vatbrains_per_lab, tiles_per_lab) for a FINITE build of `cell` of
    ~`target_area` tiles -- the infinite-tiling vb/lab plus the edge border every
    real (non-infinite) build needs to hold effects/lab constant.  See
    `_finite_layout` for the method.  Returns the pair, or None."""
    res = _finite_layout(cell, target_area, max_border)
    if res is None:
        return None
    _, _, labs, vats = res
    vw = vl.VATBRAIN.w
    xs, ys = [v[0] for v in vats], [v[1] for v in vats]
    tiles_finite = (max(xs) + vw - min(xs)) * (max(ys) + vw - min(ys)) / len(labs)
    return len(vats) / len(labs), tiles_finite


def finite_build(cell, target_area=LAB_BUILD_AREA, max_border=16):
    """The FINITE build of `cell` (~`target_area` tiles) as a renderable /
    blueprintable `Cell`: the full cell (labs + support) tiled Mx x My, with the
    vatbrains replaced by the border-grown set so every lab keeps its effect
    count.  Border vatbrains are bare (they restore edge coverage; wire power from
    the adjacent interior poles).  Coords are normalised to a non-negative origin.
    Returns (Cell, vatbrains_per_lab) or None."""
    res = _finite_layout(cell, target_area, max_border)
    if res is None:
        return None
    Mx, My, labs, vats = res
    W, H = cell.W, cell.H
    ents = [Placed(e.kind, e.x + i * W, e.y + j * H, e.direction)
            for e in cell.entities if e.kind != "vatbrain"
            for i in range(Mx) for j in range(My)]
    ents += [Placed("vatbrain", vx, vy) for (vx, vy) in vats]
    minx = min(e.x for e in ents)
    miny = min(e.y for e in ents)
    ents = [Placed(e.kind, e.x - minx, e.y - miny, e.direction) for e in ents]
    bw = max(e.x + vl.SPECS[e.kind].w for e in ents)
    bh = max(e.y + vl.SPECS[e.kind].h for e in ents)
    return Cell(bw, bh, ents), len(vats) / len(labs)


def _finite_best_cell(W, H, E, main_cell, k, thr, tl, gate, area=LAB_BUILD_AREA):
    """Among the many arrangements at the OPTIMAL infinite vb/lab, return the one
    whose FINITE build (edge border) is cheapest.  `design_free`'s objective is
    infinite-only, so it picks one optimum arbitrarily and a structurally
    different optimum can border far better (12@0.8: 1.18 -> ~1.07).  Tries `k`
    extra random seeds, keeps only candidates that MATCH main's infinite vb/lab
    (so the Pareto frontier is unchanged -- this improves the finite field only),
    and gates only the finite-best until one is buildable.  Falls back to
    `main_cell`."""
    def inf_vbl(c):
        return vl.metrics(c)["vatbrains_per_lab"]

    def fin_vbl(c):
        r = finite_vatbrains_per_lab(c, area)
        return r[0] if r else inf_vbl(c)

    best_inf = inf_vbl(main_cell)
    cands = [(fin_vbl(main_cell), main_cell, True)]    # (finite, cell, already_buildable)
    # break_symmetry=False on purpose: pinning a vatbrain at the origin makes
    # CP-SAT return one canonical optimum regardless of seed (no diversity); the
    # unpinned model lands on a different optimum per seed, which is exactly the
    # border-arrangement variety we want to finite-rank.
    for s in range(k):
        raw, _ = design_free(W, H, E, thr=thr, support_slack=True,
                             break_symmetry=False, time_limit=min(tl, 30), seed=s)
        if raw is not None and abs(inf_vbl(raw) - best_inf) <= 1e-6:
            cands.append((fin_vbl(raw), raw, False))
    cands.sort(key=lambda c: c[0])
    for fin, cell, ready in cands:
        if ready:
            return cell                                # main: already buildable
        gated = route_support(cell, thr=thr) if gate else cell
        if gated is not None:
            return gated
    return main_cell


def frontier(mode="free", jobs=None, warm_start=True, gate=True, lab_w=5,
             thr=DEFAULT_THROUGHPUT, time_limit=None, verbose=False, finite_select=0):
    """Build the buildable (effects_per_lab, vatbrains_per_lab, tiles_per_lab)
    Pareto frontier the LP consumes.

    mode='free'   (default): `design_free` (general 2-D) generates each cell;
        `warm_start` seeds big column-compatible cells from the single-column
        solution (cracks the high-E wall); `gate` runs the exact `route_support`
        buildability check and keeps only routable cells (real support attached).
        The warm-start column solution is itself a buildable candidate, so a
        warm-started job is never worse than column mode even if the free result
        is non-routable (robustness vs design_free non-determinism).
    mode='column': `design` (single-column joint model), intrinsically validated.

    `finite_select>0` (free mode): for each point, also try that many extra random
    seeds and keep the same-density arrangement whose FINITE build borders best
    (`_finite_best_cell`) -- design_free optimises infinite vb/lab only, so this
    recovers the better-bordering optimum it otherwise picks arbitrarily.

    `jobs` is a list of (W, H, E); defaults to the curated per-mode set.  Returns
    a list of point dicts (effects_per_lab/vatbrains_per_lab/overlap/tiles_per_lab
    /cell_w/cell_h/`cell`), sorted by effects_per_lab, Pareto-filtered."""
    if mode not in ("free", "column"):
        raise ValueError(f"mode must be 'free' or 'column', got {mode!r}")
    if jobs is None:
        jobs = FREE_JOBS if mode == "free" else COLUMN_JOBS

    pts = []
    for (W, H, E) in jobs:
        tl = time_limit or (150 if W * H > 500 else 45)
        job_cells = []                     # buildable cells found for this job
        st = "no-cell"
        if mode == "column":
            cell, st = _design_robust(W, H, W - lab_w, E, lab_w, thr, tl)
            if cell is not None:
                job_cells.append(cell)
        else:
            hint = None
            if warm_start and W * H > 500 and W in (12, 19, 26):
                hc, _ = _design_robust(W, H, W - lab_w, E, lab_w, thr, min(tl, 90))
                if hc is not None:
                    job_cells.append(hc)   # column solution: buildable fallback
                    hint = _to_vat_origin(hc)
            raw, st = design_free(W, H, E, thr=thr, support_slack=True,
                                  break_symmetry=True, hint_cell=hint, time_limit=tl)
            if raw is not None:            # gate the free result (may beat the hint)
                gated = route_support(raw, thr=thr) if gate else raw
                if gated is not None:
                    if finite_select:      # swap in a better-bordering same-density optimum
                        gated = _finite_best_cell(W, H, E, gated, finite_select,
                                                  thr, tl, gate)
                    job_cells.append(gated)
        if not job_cells:
            if verbose:
                print(f"  [{mode}] {W}x{H} E={E}: no buildable cell ({st})")
            continue
        for cell in job_cells:             # Pareto keeps the best per (eff, vb/lab)
            m = vl.metrics(cell)
            pts.append({"effects_per_lab": m["effects_per_lab"],
                        "vatbrains_per_lab": m["vatbrains_per_lab"],
                        "overlap": (m["effects_per_lab"] / m["vatbrains_per_lab"]
                                    if m["vatbrains_per_lab"] else 0.0),
                        "tiles_per_lab": m["tiles_per_lab"],
                        "cell_w": cell.W, "cell_h": cell.H, "cell": cell})
            if verbose:
                print(f"  [{mode}] {W}x{H} E={E}: eff={m['effects_per_lab']:.2f} "
                      f"vb/lab={m['vatbrains_per_lab']:.3f}")
    kept = _pareto_points(pts)
    # ACTUAL (finite-build) vatbrains/lab — the realistic cartridge cost the LP
    # should use (the Pareto vb/lab is the infinite-tiling interior value).
    for p in kept:
        res = finite_vatbrains_per_lab(p["cell"])
        if res is not None:
            p["vatbrains_per_lab_finite"], p["tiles_per_lab_finite"] = res
        else:
            p["vatbrains_per_lab_finite"] = p["vatbrains_per_lab"]
            p["tiles_per_lab_finite"] = p["tiles_per_lab"]
        if verbose:
            print(f"  [finite] {p['cell_w']}x{p['cell_h']} eff={p['effects_per_lab']:.2f}: "
                  f"vb/lab {p['vatbrains_per_lab']:.3f} -> {p['vatbrains_per_lab_finite']:.3f}, "
                  f"tiles/lab {p['tiles_per_lab']:.0f} -> {p['tiles_per_lab_finite']:.0f}")
    return kept


def _point_to_dict(r, thr):
    """One frontier point -> a rich, self-contained record."""
    cell = r["cell"]
    m = vl.metrics(cell)
    c = m["counts"]
    labs = c["lab"]
    area = cell.W * cell.H
    occupied = sum(c[k] * vl.SPECS[k].w * vl.SPECS[k].h for k in c if k in vl.SPECS)

    def per_lab(kind):
        return round(c[kind] * vl.SPECS[kind].w * vl.SPECS[kind].h / labs, 2)

    robo_factor = vl.roboport_amortization()
    vbl_fin = r.get("vatbrains_per_lab_finite", m["vatbrains_per_lab"])
    tpl_fin = r.get("tiles_per_lab_finite", m["tiles_per_lab"])
    return {
        # --- headline metrics the LP consumes ---
        "effects_per_lab": round(m["effects_per_lab"], 4),
        "vatbrains_per_lab": round(m["vatbrains_per_lab"], 4),
        # finite-build values (incl. the edge vatbrain border) -- the realistic
        # cartridge cost + footprint for an actual ~LAB_BUILD_TARGET_LABS build
        "vatbrains_per_lab_finite": round(vbl_fin, 4),
        "tiles_per_lab_finite": round(tpl_fin, 2),
        "overlap": round(m["effects_per_lab"] / m["vatbrains_per_lab"], 3),
        "tiles_per_lab": round(m["tiles_per_lab"], 2),
        "tiles_per_lab_with_roboports": round(m["tiles_per_lab"] * robo_factor, 2),
        # --- derived per-lab operating rates (for the cost objective) ---
        "cartridges_per_lab_per_s": round(m["vatbrains_per_lab"] * thr.cartridge_per_vatbrain, 6),
        "cartridges_per_lab_per_s_finite": round(vbl_fin * thr.cartridge_per_vatbrain, 6),
        "science_per_lab_per_s": thr.science_per_lab,
        # --- cell + counts ---
        "cell": {"w": cell.W, "h": cell.H, "area": area,
                 "labs": labs, "vatbrains": c["vatbrain"]},
        "counts": {k: c[k] for k in c if c[k]},
        "roboports_amortized_per_cell": round(area / (vl.ROBOPORT_CONNECT ** 2), 4),
        "tiles_per_lab_breakdown": {
            "lab": per_lab("lab"), "vatbrain": per_lab("vatbrain"),
            "chest": per_lab("chest"), "pole": per_lab("pole"),
            "inserters": round((c["inserter"] + c["long_inserter"]) / labs, 2),
            "empty": round((area - occupied) / labs, 2),
        },
        # --- reconstructable layout + visuals ---
        "render": vl.render_cell(cell),
        "entities": [{"kind": e.kind, "x": e.x, "y": e.y,
                      **({"direction": e.direction} if e.direction else {})}
                     for e in cell.entities],
        "blueprint": vl.to_blueprint(cell),
    }


def frontier_to_dict(front, thr=DEFAULT_THROUGHPUT, mode="free"):
    """Serialise a frontier (list from `frontier`) to a self-describing dict:
    generator metadata + geometry + throughput params + per-point records."""
    return {
        "generator": f"vatbrain_cpsat.frontier(mode={mode!r})",
        "mode": mode,
        "geometry": {
            "vatbrain_size": vl.VATBRAIN.w,
            "vatbrain_range": vl.VATBRAIN_RANGE,
            "vatbrain_area": vl.VATBRAIN.w + 2 * vl.VATBRAIN_RANGE,
            "lab_size": vl.LAB.w,
            "pole_range": vl.POLE_RANGE,
            "pole_wire_reach": vl.POLE_WIRE_REACH,
            "roboport_coverage": vl.ROBOPORT.w + 2 * vl.ROBOPORT_RANGE,
            "roboport_connect": vl.ROBOPORT_CONNECT,
            "blueprint_names": vl.BLUEPRINT_NAMES,
        },
        "throughput": {
            "inserter_regular": thr.inserter_regular,
            "inserter_long": thr.inserter_long,
            "science_per_lab": thr.science_per_lab,
            "cartridge_per_vatbrain": thr.cartridge_per_vatbrain,
        },
        "notes": ("effects_per_lab drives lab productivity; vatbrains_per_lab "
                  "(=> cartridges_per_lab_per_s) is the cartridge cost; "
                  "tiles_per_lab is the footprint. blueprint strings are "
                  "best-effort (PyAnodons entity names; verify before use)."),
        "frontier": [_point_to_dict(r, thr) for r in front],
    }


def write_frontier(front, path="out/vatbrain_frontier.json",
                   thr=DEFAULT_THROUGHPUT, mode="free"):
    import json
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(frontier_to_dict(front, thr, mode), f, indent=2)
    return path


def write_renders(front, path="out/vatbrain_frontier_renders.txt"):
    """Human-readable ASCII render + importable blueprint, one per point."""
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = []
    for r in front:
        cell = r["cell"]
        lines.append("=" * 72)
        lines.append(f"eff/lab={r['effects_per_lab']:.2f}  vb/lab={r['vatbrains_per_lab']:.3f}  "
                     f"overlap={r['overlap']:.2f}  tiles/lab={r['tiles_per_lab']:.1f}  "
                     f"cell={cell.W}x{cell.H}")
        lines.append("legend: L=lab V=vatbrain c=chest +=pole ^v<>=inserter "
                     "nsew=long-inserter .=empty")
        lines.append(vl.render_cell(cell))
        lines.append("blueprint: " + vl.to_blueprint(cell))
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser(
        description="vatbrain/lab buildable layout frontier (for the LP)")
    ap.add_argument("--mode", choices=["free", "column"], default="free",
                    help="generation engine: free 2-D (default) or single-column")
    ap.add_argument("--no-warm-start", action="store_true",
                    help="(free) don't seed big cells from the column solution")
    ap.add_argument("--no-gate", action="store_true",
                    help="(free) skip the route_support buildability gate")
    ap.add_argument("--finite-select", type=int, default=6, metavar="K",
                    help="(free) extra seeds per point to find the best-bordering "
                         "same-density arrangement (finite vb/lab); 0 disables")
    ap.add_argument("--out", default="out/vatbrain_frontier.json")
    ap.add_argument("--renders", default="out/vatbrain_frontier_renders.txt")
    args = ap.parse_args()

    t0 = time.time()
    front = frontier(mode=args.mode, warm_start=not args.no_warm_start,
                     gate=not args.no_gate, finite_select=args.finite_select,
                     verbose=True)
    print(f"\n{args.mode} buildable frontier ({time.time()-t0:.0f}s):")
    print(f"{'eff/lab':>8} {'vb/lab':>8} {'overlap':>8} {'tiles/lab':>10}  cell")
    for r in front:
        print(f"{r['effects_per_lab']:8.2f} {r['vatbrains_per_lab']:8.3f} "
              f"{r['overlap']:8.2f} {r['tiles_per_lab']:10.0f}  {r['cell_w']}x{r['cell_h']}")
    jp = write_frontier(front, args.out, mode=args.mode)
    rp = write_renders(front, args.renders)
    print(f"\nwrote {len(front)} points -> {jp}")
    print(f"            renders -> {rp}")
