"""Vatbrain / lab build-layout generator — Phase 0: geometry kernel + validator.

Designs *periodic unit cells on a torus* of labs + vatbrains + their support
(inserters, requester chests, power poles) and reports the per-lab averages the
LP optimizer consumes:

    effects_per_lab    — average number of vatbrains whose area-of-effect covers
                         a lab (drives lab productivity; the LP's E target)
    vatbrains_per_lab  — cartridge burn per lab (the quantity we minimise)
    tiles_per_lab      — total cell area / labs (footprint cost for SIZE_COST)

This module is the *foundation*: a total `validate(cell)` (every hard
constraint) plus `metrics(cell)`.  Every downstream generator (lattice search,
heuristics, hand-built references) is checked against `validate`.  Roboports are
handled by a coarse-lattice amortisation (see `roboport_amortization`), not
packed into the fine cell.

Coordinate convention: integer grid, y increasing downward, all coordinates on a
W x H torus (footprints and ranges wrap).  An entity anchor (x, y) is its
minimum-corner tile.  Inserter `direction` is the *insertion* (drop) direction:
items move from the source (behind) to the destination (in front).

Geometry parameters default to the user's spec; throughput parameters default to
one science level and are expected to be overridden per level.
"""
from __future__ import annotations

import base64
import json
import math
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Entity geometry (sizes in tiles; ranges in tiles)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EntitySpec:
    name: str
    w: int
    h: int


LAB           = EntitySpec("lab", 5, 5)
VATBRAIN      = EntitySpec("vatbrain", 7, 7)
CHEST         = EntitySpec("chest", 1, 1)
POLE          = EntitySpec("pole", 1, 1)
ROBOPORT      = EntitySpec("roboport", 3, 3)
INSERTER      = EntitySpec("inserter", 1, 1)        # regular
LONG_INSERTER = EntitySpec("long_inserter", 1, 1)

SPECS = {s.name: s for s in
         (LAB, VATBRAIN, CHEST, POLE, ROBOPORT, INSERTER, LONG_INSERTER)}

INSERTER_KINDS = ("inserter", "long_inserter")

# Range / reach geometry (tiles)
# Vatbrain effect area is 23x23 (7x7 footprint + 8 each side); a lab is affected
# if at least one lab tile is inside that area (strict containment).  With 5x5
# labs flush against the vatbrain columns (period 19 = 7+7+5) this yields the
# reference build's 16 effects/lab (4 columns x 4 rows) -- verified against
# blueprints/16_2.527_reference.txt.  (With 3x3 labs it would be 8: the lab is
# the load-bearing size here, see LAB above.)
VATBRAIN_RANGE   = 8       # area = 7x7 footprint expanded by 8 -> 23x23
POLE_RANGE       = 6       # supply area = 1x1 expanded by 6 -> 13x13 (Chebyshev ball r=6)
POLE_WIRE_REACH  = 18.0    # poles connect when Euclidean distance <= this
ROBOPORT_RANGE   = 29      # logistic area = 3x3 expanded by 29 -> 61x61
ROBOPORT_CONNECT = 59      # roboports connect when Chebyshev distance <= this

# Insertion direction -> (dx, dy), y down.  Direction is the *drop* direction.
DIRECTIONS = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}


# ---------------------------------------------------------------------------
# Throughput parameters (per science level — override these per level)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Throughput:
    inserter_regular: float = 27.69    # items/s a regular inserter moves
    inserter_long:    float = 3.6      # items/s a long-handed inserter moves
    science_per_lab:  float = 1.349    # total science packs/s a lab consumes
    cartridge_per_vatbrain: float = 0.05  # cartridges/s a vatbrain consumes

    def rate(self, kind: str) -> float:
        return self.inserter_long if kind == "long_inserter" else self.inserter_regular


DEFAULT_THROUGHPUT = Throughput()


# ---------------------------------------------------------------------------
# Placed entities + cell
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Placed:
    kind: str
    x: int
    y: int
    direction: Optional[str] = None    # required for inserters, else None


@dataclass
class Cell:
    """A periodic unit cell: a W x H torus holding placed entities.

    `amortized_roboports=True` means roboports live on a separate coarse lattice
    (see `roboport_amortization`) and are NOT expected in `entities`; validate()
    then skips chest->roboport coverage and roboport connectivity.
    """
    W: int
    H: int
    entities: list = field(default_factory=list)
    amortized_roboports: bool = True

    def of_kind(self, *kinds):
        return [e for e in self.entities if e.kind in kinds]


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str


# ---------------------------------------------------------------------------
# Torus geometry helpers
# ---------------------------------------------------------------------------

def footprint(p: Placed, W: int, H: int):
    """Set of (x, y) tiles an entity occupies, wrapped onto the torus."""
    s = SPECS[p.kind]
    return {((p.x + i) % W, (p.y + j) % H)
            for i in range(s.w) for j in range(s.h)}


def inserter_endpoints(p: Placed, W: int, H: int):
    """(source_tile, dest_tile) for an inserter, wrapped.  reach 1 reg / 2 long."""
    dx, dy = DIRECTIONS[p.direction]
    reach = 2 if p.kind == "long_inserter" else 1
    dest = ((p.x + dx * reach) % W, (p.y + dy * reach) % H)
    src  = ((p.x - dx * reach) % W, (p.y - dy * reach) % H)
    return src, dest


def min_image_delta(a: int, b: int, P: int) -> int:
    """Minimal |a - b + k*P| over integers k (torus 1-D distance)."""
    d = (a - b) % P
    return min(d, P - d)


def _overlap_translate_count(a0, a1, b0, b1, P):
    """Number of integers k with [a0+kP, a1+kP] intersecting [b0, b1].

    Intervals are inclusive.  Used to count, on the torus, how many translated
    copies of one box overlap another (each copy is a distinct physical entity).
    """
    kmax = math.floor((b1 - a0) / P)
    kmin = math.ceil((b0 - a1) / P)
    return max(0, kmax - kmin + 1)


def vatbrain_lab_effect_count(vb: Placed, lab: Placed, W: int, H: int) -> int:
    """How many torus copies of vatbrain `vb` have their effect area cover `lab`.

    The area is the 7x7 footprint expanded by VATBRAIN_RANGE (=23x23).  A lab is
    covered if at least one lab tile is inside that area (strict containment) --
    i.e. the lab footprint overlaps the area tiles.

    Counts each translate separately: on the infinite tiling a vatbrain and its
    translates are distinct physical vatbrains, so a small cell can legitimately
    give effect-count > 1 from a single cell-entity.
    """
    R = VATBRAIN_RANGE
    ax0, ax1 = vb.x - R, vb.x + VATBRAIN.w - 1 + R       # area tiles [vx-8, vx+14]
    ay0, ay1 = vb.y - R, vb.y + VATBRAIN.h - 1 + R
    lx0, lx1 = lab.x, lab.x + LAB.w - 1                  # lab tiles (strict)
    ly0, ly1 = lab.y, lab.y + LAB.h - 1
    nx = _overlap_translate_count(ax0, ax1, lx0, lx1, W)
    ny = _overlap_translate_count(ay0, ay1, ly0, ly1, H)
    return nx * ny


def finite_vatbrain_lab_effect(vb: Placed, lab: Placed) -> int:
    """Like `vatbrain_lab_effect_count` but in the PLANE (no torus wrap): 1 iff
    the vatbrain's 23x23 effect area overlaps the lab's 5x5 footprint, else 0.

    Both footprints matter: the area is the 7x7 vatbrain body + range 8, and the
    lab is 5x5, so a vatbrain reaches a lab up to VATBRAIN_RANGE + (7+5)/2 - 1
    tiles (anchor span [lab.x-14, lab.x+12]).  Used for finite-build edge analysis.
    """
    R = VATBRAIN_RANGE
    ax0, ax1 = vb.x - R, vb.x + VATBRAIN.w - 1 + R
    ay0, ay1 = vb.y - R, vb.y + VATBRAIN.h - 1 + R
    lx0, lx1 = lab.x, lab.x + LAB.w - 1
    ly0, ly1 = lab.y, lab.y + LAB.h - 1
    ox = not (ax1 < lx0 or lx1 < ax0)
    oy = not (ay1 < ly0 or ly1 < ay0)
    return 1 if (ox and oy) else 0


def tile_powered(tile, poles, W, H) -> bool:
    """True if `tile` lies within POLE_RANGE (Chebyshev) of some pole."""
    tx, ty = tile
    for q in poles:
        if (min_image_delta(tx, q.x, W) <= POLE_RANGE and
                min_image_delta(ty, q.y, H) <= POLE_RANGE):
            return True
    return False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def metrics(cell: Cell) -> dict:
    labs = cell.of_kind("lab")
    vats = cell.of_kind("vatbrain")
    n_labs = len(labs)
    n_vats = len(vats)
    total_effects = sum(
        vatbrain_lab_effect_count(vb, lab, cell.W, cell.H)
        for lab in labs for vb in vats
    )
    area = cell.W * cell.H
    return {
        "labs": n_labs,
        "vatbrains": n_vats,
        "cell_w": cell.W,
        "cell_h": cell.H,
        "effects_per_lab": (total_effects / n_labs) if n_labs else 0.0,
        "vatbrains_per_lab": (n_vats / n_labs) if n_labs else float("inf"),
        "tiles_per_lab": (area / n_labs) if n_labs else float("inf"),
        "counts": {k: len(cell.of_kind(k))
                   for k in ("lab", "vatbrain", "chest", "pole", "roboport",
                             "inserter", "long_inserter")},
    }


# ---------------------------------------------------------------------------
# Connectivity (3x3 super-tiling test for the infinite periodic network)
# ---------------------------------------------------------------------------

def _periodic_connected(anchors, W, H, link) -> bool:
    """Is the infinite periodic point set connected under `link`?

    `anchors` is a list of (x, y) within one cell; `link(p, q)` decides whether
    two absolute points are joined.  We replicate the cell in a 3x3 block and
    require all 9 copies to form a single connected component — this detects both
    "islands per cell" and "connected in only one axis" failures.  (If the
    infinite tiling is connected, any finite replication is too.)
    """
    if not anchors:
        return True
    pts = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for (x, y) in anchors:
                pts.append((x + a * W, y + b * H))
    n = len(pts)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if link(pts[i], pts[j]):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    dq = deque([0])
    seen[0] = True
    count = 1
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                count += 1
                dq.append(v)
    return count == n


def _pole_link(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1]) <= POLE_WIRE_REACH


def _periodic_components(anchors, W, H, link) -> int:
    """Number of connected components of the 3x3-replicated point set (1 = the
    infinite periodic network is connected)."""
    if not anchors:
        return 0
    pts = [(x + a * W, y + b * H)
           for a in (-1, 0, 1) for b in (-1, 0, 1) for (x, y) in anchors]
    n = len(pts)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if link(pts[i], pts[j]):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    comps = 0
    for start in range(n):
        if seen[start]:
            continue
        comps += 1
        dq = deque([start])
        seen[start] = True
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    dq.append(v)
    return comps


def _poles_connected(poles, W, H) -> bool:
    return _periodic_connected([(p.x, p.y) for p in poles], W, H, _pole_link)


def _roboports_connected(robos, W, H) -> bool:
    def link(p, q):
        return max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= ROBOPORT_CONNECT
    return _periodic_connected([(r.x, r.y) for r in robos], W, H, link)


# ---------------------------------------------------------------------------
# Max-flow feasibility for science daisy-chains
# ---------------------------------------------------------------------------

def _max_flow(n, edges, s, t):
    """Edmonds-Karp on small graphs.  `edges` = list of (u, v, cap).  Returns
    the max flow value from s to t."""
    cap = [[0.0] * n for _ in range(n)]
    for (u, v, c) in edges:
        cap[u][v] += c
    flow = 0.0
    while True:
        parent = [-1] * n
        parent[s] = s
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in range(n):
                if parent[v] == -1 and cap[u][v] > 1e-12:
                    parent[v] = u
                    dq.append(v)
        if parent[t] == -1:
            break
        # bottleneck
        b = math.inf
        v = t
        while v != s:
            u = parent[v]
            b = min(b, cap[u][v])
            v = u
        v = t
        while v != s:
            u = parent[v]
            cap[u][v] -= b
            cap[v][u] += b
            v = u
        flow += b
    return flow


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(cell: Cell, thr: Throughput = DEFAULT_THROUGHPUT) -> list:
    """Return a list of Violations; an empty list means the cell is valid.

    Checks: directions, non-overlap, cartridge supply (chest -> inserter ->
    vatbrain), science supply (chest/lab -> inserter -> lab, daisy chains via
    max-flow with throughput caps), power coverage of every lab/vatbrain/inserter
    (and >=1 roboport tile if present), pole connectivity, and — unless
    roboports are amortised — chest coverage + roboport connectivity.
    """
    W, H = cell.W, cell.H
    V = []

    # --- direction sanity ---
    for e in cell.entities:
        if e.kind in INSERTER_KINDS and e.direction not in DIRECTIONS:
            V.append(Violation("bad_direction",
                               f"{e.kind} at ({e.x},{e.y}) has direction {e.direction!r}"))
    if any(v.code == "bad_direction" for v in V):
        return V  # endpoint math below would be ill-defined

    # --- occupancy map: tile -> entity index (for non-overlap + lookups) ---
    owner = {}
    overlap_tiles = set()
    for idx, e in enumerate(cell.entities):
        for t in footprint(e, W, H):
            if t in owner:
                overlap_tiles.add(t)
            else:
                owner[t] = idx
    for t in sorted(overlap_tiles):
        V.append(Violation("overlap", f"tile {t} occupied by multiple entities"))

    def kind_at(tile):
        i = owner.get(tile)
        return cell.entities[i].kind if i is not None else None

    def idx_at(tile):
        return owner.get(tile)

    labs = [i for i, e in enumerate(cell.entities) if e.kind == "lab"]
    vats = [i for i, e in enumerate(cell.entities) if e.kind == "vatbrain"]

    # Index inserters by their destination tile's owning entity.
    feeders_for = {}   # entity idx -> list of inserter entities feeding it
    for e in cell.entities:
        if e.kind not in INSERTER_KINDS:
            continue
        _, dest = inserter_endpoints(e, W, H)
        di = idx_at(dest)
        if di is not None:
            feeders_for.setdefault(di, []).append(e)

    # --- cartridge supply: each vatbrain needs a chest-sourced inserter ---
    for vi in vats:
        ok = False
        for ins in feeders_for.get(vi, []):
            src, _ = inserter_endpoints(ins, W, H)
            if kind_at(src) == "chest" and thr.rate(ins.kind) >= thr.cartridge_per_vatbrain:
                ok = True
                break
        if not ok:
            e = cell.entities[vi]
            V.append(Violation("vatbrain_no_cartridge",
                               f"vatbrain at ({e.x},{e.y}) has no chest-fed inserter"))

    # --- science supply: each lab needs an inbound science inserter ---
    lab_pos = {li: k for k, li in enumerate(labs)}   # lab entity idx -> flow node
    for li in labs:
        if not any(kind_at(inserter_endpoints(ins, W, H)[0]) in ("chest", "lab")
                   for ins in feeders_for.get(li, [])):
            e = cell.entities[li]
            V.append(Violation("lab_no_science",
                               f"lab at ({e.x},{e.y}) has no inbound science inserter"))

    # Science daisy-chain throughput via max-flow:
    #   node 0 = SRC (chests), nodes 1..n = labs, node n+1 = SINK.
    #   edge SRC->lab  cap = inserter rate     (inserter sources a chest)
    #   edge lab'->lab cap = inserter rate     (inserter sources another lab)
    #   edge lab->SINK cap = science_per_lab   (consumption that must be met)
    # Feasible iff max-flow == #labs * science_per_lab.
    if labs and not any(v.code == "lab_no_science" for v in V):
        n_nodes = len(labs) + 2
        SRC, SINK = 0, len(labs) + 1
        edges = []
        for li in labs:
            for ins in feeders_for.get(li, []):
                src, _ = inserter_endpoints(ins, W, H)
                sk = kind_at(src)
                if sk == "chest":
                    edges.append((SRC, 1 + lab_pos[li], thr.rate(ins.kind)))
                elif sk == "lab":
                    si = idx_at(src)
                    if si in lab_pos:
                        edges.append((1 + lab_pos[si], 1 + lab_pos[li], thr.rate(ins.kind)))
        for li in labs:
            edges.append((1 + lab_pos[li], SINK, thr.science_per_lab))
        demand = len(labs) * thr.science_per_lab
        got = _max_flow(n_nodes, edges, SRC, SINK)
        if got < demand - 1e-6:
            V.append(Violation("science_infeasible",
                               f"science max-flow {got:.3f} < demand {demand:.3f} "
                               f"(daisy-chain throughput insufficient)"))

    # --- power coverage: labs, vatbrains, inserters, (>=1 roboport tile) ---
    poles = cell.of_kind("pole")
    robos = cell.of_kind("roboport")
    def entity_powered(e):
        return any(tile_powered(t, poles, W, H) for t in footprint(e, W, H))
    for e in cell.entities:
        if e.kind in ("lab", "vatbrain") or e.kind in INSERTER_KINDS:
            if not entity_powered(e):
                V.append(Violation("unpowered",
                                   f"{e.kind} at ({e.x},{e.y}) has no pole in range"))
    for e in robos:
        if not entity_powered(e):
            V.append(Violation("unpowered",
                               f"roboport at ({e.x},{e.y}) has no pole in range"))

    # --- pole network connectivity ---
    if poles and not _poles_connected(poles, W, H):
        V.append(Violation("pole_disconnected",
                           "power poles do not form a single connected network"))
    elif not poles and (labs or vats):
        V.append(Violation("unpowered", "no power poles in cell"))

    # --- roboports (only if not amortised) ---
    if not cell.amortized_roboports:
        chests = cell.of_kind("chest")
        for c in chests:
            # A chest is covered if it lies within ROBOPORT_RANGE (Chebyshev) of
            # any tile of any roboport's 3x3 footprint.
            covered = any(
                min_image_delta(c.x, rt[0], W) <= ROBOPORT_RANGE and
                min_image_delta(c.y, rt[1], H) <= ROBOPORT_RANGE
                for r in robos for rt in footprint(r, W, H)
            )
            if not covered:
                V.append(Violation("roboport_chest_uncovered",
                                   f"chest at ({c.x},{c.y}) not in any roboport range"))
        if robos and not _roboports_connected(robos, W, H):
            V.append(Violation("roboport_disconnected",
                               "roboports do not form a single connected network"))

    return V


def is_valid(cell: Cell, thr: Throughput = DEFAULT_THROUGHPUT) -> bool:
    return not validate(cell, thr)


# ---------------------------------------------------------------------------
# Roboport amortisation (coarse lattice, applied analytically to tiles_per_lab)
# ---------------------------------------------------------------------------

def roboport_amortization(spacing: int = ROBOPORT_CONNECT):
    """Fine cells omit roboports; account for them as a coarse square lattice.

    A roboport lattice at `spacing` (<= ROBOPORT_CONNECT Chebyshev) is both
    connected and (since spacing < 61 coverage) fully covers the plane, so every
    requester chest is in range.  Returns the area overhead factor to multiply
    tiles_per_lab by (one 3x3 roboport + ~1 pole per spacing^2 tiles).
    """
    robo_tiles = ROBOPORT.w * ROBOPORT.h        # 9
    pole_tiles = 1                              # one pole to power the roboport
    overhead = (robo_tiles + pole_tiles) / (spacing * spacing)
    return 1.0 / (1.0 - overhead)


# ===========================================================================
# Phase 1 — core lattice search (labs + vatbrains only; no support yet)
# ===========================================================================
#
# A "core" is a unit cell holding only labs and vatbrains on regular grids that
# divide the cell.  Both objective metrics (effects_per_lab, vatbrains_per_lab)
# are exact functions of the core geometry (`metrics`), so we enumerate cores
# cheaply, dedupe by metric signature, and keep the Pareto frontier that
# maximises effects_per_lab while minimising vatbrains_per_lab.  Physical
# feasibility (room for inserters/chests/poles) is a *separate* completion pass
# (Phase 2); a core on this frontier is only an upper bound on what's buildable.

VATBRAIN_ANCHOR_WINDOW = (VATBRAIN.w + 2 * VATBRAIN_RANGE) + (LAB.w - 1)  # 27


@dataclass
class CoreSearchParams:
    cell_dims: tuple = (12, 14, 18, 21, 24)   # candidate W and H values
    max_offset: int = 12                      # cap on vatbrain-offset sweep per axis


def _grid_counts(period_total: int, min_spacing: int):
    """Counts n (>=1) that evenly divide `period_total` with spacing >= min_spacing."""
    return [n for n in range(1, period_total // min_spacing + 1)
            if period_total % n == 0]


def _core_has_overlap(labs, vats, W, H) -> bool:
    lab_tiles = set()
    for l in labs:
        lab_tiles |= footprint(l, W, H)
    for v in vats:
        if footprint(v, W, H) & lab_tiles:
            return True
    return False


def iter_cores(params: CoreSearchParams = CoreSearchParams()):
    """Yield (metrics_dict, Cell) for every non-overlapping core in the family.

    Labs sit on an nxL x nyL grid at the cell origin; vatbrains on an nxV x nyV
    grid swept over offsets relative to the labs.  The vatbrain offset only needs
    to range over one lab period (the coverage pattern is periodic in it), capped
    at `max_offset` to bound the sweep.
    """
    for W in params.cell_dims:
        for H in params.cell_dims:
            for nxL in _grid_counts(W, LAB.w):
                for nyL in _grid_counts(H, LAB.h):
                    plx, ply = W // nxL, H // nyL
                    labs = [Placed("lab", i * plx, j * ply)
                            for i in range(nxL) for j in range(nyL)]
                    for nxV in _grid_counts(W, VATBRAIN.w):
                        for nyV in _grid_counts(H, VATBRAIN.h):
                            pvx, pvy = W // nxV, H // nyV
                            ox_lim = min(plx, params.max_offset)
                            oy_lim = min(ply, params.max_offset)
                            for vox in range(ox_lim):
                                for voy in range(oy_lim):
                                    vats = [Placed("vatbrain",
                                                   (vox + i * pvx) % W,
                                                   (voy + j * pvy) % H)
                                            for i in range(nxV) for j in range(nyV)]
                                    if _core_has_overlap(labs, vats, W, H):
                                        continue
                                    cell = Cell(W, H, list(labs) + vats)
                                    yield metrics(cell), cell


@dataclass
class ColumnSearchParams:
    """The reference-style family: groups of `g` touching vatbrain columns
    (spacing 7) sharing the cell's x-period with one lab column in the gap, and
    *independent* vatbrain (Vy) / lab (Ly) vertical spacings — the incommensurate
    6-vs-7 the even-grid family can't express.  vatbrains/lab = g * Ly / Vy."""
    g_values:  tuple = (1, 2, 3)            # touching vatbrain columns per group
    gap_extra: tuple = (3, 4, 5, 6, 8, 10, 12)  # gap width beyond the columns -> Px = 7g + extra
    vy_values: tuple = (7, 8, 9, 10, 12)    # vatbrain vertical spacing (>= 7)
    ly_values: tuple = (3, 4, 5, 6, 7)      # lab vertical spacing (>= 3)
    max_h:     int = 60                     # cap on lcm(Vy, Ly)


def _lcm(a, b):
    return a * b // math.gcd(a, b)


def iter_column_cores(params: ColumnSearchParams = ColumnSearchParams()):
    """Yield (metrics, Cell) for the column-motif family.

    g touching vatbrain columns at x in {0,7,...,7(g-1)}, one lab column placed
    in the gap; vatbrains tiled vertically at Vy, labs at Ly, cell H = lcm(Vy,Ly).
    The lab's x/y offset within the gap/period is swept.
    """
    for g in params.g_values:
        cols_w = 7 * g
        for extra in params.gap_extra:
            Px = cols_w + extra
            for Vy in params.vy_values:
                for Ly in params.ly_values:
                    H = _lcm(Vy, Ly)
                    if H > params.max_h:
                        continue
                    vats = [Placed("vatbrain", 7 * c, y)
                            for c in range(g) for y in range(0, H, Vy)]
                    for lox in range(cols_w, Px - (LAB.w - 1)):
                        for loy in range(Ly):
                            labs = [Placed("lab", lox, (loy + Ly * k) % H)
                                    for k in range(H // Ly)]
                            if _core_has_overlap(labs, vats, Px, H):
                                continue
                            cell = Cell(Px, H, list(labs) + vats)
                            yield metrics(cell), cell


def _pareto(points):
    """Keep points that maximise effects_per_lab and minimise vatbrains_per_lab.

    `points` is a list of (metrics_dict, Cell).  A point is dominated if another
    has effects >= and vatbrains <= it (with at least one strict).
    """
    kept = []
    for i, (mi, ci) in enumerate(points):
        ei, vi = mi["effects_per_lab"], mi["vatbrains_per_lab"]
        dominated = False
        for j, (mj, _cj) in enumerate(points):
            if i == j:
                continue
            ej, vj = mj["effects_per_lab"], mj["vatbrains_per_lab"]
            if ej >= ei - 1e-9 and vj <= vi + 1e-9 and (ej > ei + 1e-9 or vj < vi - 1e-9):
                dominated = True
                break
        if not dominated:
            kept.append((mi, ci))
    return kept


def search_frontier(core_iters=None):
    """Return the Pareto frontier of cores, sorted by effects_per_lab.

    `core_iters` is an iterable of (metrics, Cell) generators; default is the
    even-grid family plus the column-motif family.  Each entry is a dict with
    effects_per_lab, vatbrains_per_lab, overlap (= effects/vatbrains),
    tiles_per_lab, cell dims/counts, and the representative `cell`.  Among cores
    with identical (effects, vatbrains) the smallest-area cell is kept.
    """
    if core_iters is None:
        core_iters = [iter_cores(), iter_column_cores()]
    best = {}   # (eff, vpl) signature -> (metrics, cell)
    for it in core_iters:
        for m, cell in it:
            sig = (round(m["effects_per_lab"], 4), round(m["vatbrains_per_lab"], 4))
            prev = best.get(sig)
            if prev is None or (cell.W * cell.H) < (prev[1].W * prev[1].H):
                best[sig] = (m, cell)
    front = _pareto(list(best.values()))
    out = []
    for m, cell in front:
        eff, vpl = m["effects_per_lab"], m["vatbrains_per_lab"]
        out.append({
            "effects_per_lab": eff,
            "vatbrains_per_lab": vpl,
            "overlap": (eff / vpl) if vpl else 0.0,
            "tiles_per_lab": m["tiles_per_lab"],
            "labs": m["labs"], "vatbrains": m["vatbrains"],
            "cell_w": cell.W, "cell_h": cell.H,
            "cell": cell,
        })
    out.sort(key=lambda r: r["effects_per_lab"])
    return out


# ===========================================================================
# Phase 2 — completion (place support, feasibility-filter the cores)
# ===========================================================================
#
# A core has only labs + vatbrains.  `complete` greedily wires it up -- a
# cartridge inserter+chest per vatbrain, a science feeder per lab (daisy-chaining
# off an adjacent lab, or its own chest), and a power-pole grid -- then runs the
# Phase-0 `validate`.  It returns a fully valid Cell or None.  Support lives in
# the core's free tiles (the gaps), so it never changes tiles_per_lab; it only
# decides whether a core is physically buildable.  The greedy is a *lower bound*
# on feasibility: a None means "this greedy couldn't wire it", which for tight
# cores is the intended filter, but a cleverer router might still succeed.

_NORMALS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
_DROP_FOR_NORMAL = {(1, 0): "W", (-1, 0): "E", (0, 1): "N", (0, -1): "S"}


def _edge_tiles(e: Placed, n, W, H):
    """Tiles on entity `e`'s boundary facing outward-normal `n` (wrapped)."""
    s = SPECS[e.kind]
    xr, yr = range(e.x, e.x + s.w), range(e.y, e.y + s.h)
    if n == (1, 0):    xr = [e.x + s.w - 1]
    elif n == (-1, 0): xr = [e.x]
    elif n == (0, 1):  yr = [e.y + s.h - 1]
    elif n == (0, -1): yr = [e.y]
    return [((x) % W, (y) % H) for x in xr for y in yr]


def _feed(target: Placed, occ: dict, ents: list, W, H, science: bool) -> bool:
    """Place one inserter feeding `target`.  Tries every side, regular then long
    inserter.  Pass 1 sources from a chest (reused or freshly placed on a free
    tile); pass 2 (science only) daisy-chains off an adjacent lab.  Preferring a
    chest avoids chestless daisy cycles (which the max-flow check would reject).
    Mutates occ/ents on success."""
    def _emit(ins, kind, drop):
        occ[ins] = kind
        ents.append(Placed(kind, ins[0], ins[1], drop))

    def _iter():
        for n in _NORMALS:
            drop = _DROP_FOR_NORMAL[n]
            for Te in _edge_tiles(target, n, W, H):
                for kind, reach in (("inserter", 1), ("long_inserter", 2)):
                    ins = ((Te[0] + n[0] * reach) % W, (Te[1] + n[1] * reach) % H)
                    src = ((Te[0] + n[0] * 2 * reach) % W, (Te[1] + n[1] * 2 * reach) % H)
                    if ins not in occ:
                        yield ins, src, kind, drop

    for ins, src, kind, drop in _iter():       # pass 1: chest source
        sk = occ.get(src)
        if sk == "chest":
            _emit(ins, kind, drop)
            return True
        if src not in occ:
            occ[src] = "chest"
            ents.append(Placed("chest", src[0], src[1]))
            _emit(ins, kind, drop)
            return True
    if science:                                # pass 2: daisy off an adjacent lab
        for ins, src, kind, drop in _iter():
            if occ.get(src) == "lab":
                _emit(ins, kind, drop)
                return True
    return False


def _place_power(ents: list, occ: dict, W, H, spacing: int = 6) -> bool:
    """Drop a spacing-6 pole grid on free tiles, fix coverage holes, and require
    the result to be a single connected network.  Returns False if a required
    entity can't be powered or the network is disconnected."""
    poles = [e for e in ents if e.kind == "pole"]
    for i in range(0, W, spacing):
        for j in range(0, H, spacing):
            if (i, j) not in occ:
                occ[(i, j)] = "pole"
                p = Placed("pole", i, j)
                ents.append(p)
                poles.append(p)
    need = [e for e in ents if e.kind in ("lab", "vatbrain") or e.kind in INSERTER_KINDS]

    def covered(e):
        return any(tile_powered(t, poles, W, H) for t in footprint(e, W, H))

    for e in need:                          # patch any uncovered entity
        if covered(e):
            continue
        placed = False
        for (tx, ty) in footprint(e, W, H):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    ft = ((tx + dx) % W, (ty + dy) % H)
                    if ft not in occ:
                        occ[ft] = "pole"
                        p = Placed("pole", ft[0], ft[1])
                        ents.append(p)
                        poles.append(p)
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
        if not covered(e):
            return False

    # Connectivity: add bridging poles on free tiles until the network is one
    # component (the "+1 pole per cell" needed to tile a coverage-only layout).
    free_tiles = [(x, y) for x in range(W) for y in range(H) if (x, y) not in occ]
    while not _poles_connected(poles, W, H):
        anchors = [(p.x, p.y) for p in poles]
        base = _periodic_components(anchors, W, H, _pole_link)
        best, best_gain = None, 0
        for ft in free_tiles:
            gain = base - _periodic_components(anchors + [ft], W, H, _pole_link)
            if gain > best_gain:
                best_gain, best = gain, ft
        if best is None:                    # nothing reduces the component count
            return False
        occ[best] = "pole"
        p = Placed("pole", best[0], best[1])
        ents.append(p)
        poles.append(p)
        free_tiles.remove(best)
    return True


def complete(core: Cell, thr: Throughput = DEFAULT_THROUGHPUT):
    """Wire a labs+vatbrains core into a fully valid Cell, or return None."""
    W, H = core.W, core.H
    ents = list(core.entities)
    occ = {}
    for e in ents:
        for t in footprint(e, W, H):
            if t in occ:
                return None
            occ[t] = e.kind
    for vb in [e for e in core.entities if e.kind == "vatbrain"]:
        if not _feed(vb, occ, ents, W, H, science=False):
            return None
    for lab in [e for e in core.entities if e.kind == "lab"]:
        if not _feed(lab, occ, ents, W, H, science=True):
            return None
    if not _place_power(ents, occ, W, H):
        return None
    cell = Cell(W, H, ents)
    return cell if is_valid(cell, thr) else None


def buildable_frontier(core_iters=None, thr: Throughput = DEFAULT_THROUGHPUT):
    """Run `complete` on every frontier core; keep the buildable ones.

    Returns the frontier list (same shape as `search_frontier`) restricted to
    cores that completed, with `cell` replaced by the fully-wired cell and a
    `support` count block added.
    """
    out = []
    for r in search_frontier(core_iters):
        full = complete(r["cell"], thr)
        if full is None:
            continue
        m = metrics(full)
        r = dict(r)
        r["cell"] = full
        r["support"] = {k: m["counts"][k] for k in
                        ("chest", "pole", "inserter", "long_inserter")}
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Human-readable rendering
# ---------------------------------------------------------------------------

_BUILDING_CHARS = {"lab": "L", "vatbrain": "V", "chest": "c",
                   "pole": "+", "roboport": "R"}
_INSERTER_ARROW = {"inserter":      {"N": "^", "S": "v", "E": ">", "W": "<"},
                   "long_inserter": {"N": "n", "S": "s", "E": "e", "W": "w"}}


def render_cell(cell: Cell) -> str:
    """ASCII picture of one unit cell (one char per tile, y downward).

    L=lab  V=vatbrain  c=chest  +=pole  R=roboport  .=empty
    ^v<>=regular inserter (drop direction)   nsew=long-handed inserter
    """
    grid = [["." for _ in range(cell.W)] for _ in range(cell.H)]
    for e in cell.entities:           # buildings/chests/poles first (blocks)
        if e.kind in INSERTER_KINDS:
            continue
        ch = _BUILDING_CHARS.get(e.kind, "?")
        for (x, y) in footprint(e, cell.W, cell.H):
            grid[y][x] = ch
    for e in cell.entities:           # inserters on top (single tiles)
        if e.kind in INSERTER_KINDS:
            grid[e.y][e.x] = _INSERTER_ARROW[e.kind].get(e.direction, "?")
    return "\n".join("".join(row) for row in grid)


def describe(result) -> str:
    """Pretty block for a frontier result dict (or a bare Cell)."""
    cell = result["cell"] if isinstance(result, dict) else result
    m = result if isinstance(result, dict) else metrics(result)
    lines = []
    lines.append(
        f"effects/lab={m['effects_per_lab']:.3f}  "
        f"vatbrains/lab={m['vatbrains_per_lab']:.3f}  "
        f"overlap={m.get('overlap', m['effects_per_lab'] / m['vatbrains_per_lab']):.2f}  "
        f"tiles/lab={m['tiles_per_lab']:.1f}")
    cnt = m.get("counts") or metrics(cell)["counts"]
    robo = round((cell.W * cell.H) / (ROBOPORT_CONNECT * ROBOPORT_CONNECT), 3)
    lines.append(
        f"cell {cell.W}x{cell.H}  labs={cnt['lab']} vatbrains={cnt['vatbrain']} "
        f"chests={cnt['chest']} poles={cnt['pole']} "
        f"inserters={cnt['inserter']}+{cnt['long_inserter']}long  "
        f"roboports={robo} (amortized: 1 per {ROBOPORT_CONNECT}x{ROBOPORT_CONNECT}, not shown)")
    lines.append("legend: L=lab V=vatbrain c=chest +=pole  ^v<>=inserter  nsew=long-inserter")
    lines.append(render_cell(cell))
    return "\n".join(lines)


# Factorio prototype names, taken from the eff/lab=16 reference build
# (16_2.527_reference.txt): vat-brain, lab, requester-chest, bulk-inserter,
# long-handed-inserter, and nexelit-power-pole as the fill pole (the ref also
# uses big-electric-pole / py-roboport-mk02 for long-distance + logistics, but
# we amortize roboports out of the cell and use one pole type for fill).
BLUEPRINT_NAMES = {
    "lab": "lab", "vatbrain": "vat-brain", "chest": "requester-chest",
    "pole": "nexelit-power-pole", "roboport": "py-roboport-mk02",
    "inserter": "bulk-inserter", "long_inserter": "long-handed-inserter",
}
# Factorio 2.0 16-direction codes (cardinals are multiples of 4; N=0 E=4 S=8
# W=12).  Our `direction` is the DROP (output) direction, but Factorio's inserter
# `direction` field is the PICKUP (input) side -- the opposite -- so we emit the
# 180-degree-flipped code (confirmed in-game: unflipped inserters faced backwards).
_BP_DIRECTION = {"N": 8, "E": 12, "S": 0, "W": 4}

# Factorio version stamp = major<<48 | minor<<32 | patch<<16 | dev.  This is
# 2.0.76 (562949958402048), matching the reference blueprints; a 1.1 stamp makes
# 2.0 take the migration path and report "error importing string".
BLUEPRINT_VERSION = 562949958402048


def to_blueprint(cell: Cell, name_map: Optional[dict] = None,
                 version: int = BLUEPRINT_VERSION) -> str:
    """Encode the cell as an importable Factorio blueprint string.

    Best-effort: entity names are the PyAnodons defaults (`BLUEPRINT_NAMES`,
    override via `name_map` for other modpack versions); tile anchors are
    converted to entity-center positions; inserter drop-direction maps to the
    Factorio 2.0 16-direction code.  The `version` defaults to 2.0.76 (matching
    the reference builds); pass a different stamp for another game version.
    Positions are exact; double-check entity names against your modpack.
    """
    names = {**BLUEPRINT_NAMES, **(name_map or {})}
    entities = []
    for i, e in enumerate(cell.entities, 1):
        s = SPECS[e.kind]
        ent = {"entity_number": i, "name": names[e.kind],
               "position": {"x": e.x + s.w / 2.0, "y": e.y + s.h / 2.0}}
        if e.kind in INSERTER_KINDS:
            ent["direction"] = _BP_DIRECTION[e.direction]
        entities.append(ent)
    bp = {"blueprint": {"item": "blueprint", "version": version,
                        "entities": entities}}
    raw = json.dumps(bp, separators=(",", ":")).encode()
    return "0" + base64.b64encode(zlib.compress(raw, 9)).decode()


if __name__ == "__main__":
    front = search_frontier()
    print(f"{'eff/lab':>8} {'vb/lab':>8} {'overlap':>8} {'tiles/lab':>10} "
          f"{'labs':>5} {'vats':>5}  cell")
    for r in front:
        print(f"{r['effects_per_lab']:8.3f} {r['vatbrains_per_lab']:8.3f} "
              f"{r['overlap']:8.2f} {r['tiles_per_lab']:10.1f} "
              f"{r['labs']:5d} {r['vatbrains']:5d}  {r['cell_w']}x{r['cell_h']}")
    # Render the extremes of the frontier.
    if front:
        print("\n--- lowest vatbrains/lab ---")
        print(describe(front[0]))
        print("\n--- highest effects/lab ---")
        print(describe(front[-1]))
