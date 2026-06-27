"""Tests for vatbrain_layout.py — Phase 0 geometry kernel + validator.

Strategy: exercise the geometry primitives on hand-computable cases, verify
`metrics` on a constructed cell, build one fully-valid baseline cell and assert
`validate` is silent, then mutate that baseline (or build a focused fixture) to
break each constraint and assert the specific violation fires.
"""
import math

import pytest

import vatbrain_layout as vl
from vatbrain_layout import Placed, Cell, Throughput


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------

def test_footprint_wraps_on_torus():
    fp = vl.footprint(Placed("vatbrain", 8, 8), 12, 12)
    assert len(fp) == 49
    assert (8, 8) in fp
    assert (0, 0) in fp            # 8..14 mod 12 wraps through 0,1,2


def test_min_image_delta():
    assert vl.min_image_delta(11, 3, 20) == 8
    assert vl.min_image_delta(8, 0, 10) == 2      # min(8, 2)
    assert vl.min_image_delta(5, 5, 10) == 0


def test_overlap_translate_count():
    # [-8,14] vs [5,7] on period 10 -> translates k in {0,1}
    assert vl._overlap_translate_count(-8, 14, 5, 7, 10) == 2
    # box fully covers a small interval once on a large period
    assert vl._overlap_translate_count(0, 22, 0, 2, 24) == 1


def test_inserter_endpoints_regular_and_long():
    src, dest = vl.inserter_endpoints(Placed("inserter", 3, 0, "W"), 24, 24)
    assert dest == (2, 0) and src == (4, 0)
    src, dest = vl.inserter_endpoints(Placed("long_inserter", 3, 0, "E"), 24, 24)
    assert dest == (5, 0) and src == (1, 0)


def test_vatbrain_effect_count_counts_torus_copies():
    vb = Placed("vatbrain", 0, 0)
    lab = Placed("lab", 5, 5)
    # 5x5 lab, 23x23 area (range 8), strict containment.  On a 10x10 torus 2
    # copies cover in x, 2 in y -> 4.
    assert vl.vatbrain_lab_effect_count(vb, lab, 10, 10) == 4
    # On a big torus a single copy covers a nearby lab once.
    assert vl.vatbrain_lab_effect_count(vb, Placed("lab", 9, 9), 100, 100) == 1


def test_roboport_amortization_factor():
    f = vl.roboport_amortization(59)
    assert math.isclose(f, 1.0 / (1.0 - 10.0 / 3481.0), rel_tol=1e-9)
    assert 1.002 < f < 1.004        # ~0.3% overhead


# ---------------------------------------------------------------------------
# Helpers for building valid cells
# ---------------------------------------------------------------------------

def _fill_poles(entities, W, H, spacing=6):
    """Drop poles on a `spacing` grid, skipping already-occupied tiles."""
    occ = set()
    for e in entities:
        occ |= vl.footprint(e, W, H)
    for i in range(0, W, spacing):
        for j in range(0, H, spacing):
            if (i, j) not in occ:
                entities.append(Placed("pole", i, j))


def _baseline_cell():
    """One 5x5 lab (tiles 0-4) + one vatbrain, each directly fed by its own
    chest, powered by a spacing-6 pole grid.  W=H=24."""
    W = H = 24
    ents = [
        Placed("lab", 0, 0),
        Placed("vatbrain", 8, 8),
        # science: chest(6,2) -> inserter(5,2,W) -> lab tile (4,2)
        Placed("chest", 6, 2),
        Placed("inserter", 5, 2, "W"),
        # cartridge: chest(6,8) -> inserter(7,8,E) -> vatbrain tile (8,8)
        Placed("chest", 6, 8),
        Placed("inserter", 7, 8, "E"),
    ]
    _fill_poles(ents, W, H)
    return Cell(W, H, ents)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def test_metrics_baseline():
    m = vl.metrics(_baseline_cell())
    assert m["labs"] == 1
    assert m["vatbrains"] == 1
    assert m["effects_per_lab"] == pytest.approx(1.0)
    assert m["vatbrains_per_lab"] == pytest.approx(1.0)
    assert m["tiles_per_lab"] == pytest.approx(24 * 24 / 1)


# ---------------------------------------------------------------------------
# validate — clean baseline
# ---------------------------------------------------------------------------

def test_baseline_is_valid():
    v = vl.validate(_baseline_cell())
    assert v == [], f"unexpected violations: {[(x.code, x.detail) for x in v]}"
    assert vl.is_valid(_baseline_cell())


# ---------------------------------------------------------------------------
# validate — one mutation per constraint
# ---------------------------------------------------------------------------

def _codes(cell, thr=vl.DEFAULT_THROUGHPUT):
    return {x.code for x in vl.validate(cell, thr)}


def test_overlap_detected():
    c = _baseline_cell()
    c.entities.append(Placed("lab", 8, 8))   # straight on top of the vatbrain
    assert "overlap" in _codes(c)


def test_vatbrain_without_cartridge():
    c = _baseline_cell()
    # drop the cartridge chest -> the inserter's source is no longer a chest
    c.entities = [e for e in c.entities if not (e.kind == "chest" and (e.x, e.y) == (6, 8))]
    assert "vatbrain_no_cartridge" in _codes(c)


def test_lab_without_science():
    c = _baseline_cell()
    c.entities = [e for e in c.entities
                  if not (e.kind == "inserter" and (e.x, e.y) == (5, 2))]
    assert "lab_no_science" in _codes(c)


def test_unpowered_when_no_poles():
    c = _baseline_cell()
    c.entities = [e for e in c.entities if e.kind != "pole"]
    assert "unpowered" in _codes(c)


def test_pole_disconnected():
    """Two labs far apart, each locally powered, but the two poles are out of
    wire reach of each other -> connectivity fails while nothing else does."""
    W = H = 48
    ents = [
        Placed("lab", 0, 0),                              # 5x5 -> tiles 0-4
        Placed("chest", 6, 2), Placed("inserter", 5, 2, "W"),
        Placed("pole", 6, 6),
        Placed("lab", 24, 24),                            # tiles 24-28
        Placed("chest", 30, 26), Placed("inserter", 29, 26, "W"),
        Placed("pole", 30, 30),
    ]
    codes = _codes(Cell(W, H, ents))
    assert codes == {"pole_disconnected"}, codes


def test_poles_connected_helper():
    # A 2-D grid connects in both axes (within wire reach 18).
    grid = [Placed("pole", i, j) for i in (0, 6) for j in (0, 6)]
    assert vl._poles_connected(grid, 12, 12)
    # A single row connects horizontally but not vertically (image is 24 > 18).
    assert not vl._poles_connected(
        [Placed("pole", 0, 0), Placed("pole", 6, 0)], 24, 24)
    # Two poles too far apart in every direction.
    assert not vl._poles_connected(
        [Placed("pole", 0, 0), Placed("pole", 20, 20)], 48, 48)


# ---------------------------------------------------------------------------
# Daisy-chain throughput (max-flow)
# ---------------------------------------------------------------------------

def _daisy_chain_cell():
    """chest -> lab1 -> lab2 -> lab3: a vertical column of 5x5 labs (tiles y
    0-4 / 6-10 / 12-16, 1-tile gaps), science daisy-chained downward."""
    W, H = 14, 18
    ents = [
        Placed("lab", 4, 0), Placed("lab", 4, 6), Placed("lab", 4, 12),
        Placed("chest", 10, 2), Placed("inserter", 9, 2, "W"),  # chest -> lab1 (head)
        Placed("inserter", 6, 5, "S"),    # lab1(6,4) -> lab2(6,6)
        Placed("inserter", 6, 11, "S"),   # lab2(6,10) -> lab3(6,12)
        Placed("pole", 1, 2), Placed("pole", 11, 2),
        Placed("pole", 1, 8), Placed("pole", 11, 8),
        Placed("pole", 1, 14), Placed("pole", 11, 14),
    ]
    return Cell(W, H, ents)


def test_daisy_chain_feasible_at_default_throughput():
    assert vl.validate(_daisy_chain_cell()) == [], \
        [(x.code, x.detail) for x in vl.validate(_daisy_chain_cell())]


def test_daisy_chain_infeasible_when_head_inserter_too_slow():
    # head inserter must carry 3 * 1.349 = 4.047/s; cap it below that
    slow = Throughput(inserter_regular=2.0)
    assert "science_infeasible" in _codes(_daisy_chain_cell(), slow)


# ---------------------------------------------------------------------------
# Phase 1 — core lattice search
# ---------------------------------------------------------------------------

_SMALL = vl.CoreSearchParams(cell_dims=(12, 14, 18), max_offset=6)


def test_iter_cores_are_overlap_free():
    n = 0
    for _m, cell in vl.iter_cores(_SMALL):
        labs = cell.of_kind("lab")
        vats = cell.of_kind("vatbrain")
        assert labs and vats
        assert not vl._core_has_overlap(labs, vats, cell.W, cell.H)
        n += 1
    assert n > 0


def test_frontier_is_pareto_monotone():
    front = vl.search_frontier([vl.iter_cores(_SMALL)])
    assert len(front) >= 3
    # Sorted by effects ascending; vatbrains must strictly increase along it
    # (otherwise a later point would dominate an earlier one).
    for a, b in zip(front, front[1:]):
        assert b["effects_per_lab"] > a["effects_per_lab"] - 1e-9
        assert b["vatbrains_per_lab"] > a["vatbrains_per_lab"] - 1e-9


def test_frontier_respects_packing_ceiling():
    # At most 4 non-overlapping 7-spaced vatbrain anchors fit in the 27-wide lab
    # window per axis -> effects_per_lab <= 16 (the reference build's value).
    for r in vl.search_frontier([vl.iter_cores(_SMALL)]):
        assert r["effects_per_lab"] <= 16 + 1e-6
        assert r["vatbrains_per_lab"] > 0


def test_frontier_cells_have_no_lab_vatbrain_overlap():
    for r in vl.search_frontier([vl.iter_cores(_SMALL)]):
        cell = r["cell"]
        assert not vl._core_has_overlap(
            cell.of_kind("lab"), cell.of_kind("vatbrain"), cell.W, cell.H)


def test_column_family_reaches_reference_quality():
    # The reference cell family (g=2, Px=19, Vy=7, Ly=6) should reach ~16
    # effects/lab at ~2*6/7 = 1.714 vatbrains/lab — what the even grid can't.
    front = vl.search_frontier([vl.iter_column_cores(
        vl.ColumnSearchParams(g_values=(2,), gap_extra=(5,),
                              vy_values=(7,), ly_values=(6,)))])
    hi = max(front, key=lambda r: r["effects_per_lab"])
    assert hi["effects_per_lab"] >= 15.0
    assert hi["vatbrains_per_lab"] == pytest.approx(12 / 7, abs=0.05)


def test_complete_spacious_core_validates():
    # one 5x5 lab + one vatbrain with plenty of room -> completion wires it up
    core = Cell(24, 24, [Placed("lab", 2, 2), Placed("vatbrain", 12, 12)])
    full = vl.complete(core)
    assert full is not None
    assert vl.validate(full) == [], [(x.code, x.detail) for x in vl.validate(full)]
    # support was actually added
    cnt = vl.metrics(full)["counts"]
    assert cnt["chest"] >= 2 and cnt["pole"] >= 1
    assert cnt["inserter"] + cnt["long_inserter"] >= 2


def test_complete_impossible_core_returns_none():
    # a 7x7 vatbrain fills a 7x7 torus -> no free tiles to feed it
    core = Cell(7, 7, [Placed("vatbrain", 0, 0)])
    assert vl.complete(core) is None


def test_cpsat_designer_produces_valid_build():
    import vatbrain_cpsat as cp
    # 3-lab column, target average 8 effects/lab -> CP-SAT places vatbrains AND
    # routes all support; the result must be a fully valid cell.
    cell, st = cp.design(19, 18, lab_x=14, E=8, time_limit=30)
    assert st in ("OPTIMAL", "FEASIBLE"), st
    assert vl.validate(cell) == [], [(x.code, x.detail) for x in vl.validate(cell)]
    m = vl.metrics(cell)
    assert m["labs"] >= 1
    assert m["effects_per_lab"] >= 8 - 1e-6      # every placed lab meets the target
    assert m["counts"]["chest"] >= 1 and m["counts"]["pole"] >= 1  # support placed


def test_to_blueprint_roundtrips():
    import base64
    import json
    import zlib
    cell = _baseline_cell()
    bp = vl.to_blueprint(cell)
    assert bp.startswith("0")
    data = json.loads(zlib.decompress(base64.b64decode(bp[1:])))
    ents = data["blueprint"]["entities"]
    assert len(ents) == len(cell.entities)
    # 5x5 lab anchored at (0,0) -> centre (2.5, 2.5); names mapped
    lab = next(e for e in ents if e["name"] == "vat-brain")  # 7x7 -> .5 centre
    assert lab["position"]["x"] % 1 == 0.5


def test_blueprint_inserter_direction_is_flipped():
    import base64
    import json
    import zlib
    # Factorio's inserter `direction` is the PICKUP side (opposite our drop
    # convention): a drop-North inserter must emit the South code (8), etc.
    expected = {"N": 8, "E": 12, "S": 0, "W": 4}
    cell = Cell(8, 8, [Placed("inserter", i, 0, d) for i, d in
                       enumerate(("N", "E", "S", "W"))])
    ents = json.loads(zlib.decompress(base64.b64decode(
        vl.to_blueprint(cell)[1:])))["blueprint"]["entities"]
    for e, d in zip(ents, ("N", "E", "S", "W")):
        assert e["direction"] == expected[d], (d, e["direction"])


def test_frontier_to_dict_structure():
    import vatbrain_cpsat as cp
    cell = _baseline_cell()
    m = vl.metrics(cell)
    front = [{"cell": cell, "effects_per_lab": m["effects_per_lab"],
              "vatbrains_per_lab": m["vatbrains_per_lab"],
              "overlap": m["effects_per_lab"] / m["vatbrains_per_lab"],
              "tiles_per_lab": m["tiles_per_lab"], "cell_w": cell.W, "cell_h": cell.H}]
    d = cp.frontier_to_dict(front)
    assert {"generator", "geometry", "throughput", "frontier"} <= set(d)
    assert d["geometry"]["vatbrain_range"] == 8 and d["geometry"]["lab_size"] == 5
    p = d["frontier"][0]
    for key in ("effects_per_lab", "vatbrains_per_lab", "cartridges_per_lab_per_s",
                "tiles_per_lab_breakdown", "counts", "render", "entities", "blueprint"):
        assert key in p, key


def test_pareto_filter_drops_dominated():
    def pt(e, v):
        return ({"effects_per_lab": e, "vatbrains_per_lab": v}, Cell(1, 1, []))
    pts = [pt(2.0, 0.1),   # frontier
           pt(4.0, 0.2),   # frontier
           pt(3.0, 0.3),   # dominated by (4.0, 0.2)
           pt(2.0, 0.5)]   # dominated by (2.0, 0.1)
    kept = {(m["effects_per_lab"], m["vatbrains_per_lab"]) for m, _ in vl._pareto(pts)}
    assert kept == {(2.0, 0.1), (4.0, 0.2)}


# ---------------------------------------------------------------------------
# Free 2-D engine + exact support router + unified frontier (vatbrain_cpsat)
# ---------------------------------------------------------------------------

def test_design_free_meets_coverage():
    import vatbrain_cpsat as cp
    # free 2-D placement: every placed lab must reach the effects target
    cell, st = cp.design_free(12, 12, 2, time_limit=20)
    assert st in ("OPTIMAL", "FEASIBLE"), st
    m = vl.metrics(cell)
    assert m["labs"] >= 1
    assert m["effects_per_lab"] >= 2 - 1e-6
    # design_free emits labs + vatbrains only (support is routed separately)
    assert set(m["counts"]) >= {"lab", "vatbrain"}
    assert m["counts"]["chest"] == 0 and m["counts"]["inserter"] == 0


def test_route_support_wires_fixed_machines():
    import vatbrain_cpsat as cp
    # one lab + one vatbrain with room -> the exact router attaches valid support
    machines = Cell(16, 16, [Placed("lab", 0, 0), Placed("vatbrain", 8, 8)])
    routed = cp.route_support(machines, time_limit=30)
    assert routed is not None
    assert vl.validate(routed) == [], [(x.code, x.detail) for x in vl.validate(routed)]
    cnt = vl.metrics(routed)["counts"]
    assert cnt["chest"] >= 1 and cnt["inserter"] + cnt["long_inserter"] >= 2


def test_route_support_impossible_returns_none():
    import vatbrain_cpsat as cp
    # a 7x7 vatbrain fills a 7x7 torus -> no free tile to feed it
    assert cp.route_support(Cell(7, 7, [Placed("vatbrain", 0, 0)])) is None


def test_frontier_free_mode_is_buildable():
    import vatbrain_cpsat as cp
    front = cp.frontier(mode="free", jobs=[(12, 12, 2)], warm_start=False)
    assert len(front) >= 1
    p = front[0]
    assert {"effects_per_lab", "vatbrains_per_lab", "cell"} <= set(p)
    assert p["vatbrains_per_lab"] > 0
    assert vl.is_valid(p["cell"])     # gate=True => route_support-validated


def test_frontier_column_mode():
    import vatbrain_cpsat as cp
    front = cp.frontier(mode="column", jobs=[(19, 18, 8)], time_limit=30)
    assert len(front) >= 1
    assert vl.is_valid(front[0]["cell"])
    assert front[0]["effects_per_lab"] >= 8 - 1e-6


def test_frontier_invalid_mode_raises():
    import vatbrain_cpsat as cp
    with pytest.raises(ValueError):
        cp.frontier(mode="bogus")


def test_finite_vatbrain_lab_effect_no_wrap():
    # In-plane coverage (no torus wrap, unlike vatbrain_lab_effect_count).
    vb = Placed("vatbrain", 0, 0)
    assert vl.finite_vatbrain_lab_effect(vb, Placed("lab", 5, 5)) == 1     # inside 23x23
    assert vl.finite_vatbrain_lab_effect(vb, Placed("lab", 60, 60)) == 0   # out of reach
    # a wrapped translate would cover here; the finite (planar) version must not
    assert vl.finite_vatbrain_lab_effect(vb, Placed("lab", 95, 95)) == 0


def test_finite_vatbrains_per_lab_adds_border():
    import vatbrain_cpsat as cp
    cell = Cell(14, 14, [Placed("lab", 0, 0), Placed("vatbrain", 7, 7)])
    m = vl.metrics(cell)
    vb_fin, tiles_fin = cp.finite_vatbrains_per_lab(cell, target_area=4000)
    # a finite build needs the edge border, so >= the infinite-tiling density/footprint
    assert vb_fin >= m["vatbrains_per_lab"] - 1e-9
    assert tiles_fin >= m["tiles_per_lab"] - 1e-9
