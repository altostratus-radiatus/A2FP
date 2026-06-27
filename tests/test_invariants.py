"""Tests for the Layer-1 invariant checks (`_check_invariants`) and the
generation coverage ledger that feeds the recipe/crafter coverage checks.

Two layers:
  1. Unit tests drive `_check_invariants` directly with hand-built fake
     flow/constraint objects, so each invariant is exercised in isolation —
     both its SILENT-on-clean and FIRE-on-broken behaviour.
  2. An integration test runs the real `_generate_recipe_variants` to prove the
     coverage ledger excludes RECIPES_HIGHEST_TIER_ONLY-filtered crafters (the
     exact false-FAIL the rewrite fixed): a lower-tier crafter that is accessible
     and recipe-referenced but legitimately variant-less must NOT be flagged.
"""
import math
import pytest
import pyano_optimizer as opt


# ---------------------------------------------------------------------------
# Fakes + helpers
# ---------------------------------------------------------------------------

class _FakeVar:
    """Stand-in for an OR-Tools flow variable."""
    def __init__(self, val):
        self._v = val
    def solution_value(self):
        return self._v


class _FakeConstraint:
    """Stand-in for an OR-Tools constraint (only dual_value is read)."""
    def __init__(self, dual):
        self._d = dual
    def dual_value(self):
        return self._d


def _mk(var_id, inputs, outputs, *, recipe_name=None, crafter_name=None, obj=1.0):
    return opt.Variant(var_id=var_id, inputs=dict(inputs), outputs=dict(outputs),
                       obj=obj, desc=var_id,
                       recipe_name=recipe_name, crafter_name=crafter_name)


def _run(variants, flows, **kwargs):
    """Call _check_invariants and return findings as {code: [(level, msg), ...]}."""
    flow_vars = {v.var_id: _FakeVar(flows.get(v.var_id, 0.0)) for v in variants}
    kwargs.setdefault("orphan_slacks", {})
    orphan_slacks = kwargs.pop("orphan_slacks")
    constraints = kwargs.pop("constraints", {})
    findings = opt._check_invariants(flow_vars, constraints, variants, orphan_slacks,
                                     **kwargs)
    out = {}
    for level, code, msg in findings:
        out.setdefault(code, []).append((level, msg))
    return out


def _ledger(recipe_emitted=(), recipe_eligible=(), crafter_emitted=(), crafter_eligible=()):
    return {
        "recipe_emitted":   set(recipe_emitted),
        "recipe_eligible":  set(recipe_eligible),
        "crafter_emitted":  set(crafter_emitted),
        "crafter_eligible": set(crafter_eligible),
    }


# A minimal balanced, target-satisfying solution reused as the "clean" baseline.
#   sci|asm  produces 1 'sci' (consumed by the lab), built on crafter 'asm'
#   lab|base produces 1 'research' (the target) consuming 1 'sci'
def _clean_setup():
    variants = [
        _mk("sci|asm", inputs={}, outputs={"sci": 1.0}, recipe_name="sci", crafter_name="asm"),
        _mk("lab|base", inputs={"sci": 1.0}, outputs={opt.RESEARCH_GOOD: 1.0}),
    ]
    flows = {"sci|asm": 1.0, "lab|base": 1.0}
    kwargs = dict(
        production_targets={opt.RESEARCH_GOOD: 1.0},
        objective=100.0,
        coverage_ledger=_ledger(recipe_emitted={"sci"}, recipe_eligible={"sci"},
                                crafter_emitted={"asm"}, crafter_eligible={"asm"}),
    )
    return variants, flows, kwargs


# ---------------------------------------------------------------------------
# Clean baseline — nothing should fire
# ---------------------------------------------------------------------------

def test_clean_solution_has_no_findings():
    variants, flows, kwargs = _clean_setup()
    assert _run(variants, flows, **kwargs) == {}


# ---------------------------------------------------------------------------
# Coverage ledger (checks 1 + 2)
# ---------------------------------------------------------------------------

def test_recipe_coverage_fires_on_eligible_but_unemitted():
    variants, flows, kwargs = _clean_setup()
    kwargs["coverage_ledger"] = _ledger(recipe_emitted={"a"}, recipe_eligible={"a", "b"},
                                        crafter_emitted={"c"}, crafter_eligible={"c"})
    out = _run(variants, flows, **kwargs)
    assert "recipe_coverage" in out
    assert out["recipe_coverage"][0][0] == "FAIL"
    assert "b" in out["recipe_coverage"][0][1]


def test_crafter_coverage_fires_on_eligible_but_unemitted():
    variants, flows, kwargs = _clean_setup()
    kwargs["coverage_ledger"] = _ledger(recipe_emitted={"a"}, recipe_eligible={"a"},
                                        crafter_emitted={"c1"}, crafter_eligible={"c1", "c2"})
    out = _run(variants, flows, **kwargs)
    assert "crafter_coverage" in out
    assert out["crafter_coverage"][0][0] == "FAIL"
    assert "c2" in out["crafter_coverage"][0][1]


def test_coverage_skipped_when_ledger_none():
    # No ledger (patched TURD-search path): coverage checks must not run at all,
    # even with zero variants, so the search isn't spammed with false FAILs.
    variants, flows, kwargs = _clean_setup()
    kwargs["coverage_ledger"] = None
    out = _run([], {}, production_targets={}, objective=1.0, coverage_ledger=None)
    assert "recipe_coverage" not in out and "crafter_coverage" not in out


def test_coverage_clean_when_eligible_subset_of_emitted():
    variants, flows, kwargs = _clean_setup()
    kwargs["coverage_ledger"] = _ledger(recipe_emitted={"a", "b"}, recipe_eligible={"a"},
                                        crafter_emitted={"c1", "c2"}, crafter_eligible={"c1"})
    out = _run(variants, flows, **kwargs)
    assert "recipe_coverage" not in out and "crafter_coverage" not in out


# ---------------------------------------------------------------------------
# Production targets (checks 3 + 4)
# ---------------------------------------------------------------------------

def test_target_producer_fires_when_no_producer():
    # 'research' is a target but no variant outputs it → LP would solve at 0.
    variants = [_mk("sci|asm", inputs={}, outputs={"sci": 1.0},
                    recipe_name="sci", crafter_name="asm")]
    out = _run(variants, {"sci|asm": 1.0},
               production_targets={opt.RESEARCH_GOOD: 1.0}, objective=1.0)
    assert "target_producer" in out and out["target_producer"][0][0] == "FAIL"


def test_target_production_fires_on_shortfall():
    variants, flows, kwargs = _clean_setup()
    flows["lab|base"] = 0.5          # only 0.5 research produced vs target 1.0
    out = _run(variants, flows, **kwargs)
    assert "target_production" in out and out["target_production"][0][0] == "FAIL"


def test_target_production_silent_at_exact_target():
    variants, flows, kwargs = _clean_setup()
    out = _run(variants, flows, **kwargs)
    assert "target_production" not in out


# ---------------------------------------------------------------------------
# Balance: free-sink surplus + deficit (checks 5 + 6)
# ---------------------------------------------------------------------------

def _free_sink_variants(produced, consumed):
    # x is the only unbalanced good: a producer and a pure consumer (no byproduct).
    return [
        _mk("make-x|asm", inputs={}, outputs={"x": produced},
            recipe_name="make-x", crafter_name="asm"),
        _mk("use-x|asm", inputs={"x": consumed}, outputs={},
            recipe_name="use-x", crafter_name="asm"),
    ]


def test_free_sink_fires_on_unbacked_surplus():
    # x produced 10, consumed 1 → net +9, no disposal slack → free-sink leak.
    variants = _free_sink_variants(produced=10.0, consumed=1.0)
    out = _run(variants, {"make-x|asm": 1.0, "use-x|asm": 1.0},
               production_targets={}, objective=1.0)
    assert "free_sink" in out and out["free_sink"][0][0] == "FAIL"
    assert "x" in out["free_sink"][0][1]


def test_free_sink_silent_with_disposal_slack():
    variants = _free_sink_variants(produced=10.0, consumed=1.0)
    out = _run(variants, {"make-x|asm": 1.0, "use-x|asm": 1.0},
               production_targets={}, objective=1.0,
               disposal_slacks={"x": _FakeVar(9.0)})
    assert "free_sink" not in out


def test_free_sink_silent_for_production_target():
    # A target legitimately carries positive net — must not be a free-sink.
    variants = [_mk("make-x|asm", inputs={}, outputs={"x": 10.0},
                    recipe_name="make-x", crafter_name="asm")]
    out = _run(variants, {"make-x|asm": 1.0},
               production_targets={"x": 5.0}, objective=1.0)
    assert "free_sink" not in out


def test_free_sink_silent_for_tiny_surplus():
    # Sub-1e-3 surplus is ε-pin / GLOP noise, not a leak.
    variants = _free_sink_variants(produced=1.0005, consumed=1.0)
    out = _run(variants, {"make-x|asm": 1.0, "use-x|asm": 1.0},
               production_targets={}, objective=1.0)
    assert "free_sink" not in out


def test_balance_deficit_fires_on_unbacked_deficit():
    # x consumed 10, produced 1 → net -9, not an orphan → masked chain break.
    variants = _free_sink_variants(produced=1.0, consumed=10.0)
    out = _run(variants, {"make-x|asm": 1.0, "use-x|asm": 1.0},
               production_targets={}, objective=1.0)
    assert "balance_deficit" in out and out["balance_deficit"][0][0] == "FAIL"


def test_balance_deficit_silent_for_orphan_input():
    variants = _free_sink_variants(produced=1.0, consumed=10.0)
    out = _run(variants, {"make-x|asm": 1.0, "use-x|asm": 1.0},
               production_targets={}, objective=1.0,
               orphan_slacks={"x": _FakeVar(9.0)})
    assert "balance_deficit" not in out


# ---------------------------------------------------------------------------
# Objective sanity (check 7)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("obj", [0.0, -5.0, math.inf, math.nan])
def test_objective_fires_on_bad_value(obj):
    variants, flows, kwargs = _clean_setup()
    kwargs["objective"] = obj
    out = _run(variants, flows, **kwargs)
    assert "objective" in out and out["objective"][0][0] == "FAIL"


def test_objective_silent_when_positive_finite():
    variants, flows, kwargs = _clean_setup()
    kwargs["objective"] = 123456.0
    assert "objective" not in _run(variants, flows, **kwargs)


def test_objective_skipped_when_none():
    variants, flows, kwargs = _clean_setup()
    kwargs["objective"] = None
    assert "objective" not in _run(variants, flows, **kwargs)


# ---------------------------------------------------------------------------
# Fuel groups (check 8)
# ---------------------------------------------------------------------------

def test_fuel_group_consumer_only_warns():
    # A crafter burns _fg but no fuel-conversion variant produces it → can't fuel.
    variants = [_mk("burn|smelter", inputs={"_fg": 1.0}, outputs={"plate": 1.0},
                    recipe_name="burn", crafter_name="smelter")]
    out = _run(variants, {"burn|smelter": 1.0},
               production_targets={}, objective=1.0,
               fuel_groups={("SolidFuel", frozenset()): "_fg"})
    assert "fuel_group" in out and out["fuel_group"][0][0] == "WARN"


def test_fuel_group_producer_only_silent():
    # A fuel-conversion variant produces _fg but nothing burns it (its consuming
    # crafter was tier-filtered) — benign, must NOT warn.
    variants = [_mk("_fuel_conv_0", inputs={"coal": 1.0}, outputs={"_fg": 1.0})]
    out = _run(variants, {"_fuel_conv_0": 1.0},
               production_targets={}, objective=1.0,
               fuel_groups={("SolidFuel", frozenset()): "_fg"})
    assert "fuel_group" not in out


# ---------------------------------------------------------------------------
# Lab weights (check 9)
# ---------------------------------------------------------------------------

def test_lab_weights_non_science_warns():
    variants, flows, kwargs = _clean_setup()
    kwargs["lab_weights"] = {"automation-science-pack": 1.0, "iron-plate": 0.5}
    out = _run(variants, flows, **kwargs)
    assert "lab_weights" in out and "iron-plate" in out["lab_weights"][0][1]


def test_lab_weights_all_science_silent():
    variants, flows, kwargs = _clean_setup()
    kwargs["lab_weights"] = {"automation-science-pack": 1.0, "logistic-science-pack": 1.0}
    assert "lab_weights" not in _run(variants, flows, **kwargs)


# ---------------------------------------------------------------------------
# Orphan whitelist (check 10)
# ---------------------------------------------------------------------------

def test_orphan_whitelist_fires_on_unexpected():
    variants, flows, kwargs = _clean_setup()
    out = _run(variants, flows, orphan_slacks={"weird-orphan": _FakeVar(1.0)}, **kwargs)
    assert "orphan_whitelist" in out and "weird-orphan" in out["orphan_whitelist"][0][1]


def test_orphan_whitelist_silent_for_expected():
    variants, flows, kwargs = _clean_setup()
    expected = next(iter(opt.EXPECTED_ORPHAN_INPUTS))
    out = _run(variants, flows, orphan_slacks={expected: _FakeVar(1.0)}, **kwargs)
    assert "orphan_whitelist" not in out


# ---------------------------------------------------------------------------
# Shadow price sign (check 11)
# ---------------------------------------------------------------------------

def test_shadow_price_sign_fires_on_nonpositive_target_dual():
    variants, flows, kwargs = _clean_setup()
    kwargs["epsilon_targets"] = True
    out = _run(variants, flows, constraints={opt.RESEARCH_GOOD: _FakeConstraint(-1.0)},
               **kwargs)
    assert "shadow_price_sign" in out and out["shadow_price_sign"][0][0] == "FAIL"


def test_shadow_price_sign_silent_without_epsilon():
    # At ε=0 zero-/degenerate-dual goods are expected; the check must not run.
    variants, flows, kwargs = _clean_setup()
    kwargs["epsilon_targets"] = False
    out = _run(variants, flows, constraints={opt.RESEARCH_GOOD: _FakeConstraint(-1.0)},
               **kwargs)
    assert "shadow_price_sign" not in out


def test_shadow_price_sign_silent_when_target_positive():
    variants, flows, kwargs = _clean_setup()
    kwargs["epsilon_targets"] = True
    out = _run(variants, flows, constraints={opt.RESEARCH_GOOD: _FakeConstraint(57.8)},
               **kwargs)
    assert "shadow_price_sign" not in out


def test_shadow_price_sign_ignores_balanced_negative_dual():
    # Regression: a BALANCED intermediate (net=0 equality) may legitimately carry a
    # large negative dual (joint-production byproduct credit, e.g. brain-cartridge-04
    # ≈ -61700 at hmpb L7-L9).  It is NOT a production target, so it must NOT fire.
    variants, flows, kwargs = _clean_setup()
    kwargs["epsilon_targets"] = True
    out = _run(variants, flows,
               constraints={opt.RESEARCH_GOOD: _FakeConstraint(57.8),
                            "brain-cartridge-04": _FakeConstraint(-61700.0)},
               **kwargs)
    assert "shadow_price_sign" not in out


# ---------------------------------------------------------------------------
# Lab construction flow (check 12) — threshold is ε-aware
# ---------------------------------------------------------------------------

def test_lab_construction_flow_warns_on_real_flow_no_eps():
    variants, flows, kwargs = _clean_setup()
    variants.append(_mk("lab|assembling-machine-1", inputs={"iron": 1.0},
                        outputs={"lab": 1.0}, recipe_name="lab",
                        crafter_name="assembling-machine-1"))
    flows["lab|assembling-machine-1"] = 0.5     # well above 1e-4
    out = _run(variants, flows, **kwargs)
    assert "lab_construction_flow" in out


def test_lab_construction_flow_silent_for_eps_cascade():
    # Under ε the lab building item is pinned at ε → its construction recipe runs at
    # ε-rate (≤ a few ×1e-4).  The 0.05 ε-mode threshold must keep this silent.
    variants, flows, kwargs = _clean_setup()
    kwargs["epsilon_targets"] = True
    variants.append(_mk("lab|assembling-machine-1", inputs={"iron": 1.0},
                        outputs={"lab": 1.0}, recipe_name="lab",
                        crafter_name="assembling-machine-1"))
    flows["lab|assembling-machine-1"] = 0.003
    out = _run(variants, flows, **kwargs)
    assert "lab_construction_flow" not in out


def test_lab_construction_flow_warns_under_eps_above_threshold():
    variants, flows, kwargs = _clean_setup()
    kwargs["epsilon_targets"] = True
    variants.append(_mk("lab|assembling-machine-1", inputs={"iron": 1.0},
                        outputs={"lab": 1.0}, recipe_name="lab",
                        crafter_name="assembling-machine-1"))
    flows["lab|assembling-machine-1"] = 0.5     # research-scale → real leak
    out = _run(variants, flows, **kwargs)
    assert "lab_construction_flow" in out


def test_lab_construction_flow_silent_for_frontier_operation_variants():
    # P5 frontier-mode lab OPERATION variants (recipe_name=None: lab|science,
    # lab|f{i}t{T}) carry research-scale flow legitimately and must NOT be
    # mistaken for lab-item construction recipes.
    variants, flows, kwargs = _clean_setup()
    variants.append(_mk("lab|science", inputs={"sci": 1.0},
                        outputs={"_lab_science": 1.0}))
    variants.append(_mk("lab|f0t1", inputs={"_lab_science": 0.5, "brain-cartridge-01": 0.1},
                        outputs={opt.RESEARCH_GOOD: 1.0}))
    flows["lab|science"] = 1000.0
    flows["lab|f0t1"] = 10000.0
    out = _run(variants, flows, **kwargs)
    assert "lab_construction_flow" not in out


# ---------------------------------------------------------------------------
# Integration: the coverage ledger excludes tier-filtered crafters
# ---------------------------------------------------------------------------

def _electric_crafter(name, speed):
    return {
        "name": name, "factorioType": "assembling-machine",
        "width": 3, "height": 3, "baseCraftingSpeed": speed, "moduleSlots": 0,
        "basePower": 0.375, "energy": {"type": "Electric", "fuels": ["electricity"]},
        "baseEffect": {"speed": 0, "productivity": 0, "consumption": 0},
        "allowedEffects": ["productivity", "speed"], "usesBeaconEffects": False,
        "isAccessible": True,
    }


def test_tier_filtered_crafter_absent_from_ledger_and_uncovered_is_clean():
    """RECIPES_HIGHEST_TIER_ONLY drops assembler-mk01 in favour of mk03.  mk01 is
    accessible and recipe-referenced yet legitimately variant-less — the ledger must
    NOT mark it eligible, so the coverage invariants stay silent (the old re-derive
    check false-FAILed here)."""
    saved = opt.RECIPES_HIGHEST_TIER_ONLY
    opt.RECIPES_HIGHEST_TIER_ONLY = True
    try:
        crafters = {
            "assembler-mk01": _electric_crafter("assembler-mk01", 1.0),
            "assembler-mk03": _electric_crafter("assembler-mk03", 2.0),
        }
        recipe = {
            "name": "widget", "time": 1.0,
            "ingredients": [{"goods": "iron", "goodsType": "Item", "amount": 1}],
            "products": [{"goods": "widget", "goodsType": "Item",
                          "amount": 1, "productivityAmount": 1}],
            "crafters": ["assembler-mk01", "assembler-mk03"],
            "allowedEffects": ["productivity", "speed"], "isAccessible": True,
        }
        goods_dict = {"iron": {"name": "iron"}, "widget": {"name": "widget"},
                      "electricity": {"name": "electricity"}}
        ledger = opt._new_coverage_ledger()
        out, n_base, n_prod, n_skipped = opt._generate_recipe_variants(
            [recipe], crafters, modules_dict={}, regular_beacons={}, diet_beacons={},
            speed_mod=None, specials={}, mining_names=set(), tech_prod={},
            goods_dict=goods_dict, fuel_groups={},
            accessible_recipes={"widget"},
            accessible_crafters={"assembler-mk01", "assembler-mk03"},
            turd_module_effects={}, ledger=ledger)

        # mk03 (top tier) emitted; mk01 (filtered) is neither eligible nor emitted.
        assert "assembler-mk03" in ledger["crafter_emitted"]
        assert "assembler-mk01" not in ledger["crafter_eligible"]
        assert "assembler-mk01" not in ledger["crafter_emitted"]
        assert "widget" in ledger["recipe_emitted"]
        assert any(v.crafter_name == "assembler-mk03" for v in out)

        # The coverage invariants see no gap (no false FAIL for the filtered mk01).
        findings = opt._check_invariants(
            {v.var_id: _FakeVar(0.0) for v in out}, {}, out, {},
            coverage_ledger=ledger, production_targets={}, objective=1.0)
        codes = {c for _, c, _ in findings}
        assert "recipe_coverage" not in codes
        assert "crafter_coverage" not in codes
    finally:
        opt.RECIPES_HIGHEST_TIER_ONLY = saved


def test_dead_zero_speed_crafter_not_marked_eligible():
    """A baseCraftingSpeed<=0 crafter (microwave-receiver-style infrastructure) can
    never yield a variant; it must not be counted eligible, so emitting nothing for
    it is not a coverage FAIL."""
    crafters = {"dead-crafter": _electric_crafter("dead-crafter", 0.0)}
    recipe = {
        "name": "widget", "time": 1.0,
        "ingredients": [{"goods": "iron", "goodsType": "Item", "amount": 1}],
        "products": [{"goods": "widget", "goodsType": "Item",
                      "amount": 1, "productivityAmount": 1}],
        "crafters": ["dead-crafter"],
        "allowedEffects": [], "isAccessible": True,
    }
    goods_dict = {"iron": {"name": "iron"}, "widget": {"name": "widget"},
                  "electricity": {"name": "electricity"}}
    ledger = opt._new_coverage_ledger()
    opt._generate_recipe_variants(
        [recipe], crafters, modules_dict={}, regular_beacons={}, diet_beacons={},
        speed_mod=None, specials={}, mining_names=set(), tech_prod={},
        goods_dict=goods_dict, fuel_groups={},
        accessible_recipes={"widget"}, accessible_crafters={"dead-crafter"},
        turd_module_effects={}, ledger=ledger)
    assert "dead-crafter" not in ledger["crafter_eligible"]
    findings = opt._check_invariants({}, {}, [], {}, coverage_ledger=ledger,
                                     production_targets={}, objective=1.0)
    assert "crafter_coverage" not in {c for _, c, _ in findings}
