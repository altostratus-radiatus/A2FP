"""Unit tests for `apply_turd_selections` — the function that converts a
{master_tech: sub_tech} selection dict into (new_accessible_recipes,
new_accessible_crafters, per-crafter module-effect bonuses).
"""
import pyano_optimizer as opt


def _crafter_table(*entries):
    """Build crafters_dict from (name, speed, slots) tuples."""
    out = {}
    for name, speed, slots in entries:
        out[name] = {"name": name, "baseCraftingSpeed": speed, "moduleSlots": slots}
    return out


def test_empty_selections_is_noop(turd_def_simple):
    """No selections → original sets returned unchanged, no module bonuses."""
    ar = {"old-fertiliser"}
    ac = {"biofactory-mk01"}
    ar2, ac2, tme = opt.apply_turd_selections(turd_def_simple, {}, ar, ac, {})
    assert ar2 == ar
    assert ac2 == ac
    assert tme == {}


def test_unlock_recipe_adds_to_accessible(turd_def_simple):
    """unlock-recipe effects add to accessible_recipes."""
    ar, ac, _ = opt.apply_turd_selections(
        turd_def_simple, {"biofactory-upgrade": "compusun"},
        set(), set(), {"biofactory-mk01": {"name": "biofactory-mk01"}}
    )
    assert "compusun-recipe" in ar


def test_recipe_replacement_swaps_old_for_new(turd_def_simple):
    """recipe-replacement drops `old` and adds `new`."""
    ar, _, _ = opt.apply_turd_selections(
        turd_def_simple, {"biofactory-upgrade": "compusun"},
        {"old-fertiliser"}, set(),
        {"biofactory-mk01": {"name": "biofactory-mk01"}}
    )
    assert "old-fertiliser" not in ar
    assert "new-fertiliser" in ar


def test_machine_replacement_swaps_old_for_new(turd_def_simple):
    """machine-replacement drops `old` from and adds `new` to accessible_crafters."""
    _, ac, _ = opt.apply_turd_selections(
        turd_def_simple, {"biofactory-upgrade": "compusun"},
        set(), {"biofactory-mk01"},
        {"biofactory-mk01": {"name": "biofactory-mk01"}}
    )
    assert "biofactory-mk01" not in ac
    assert "biofactory-mk01-compusun" in ac


def test_module_effects_per_building_flat(turd_def_simple):
    """No farm scaling (mk1_speed=1 OR speed=0 OR no module_category) → flat per-building."""
    crafters = {"biofactory-mk01": {"name": "biofactory-mk01",
                                    "baseCraftingSpeed": 1.0, "moduleSlots": 2}}
    _, _, tme = opt.apply_turd_selections(
        turd_def_simple, {"biofactory-upgrade": "compusun"},
        set(), set(), crafters)
    # compusun module-effects: prod=0.1, cons=0.5, speed=0 → no farm scaling
    assert tme["biofactory-mk01"] == (0.0, 0.1, 0.5)


def test_module_effects_farm_scaling_per_tier(turd_def_farm):
    """Farm building (mk1_speed != 1) + module_category set + speed != 0
    → speed scales as (i * moduleSlots + 1) * speed per tier.
    """
    crafters = _crafter_table(
        ("auog-paddock-mk01", 0.4, 4),
        ("auog-paddock-mk02", 0.46, 6),
    )
    _, _, tme = opt.apply_turd_selections(
        turd_def_farm, {"auog-upgrade": "fast"},
        set(), set(), crafters)
    # tier 1: (1*4+1)*0.2 = 1.0
    # tier 2: (2*6+1)*0.2 = 2.6
    assert tme["auog-paddock-mk01"] == (1.0, 0.1, 0.0)
    assert tme["auog-paddock-mk02"] == (pytest_approx_eq(2.6), 0.1, 0.0)


def test_module_effects_speed_zero_skips_farm_scaling(turd_def_farm):
    """speed=0 in the effect → farm scaling not applied regardless of category."""
    td = {"x": {"affected_entities": ["paddock-mk01"], "module_category": "auog",
                "sub_techs": {"f": {"effects": [{"type": "module-effects",
                                                  "productivity": 0.1}]}}}}
    crafters = _crafter_table(("paddock-mk01", 0.4, 4))
    _, _, tme = opt.apply_turd_selections(td, {"x": "f"}, set(), set(), crafters)
    # speed=0 so farm scaling bypassed; prod is flat per-building
    assert tme["paddock-mk01"] == (0.0, 0.1, 0.0)


def test_unknown_subtech_skipped_silently(turd_def_simple):
    """Selecting a sub_tech name not in turd_defs is a no-op."""
    ar, ac, tme = opt.apply_turd_selections(
        turd_def_simple, {"biofactory-upgrade": "no-such-subtech"},
        {"x"}, {"y"}, {})
    assert ar == {"x"} and ac == {"y"} and tme == {}


def test_unknown_master_tech_skipped_silently(turd_def_simple):
    """Selecting a master_tech not in turd_defs is a no-op."""
    ar, ac, tme = opt.apply_turd_selections(
        turd_def_simple, {"nonexistent-upgrade": "whatever"},
        {"x"}, {"y"}, {})
    assert ar == {"x"} and ac == {"y"} and tme == {}


def test_multiple_selections_accumulate(turd_def_simple, turd_def_farm):
    """Two TURD selections both apply; their effects don't interfere."""
    td = {**turd_def_simple, **turd_def_farm}
    crafters = _crafter_table(
        ("biofactory-mk01", 1.0, 2),
        ("auog-paddock-mk01", 0.4, 4),
        ("auog-paddock-mk02", 0.46, 6),
    )
    ar, ac, tme = opt.apply_turd_selections(
        td, {"biofactory-upgrade": "compusun", "auog-upgrade": "fast"},
        {"old-fertiliser"}, {"biofactory-mk01"}, crafters)
    assert "compusun-recipe" in ar
    assert "new-fertiliser" in ar
    assert "biofactory-mk01-compusun" in ac
    assert tme["biofactory-mk01"] == (0.0, 0.1, 0.5)
    assert tme["auog-paddock-mk01"][0] == 1.0


def _td_also_unlocked():
    return {"x": {"affected_entities": [], "module_category": None,
                  "sub_techs": {"chosen": {"effects": [
                      {"type": "unlock-recipe", "recipe": "tech-recipe",
                       "also_unlocked_by_techs": True},
                  ]}}}}


def test_also_unlocked_by_techs_turd_adds_when_tech_absent():
    """TURD is an independent unlock path: it can add a recipe tagged
    also_unlocked_by_techs even when the tech hasn't been reached at the current
    milestone (recipe not in base accessible set)."""
    ar, _, _ = opt.apply_turd_selections(_td_also_unlocked(), {"x": "chosen"}, set(), set(), {})
    assert "tech-recipe" in ar


def test_also_unlocked_by_techs_stays_when_turd_not_selected_and_tech_present():
    """Recipe tagged also_unlocked_by_techs stays accessible when the TURD is
    not selected but the tech has been reached (recipe already in base set)."""
    ar, _, _ = opt.apply_turd_selections(_td_also_unlocked(), {}, {"tech-recipe"}, set(), {})
    assert "tech-recipe" in ar


def test_also_unlocked_by_techs_absent_when_both_absent():
    """Recipe tagged also_unlocked_by_techs is inaccessible when neither the
    TURD is selected nor the tech has been reached."""
    ar, _, _ = opt.apply_turd_selections(_td_also_unlocked(), {}, set(), set(), {})
    assert "tech-recipe" not in ar


# Helper to compare floats with tolerance
def pytest_approx_eq(value, tol=1e-9):
    import pytest as _pt
    return _pt.approx(value, abs=tol)
