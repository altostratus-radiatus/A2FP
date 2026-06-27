"""Unit tests for `_compute_turd_diff` — returns (affected_recipes,
affected_crafters) sets for the variant-patcher used by the search loop.
"""
import pyano_optimizer as opt


def test_empty_selections_no_diff(turd_def_simple):
    """No selections → empty diff sets."""
    ar, ac = opt._compute_turd_diff(turd_def_simple, {})
    assert ar == set()
    assert ac == set()


def test_module_effects_only_includes_affected_entities(turd_def_farm):
    """A pure module-effects sub_tech adds only affected_entities to crafters,
    no recipes."""
    ar, ac = opt._compute_turd_diff(turd_def_farm, {"auog-upgrade": "fast"})
    assert ar == set()
    assert ac == {"auog-paddock-mk01", "auog-paddock-mk02"}


def test_unlock_recipe_added(turd_def_simple):
    """unlock-recipe contributes to affected_recipes."""
    ar, ac = opt._compute_turd_diff(turd_def_simple, {"biofactory-upgrade": "compusun"})
    assert "compusun-recipe" in ar


def test_recipe_replacement_old_and_new_both_added(turd_def_simple):
    """recipe-replacement: both `old` and `new` recipes are affected (LP must
    regenerate variants for both — drop the old, add the new)."""
    ar, _ = opt._compute_turd_diff(turd_def_simple, {"biofactory-upgrade": "compusun"})
    assert "old-fertiliser" in ar
    assert "new-fertiliser" in ar


def test_machine_replacement_old_and_new_both_added(turd_def_simple):
    """machine-replacement: both `old` and `new` crafters affected."""
    _, ac = opt._compute_turd_diff(turd_def_simple, {"biofactory-upgrade": "compusun"})
    assert "biofactory-mk01" in ac
    assert "biofactory-mk01-compusun" in ac


def test_affected_entities_always_in_crafters(turd_def_simple):
    """Every TURD's affected_entities show up in the crafter diff (so the
    variant patcher knows to regenerate them when module-effects change)."""
    _, ac = opt._compute_turd_diff(turd_def_simple, {"biofactory-upgrade": "compusun"})
    assert "biofactory-mk01" in ac  # from affected_entities + machine-replacement


def test_unknown_subtech_no_diff(turd_def_simple):
    """Selecting a sub_tech not present in defs → no contribution."""
    ar, ac = opt._compute_turd_diff(turd_def_simple, {"biofactory-upgrade": "no-such"})
    assert ar == set() and ac == set()


def test_unknown_master_tech_no_diff(turd_def_simple):
    ar, ac = opt._compute_turd_diff(turd_def_simple, {"missing-upgrade": "x"})
    assert ar == set() and ac == set()


def test_none_subtech_no_diff(turd_def_simple):
    """Selecting `None` (NOT_SELECTED) for a TURD → no contribution."""
    ar, ac = opt._compute_turd_diff(turd_def_simple, {"biofactory-upgrade": None})
    assert ar == set() and ac == set()
