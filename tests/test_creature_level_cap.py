"""Unit tests for the animal/plant (PyAlienLife creature) module level cap.

Covers the two irregular tier encodings (`-mkNN` and zipir's bare digit), the
sap family-normalisation, the allow-list semantics (only listed families capped),
and the starvation guard in `_apply_creature_level_cap`.
"""
import pytest
import pyano_optimizer as opt


# ---------------------------------------------------------------------------
# _module_tier — level parsing from the module name
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,tier", [
    ("dhilmos",                 1),   # base creature, no suffix
    ("dhilmos-mk02",            2),
    ("skimmer-module-mk03",     3),   # functional add-on module
    ("hatchery-module-mk02",    2),
    ("cadaveric-arum-mk04-a",   4),   # -mkNN with a trailing letter
    ("sap-tree-mk02",           2),
    ("cover-module",            1),   # untiered functional module
    ("double-intake-module",    1),
    ("zipir1",                  1),   # zipir: BARE trailing digit, not -mkNN
    ("zipir2",                  2),
    ("zipir3",                  3),
    ("zipir4",                  4),
])
def test_module_tier(name, tier):
    assert opt._module_tier(name) == tier


# ---------------------------------------------------------------------------
# _creature_family — category → family normalisation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("category,family", [
    ("dhilmos",  "dhilmos"),
    ("guar",     "guar"),
    ("sap-mk01", "sap"),    # sap is split across sap-mk01..sap-mk04
    ("sap-mk04", "sap"),
    ("zipir",    "zipir"),
    ("speed",    "speed"),  # regular module category, unchanged
])
def test_creature_family(category, family):
    assert opt._creature_family(category) == family


# ---------------------------------------------------------------------------
# _apply_creature_level_cap — the filter
# ---------------------------------------------------------------------------

def _mods(*specs):
    """Build a name->module dict from (name, category) pairs."""
    return {n: {"name": n, "category": c} for n, c in specs}


def test_cap_drops_high_tier_creature_modules():
    mods = _mods(
        ("dhilmos",            "dhilmos"),
        ("dhilmos-mk02",       "dhilmos"),
        ("dhilmos-mk03",       "dhilmos"),
        ("dhilmos-mk04",       "dhilmos"),
        ("skimmer-module-mk03", "dhilmos"),
    )
    out = opt._apply_creature_level_cap(mods)            # default cap = 2
    assert set(out) == {"dhilmos", "dhilmos-mk02"}


def test_cap_handles_zipir_bare_digit():
    mods = _mods(("zipir1", "zipir"), ("zipir2", "zipir"),
                 ("zipir3", "zipir"), ("zipir4", "zipir"))
    out = opt._apply_creature_level_cap(mods)
    assert set(out) == {"zipir1", "zipir2"}             # mk03/mk04 equivalents dropped


def test_cap_normalises_split_sap_categories():
    mods = _mods(("sap-tree",      "sap-mk01"), ("sap-tree-mk02", "sap-mk02"),
                 ("sap-tree-mk03", "sap-mk03"), ("sap-tree-mk04", "sap-mk04"))
    out = opt._apply_creature_level_cap(mods)
    assert set(out) == {"sap-tree", "sap-tree-mk02"}


def test_regular_and_untiered_modules_never_capped():
    mods = _mods(
        ("productivity-module-3", "productivity"),   # regular — exempt
        ("py-sawblade-module-mk04", "sawblade"),     # sawblade — exempt
        ("neural-fusion-module", "creature-chamber"),# untiered special — not in allow-list
        ("anti-lope", "antelope"),                   # untiered creature — not in allow-list
    )
    out = opt._apply_creature_level_cap(mods)
    assert set(out) == set(mods)                       # nothing dropped


def test_per_creature_override(monkeypatch):
    monkeypatch.setitem(opt.MAX_CREATURE_LEVEL, "dhilmos", 4)
    mods = _mods(("dhilmos", "dhilmos"), ("dhilmos-mk03", "dhilmos"),
                 ("dhilmos-mk04", "dhilmos"))
    out = opt._apply_creature_level_cap(mods)
    assert set(out) == set(mods)                       # override lets all tiers through


def test_starvation_guard_raises(monkeypatch):
    # Cap below the lowest available tier removes every module for the family.
    monkeypatch.setitem(opt.MAX_CREATURE_LEVEL, "zipir", 0)
    mods = _mods(("zipir1", "zipir"), ("zipir2", "zipir"))
    with pytest.raises(ValueError, match="zipir"):
        opt._apply_creature_level_cap(mods)


# ---------------------------------------------------------------------------
# _cap_orphaned_recipes — recipes made unbuildable by the cap (sap-mk03/mk04)
# ---------------------------------------------------------------------------

def test_orphans_tier_gated_recipe():
    # sap-mk03 recipe needs a sap-mk03/mk04 module; at cap=2 only sap-mk01/mk02 survive,
    # and its only crafter is creature-restricted -> orphaned.
    recipes = {
        "sap-mk02": {"name": "sap-mk02", "allowedModuleCategories": ["sap-mk02", "sap-mk03", "sap-mk04"],
                     "crafters": ["sap-extractor-mk04"]},
        "sap-mk03": {"name": "sap-mk03", "allowedModuleCategories": ["sap-mk03", "sap-mk04"],
                     "crafters": ["sap-extractor-mk04"]},
    }
    crafters = {"sap-extractor-mk04": {"name": "sap-extractor-mk04",
                                       "allowedModuleCategories": ["sap-mk01", "sap-mk02", "sap-mk03", "sap-mk04"]}}
    modules = _mods(("sap-tree", "sap-mk01"), ("sap-tree-mk02", "sap-mk02"))  # mk03/04 capped away
    orphaned = opt._cap_orphaned_recipes(recipes, set(recipes), set(crafters), crafters, modules)
    assert orphaned == {"sap-mk03"}            # sap-mk02 survives (sap-mk02 module present)


def test_normal_recipe_never_orphaned():
    # A recipe allowing a standard module category is never orphaned (those modules survive).
    recipes = {"iron-plate": {"name": "iron-plate", "allowedModuleCategories": ["productivity", "speed"],
                              "crafters": ["assembler"]}}
    crafters = {"assembler": {"name": "assembler",
                              "allowedModuleCategories": ["productivity", "speed", "efficiency"]}}
    modules = _mods(("dhilmos", "dhilmos"))    # no standard modules present at all
    orphaned = opt._cap_orphaned_recipes(recipes, set(recipes), set(crafters), crafters, modules)
    assert orphaned == set()


def test_recipe_with_normal_crafter_not_orphaned():
    # Even if a recipe's creature modules are all capped, a non-creature crafter can still
    # run it module-less -> not orphaned.
    recipes = {"r": {"name": "r", "allowedModuleCategories": ["sap-mk03"], "crafters": ["normal-asm"]}}
    crafters = {"normal-asm": {"name": "normal-asm",
                               "allowedModuleCategories": ["productivity", "speed", "efficiency"]}}
    modules = _mods(("sap-tree", "sap-mk01"))
    orphaned = opt._cap_orphaned_recipes(recipes, set(recipes), set(crafters), crafters, modules)
    assert orphaned == set()
