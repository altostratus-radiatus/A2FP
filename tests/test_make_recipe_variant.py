"""Unit tests for `make_recipe_variant` — the core variant builder.

Covers: base variant (no modules), productivity modules, electric energy
consumption with module/turd bonuses, SolidFuel with efficiency modules,
TURD productivity/consumption bonuses, and the 20%-energy floor clamp.
"""
import pytest
import pyano_optimizer as opt


PROD_MODULE_3 = {
    "name": "productivity-module-3",
    "category": "productivity",
    "baseSpeed": -0.05,
    "baseProductivity": 0.10,
    "baseConsumption": 0.80,
}

EFF_MODULE_3 = {
    "name": "efficiency-module-3",
    "category": "efficiency",
    "baseSpeed": 0,
    "baseProductivity": 0,
    "baseConsumption": -0.5,
}


# ---------------------------------------------------------------------------
# Base variants (no modules, no beacons)
# ---------------------------------------------------------------------------

def test_base_variant_electric(electric_assembler, iron_plate_recipe, goods_dict):
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, None, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict)
    assert v is not None
    # et = recipe.time / baseCraftingSpeed = 3.2 / 1.25 = 2.56
    assert v.et == pytest.approx(2.56)
    # 1 unit output per run (no prod bonus)
    assert v.outputs["iron-plate"] == 1.0
    # Electric input = et * basePower * (1 + 0 + 0 + 0) = 2.56 * 0.375
    assert v.inputs["electricity"] == pytest.approx(2.56 * 0.375)


def test_base_variant_solid_fuel(smelter, iron_plate_recipe, goods_dict):
    """SolidFuel crafter consumes from a fuel-group."""
    recipe = dict(iron_plate_recipe, crafters=["smelter-mk04"], time=3.2)
    fuel_groups = opt._build_fuel_groups({"smelter-mk04": smelter}, goods_dict,
                                         accessible_crafters={"smelter-mk04"})
    v = opt.make_recipe_variant(recipe, smelter, None, 0,
                                 {}, None, set(), False, {},
                                 goods_dict=goods_dict,
                                 fuel_groups=fuel_groups,
                                 eff_mod=EFF_MODULE_3)
    assert v is not None
    # et = 3.2 / 4.0 = 0.8 s
    assert v.et == pytest.approx(0.8)
    # SolidFuel: consumes 1 fuel-group entry, not 'electricity'
    assert "electricity" not in v.inputs
    fg_name = next(iter(fuel_groups.values()))
    assert fg_name in v.inputs


# ---------------------------------------------------------------------------
# Productivity module variants
# ---------------------------------------------------------------------------

def test_prod_module_boosts_output(electric_assembler, iron_plate_recipe, goods_dict):
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, PROD_MODULE_3, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict)
    # 4 slots × prod=0.10 = 1.40 multiplier
    assert v.outputs["iron-plate"] == pytest.approx(1.40)
    # Speed: 4 slots × -0.05 = -0.20, so eff speed factor = 1 - 0.20 = 0.80
    # et = 3.2 / (1.25 * 0.80) = 3.2
    assert v.et == pytest.approx(3.2)


def test_prod_module_increases_power(electric_assembler, iron_plate_recipe, goods_dict):
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, PROD_MODULE_3, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict)
    # 4 slots × cons=0.80 = +3.20 consumption multiplier → factor 4.20
    expected = v.et * 0.375 * (1 + 4 * 0.80)
    assert v.inputs["electricity"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# TURD bonuses
# ---------------------------------------------------------------------------

def test_turd_productivity_bonus_adds_to_output(electric_assembler, iron_plate_recipe, goods_dict):
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, None, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict,
                                 turd_bonus=(0.0, 0.35, 0.0))
    # No prod module, just TURD prod=0.35 → output = 1 + 0.35 = 1.35
    assert v.outputs["iron-plate"] == pytest.approx(1.35)


def test_turd_consumption_bonus_multiplies_power(electric_assembler, iron_plate_recipe, goods_dict):
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, None, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict,
                                 turd_bonus=(0.0, 0.0, 3.0))
    # +300% consumption → multiplier = 1 + 3.0 = 4
    expected = v.et * 0.375 * 4.0
    assert v.inputs["electricity"] == pytest.approx(expected)


def test_turd_speed_bonus_shortens_et(electric_assembler, iron_plate_recipe, goods_dict):
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, None, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict,
                                 turd_bonus=(0.5, 0.0, 0.0))  # +50% speed
    # et = 3.2 / (1.25 * (1 + 0.5)) = 3.2 / 1.875
    assert v.et == pytest.approx(3.2 / 1.875)


def test_energy_floor_clamps_at_20pct(electric_assembler, iron_plate_recipe, goods_dict):
    """A massive negative consumption bonus should clamp at 20% of base."""
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, None, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict,
                                 turd_bonus=(0.0, 0.0, -5.0))  # -500% would go to -400%
    # max(0.2, 1 - 5) = 0.2 → power = et * basePower * 0.2
    expected = v.et * 0.375 * 0.2
    assert v.inputs["electricity"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Tagging / identity
# ---------------------------------------------------------------------------

def test_variant_tags_recipe_and_crafter_names(electric_assembler, iron_plate_recipe, goods_dict):
    """recipe_name and crafter_name attributes are set so the variant patcher
    can drop affected variants by name."""
    recipe = dict(iron_plate_recipe, crafters=["assembler-mk03"])
    v = opt.make_recipe_variant(recipe, electric_assembler, None, 0,
                                 {}, None, {"electricity"}, False, {},
                                 goods_dict=goods_dict)
    assert v.recipe_name == "iron-plate"
    assert v.crafter_name == "assembler-mk03"


def test_zero_base_speed_returns_none(iron_plate_recipe, goods_dict):
    """A crafter with baseCraftingSpeed=0 (microwave-receiver style) returns no variant."""
    broken = {"name": "x", "baseCraftingSpeed": 0, "moduleSlots": 0,
              "basePower": 0, "energy": {"type": "Electric", "fuels": []},
              "baseEffect": {}, "width": 1, "height": 1}
    v = opt.make_recipe_variant(iron_plate_recipe, broken, None, 0,
                                 {}, None, set(), False, {},
                                 goods_dict=goods_dict)
    assert v is None
