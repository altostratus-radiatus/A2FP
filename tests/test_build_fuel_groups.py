"""Unit tests for `_build_fuel_groups` — clusters crafters by their valid-fuel
set into artificial `_fuel_group_N` goods.  Must exclude inaccessible crafters
(otherwise spawns orphan fuel groups with no LP consumer).
"""
import pyano_optimizer as opt


def _craft(name, etype, fuels, base_power=0.5, fuel_limit=0.0, max_temp=None, effectivity=1.0):
    return {
        "name": name,
        "basePower": base_power,
        "energy": {"type": etype, "fuels": fuels,
                   "fuelConsumptionLimit": fuel_limit,
                   "workingTempMax": max_temp,
                   "effectivity": effectivity},
    }


def test_same_fuel_set_shares_group(goods_dict):
    """Two SolidFuel crafters with the same fuel set get the SAME fuel_group_N."""
    crafters = {
        "a": _craft("a", "SolidFuel", ["coal", "wood"]),
        "b": _craft("b", "SolidFuel", ["coal", "wood"]),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict, accessible_crafters={"a", "b"})
    assert len(fg) == 1
    assert fg[next(iter(fg))].startswith("_fuel_group_")


def test_different_fuel_sets_get_different_groups(goods_dict):
    """Different valid-fuel sets get distinct groups."""
    crafters = {
        "a": _craft("a", "SolidFuel", ["coal", "wood"]),
        "b": _craft("b", "SolidFuel", ["coal"]),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict, accessible_crafters={"a", "b"})
    assert len(fg) == 2


def test_inaccessible_crafter_no_group_created(goods_dict):
    """Inaccessible crafter doesn't create a fuel group → no orphan _fuel_group_*."""
    crafters = {
        "accessible-burner": _craft("accessible-burner", "SolidFuel", ["coal"]),
        "locked-burner":     _craft("locked-burner",     "SolidFuel", ["wood", "petroleum"]),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict,
                                 accessible_crafters={"accessible-burner"})
    assert len(fg) == 1   # only one group, for the accessible crafter


def test_accessible_crafters_none_includes_everything(goods_dict):
    """When accessible_crafters=None, every crafter contributes a group (legacy)."""
    crafters = {
        "a": _craft("a", "SolidFuel", ["coal"]),
        "b": _craft("b", "SolidFuel", ["wood"]),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict, accessible_crafters=None)
    assert len(fg) == 2


def test_electric_crafter_skipped(goods_dict):
    """Electric/Heat crafters have no fuel group."""
    crafters = {
        "elec": {"name": "elec", "energy": {"type": "Electric", "fuels": ["electricity"]}},
        "heat": {"name": "heat", "energy": {"type": "Heat",  "fuels": []}, "basePower": 0.1},
    }
    fg = opt._build_fuel_groups(crafters, goods_dict, accessible_crafters={"elec", "heat"})
    assert fg == {}


def test_fluidheat_reactor_classified_as_reactor(goods_dict):
    """FluidHeat with fuelConsumptionLimit=0 + basePower>0 → reactor group."""
    crafters = {
        "reactor": _craft("reactor", "FluidHeat", ["uf6@500", "uf6@1000"],
                          base_power=10.0, fuel_limit=0.0, max_temp=1000),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict, accessible_crafters={"reactor"})
    assert len(fg) == 1
    assert any(k[0] == "FluidHeat-reactor" for k in fg.keys())


def test_fluidheat_generator_classified_as_generator(goods_dict):
    """FluidHeat with fuelConsumptionLimit>0 → generator group (effectivity in key)."""
    crafters = {
        "gen": _craft("gen", "FluidHeat", ["uf6@500"],
                      fuel_limit=5.0, max_temp=500, effectivity=0.8),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict, accessible_crafters={"gen"})
    assert len(fg) == 1
    key = next(iter(fg.keys()))
    assert key[0] == "FluidHeat-generator"
    assert key[1] == 0.8   # effectivity preserved in key


def test_reactor_max_temp_filter(goods_dict):
    """FluidHeat reactor filters fuels by workingTempMax."""
    crafters = {
        # max_temp=600 → uf6@500 valid, uf6@1000 filtered, puo2@5000 filtered
        "low_reactor":  _craft("low_reactor", "FluidHeat",
                                ["uf6@500", "uf6@1000", "puo2@5000"],
                                base_power=10.0, max_temp=600),
        # max_temp=5000 → all three valid
        "high_reactor": _craft("high_reactor", "FluidHeat",
                                ["uf6@500", "uf6@1000", "puo2@5000"],
                                base_power=20.0, max_temp=5000),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict,
                                 accessible_crafters={"low_reactor", "high_reactor"})
    assert len(fg) == 2  # two reactors with different valid fuel sets get different groups


def test_solid_fuel_filters_non_burnable(goods_dict):
    """Items in `fuels` list without positive fuelValue are filtered out."""
    crafters = {
        # iron-plate has no fuelValue → filtered out, leaving only coal
        "smelter": _craft("smelter", "SolidFuel", ["coal", "iron-plate"]),
    }
    fg = opt._build_fuel_groups(crafters, goods_dict, accessible_crafters={"smelter"})
    assert len(fg) == 1
    key = next(iter(fg.keys()))
    valid_set = key[1]
    assert "coal" in valid_set and "iron-plate" not in valid_set
