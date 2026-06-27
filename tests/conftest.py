"""Pytest fixtures for the pyano_optimizer test suite.

These fixtures build minimal synthetic Factorio data so we can test helper
functions in isolation without loading the full 200MB factorio_data.json.
"""
import os
import sys
import pytest

# Make `pyano_optimizer` importable from tests/ subdir.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pyano_optimizer as _opt


@pytest.fixture(autouse=True)
def reset_science_globals():
    """Reset SCIENCE_MILESTONE / SCIENCE_TARGET to None around every test.

    _apply_science_level(0) runs at module import time and sets SCIENCE_TARGET
    to ['automation-science-pack'], which filters most synthetic test techs.
    Setting both to None activates the "include everything" branch so unit
    tests can pass arbitrary ingredient names without being silently dropped.
    """
    saved_milestone = _opt.SCIENCE_MILESTONE
    saved_target    = _opt.SCIENCE_TARGET
    _opt.SCIENCE_MILESTONE = None
    _opt.SCIENCE_TARGET    = None
    yield
    _opt.SCIENCE_MILESTONE = saved_milestone
    _opt.SCIENCE_TARGET    = saved_target


@pytest.fixture
def goods_dict():
    """Minimal items + fluids dict for fuel-group / recipe-variant tests."""
    return {
        "coal":         {"name": "coal", "fuelValue": 8.0},
        "wood":         {"name": "wood", "fuelValue": 2.0},
        "petroleum":    {"name": "petroleum", "fuelValue": 5.0, "heatCapacity": 0.001},
        "iron-plate":   {"name": "iron-plate"},
        "copper-plate": {"name": "copper-plate"},
        "uf6@500":      {"name": "uf6@500", "heatValue": 50.0, "temperature": 500},
        "uf6@1000":     {"name": "uf6@1000", "heatValue": 100.0, "temperature": 1000},
        "puo2@5000":    {"name": "puo2@5000", "heatValue": 200.0, "temperature": 5000},
    }


@pytest.fixture
def smelter():
    """A simple SolidFuel crafter (mk04, large) burning coal/wood."""
    return {
        "name": "smelter-mk04",
        "factorioType": "furnace",
        "width": 3, "height": 3,
        "baseCraftingSpeed": 4.0,
        "moduleSlots": 4,
        "basePower": 0.5,  # 500 kW
        "energy": {"type": "SolidFuel", "fuels": ["coal", "wood"]},
        "baseEffect": {"speed": 0, "productivity": 0, "consumption": 0},
        "allowedEffects": ["productivity", "speed", "efficiency", "quality"],
        "allowedModuleCategories": ["productivity", "speed", "efficiency", "quality"],
        "usesBeaconEffects": True,
        "isAccessible": True,
    }


@pytest.fixture
def electric_assembler():
    """Simple Electric crafter (assembling-machine-3 style)."""
    return {
        "name": "assembler-mk03",
        "factorioType": "assembling-machine",
        "width": 3, "height": 3,
        "baseCraftingSpeed": 1.25,
        "moduleSlots": 4,
        "basePower": 0.375,  # 375 kW
        "energy": {"type": "Electric", "fuels": ["electricity"]},
        "baseEffect": {"speed": 0, "productivity": 0, "consumption": 0},
        "allowedEffects": ["productivity", "speed", "efficiency", "quality"],
        "allowedModuleCategories": ["productivity", "speed", "efficiency", "quality"],
        "usesBeaconEffects": True,
        "isAccessible": True,
    }


@pytest.fixture
def auog_paddock_mk01():
    """Creature farm with auog module slots (mk01 tier)."""
    return {
        "name": "auog-paddock-mk01",
        "factorioType": "assembling-machine",
        "width": 5, "height": 5,
        "baseCraftingSpeed": 0.4,
        "moduleSlots": 4,    # 4 auog "creature" slots
        "basePower": 0.1,
        "energy": {"type": "Electric", "fuels": ["electricity"]},
        "baseEffect": {"speed": 0, "productivity": 0, "consumption": 0},
        "allowedModuleCategories": ["auog"],
        "isAccessible": True,
    }


@pytest.fixture
def iron_plate_recipe():
    """Smelting iron ore → iron-plate."""
    return {
        "name": "iron-plate",
        "time": 3.2,
        "ingredients": [{"goods": "iron-ore", "goodsType": "Item", "amount": 1}],
        "products":    [{"goods": "iron-plate", "goodsType": "Item",
                         "amount": 1, "productivityAmount": 1}],
        "crafters": ["smelter-mk04"],
        "allowedEffects": ["productivity", "speed", "consumption", "pollution", "quality"],
        "isAccessible": True,
    }


@pytest.fixture
def turd_def_simple():
    """Minimal TURD upgrade with all four effect types."""
    return {
        "biofactory-upgrade": {
            "affected_entities": ["biofactory-mk01"],
            "module_category": None,
            "sub_techs": {
                "compusun": {
                    "effects": [
                        {"type": "unlock-recipe", "recipe": "compusun-recipe"},
                        {"type": "recipe-replacement",
                         "old": "old-fertiliser", "new": "new-fertiliser"},
                        {"type": "machine-replacement",
                         "old": "biofactory-mk01", "new": "biofactory-mk01-compusun"},
                        {"type": "module-effects",
                         "productivity": 0.1, "consumption": 0.5},
                    ]
                }
            }
        }
    }


@pytest.fixture
def turd_def_farm():
    """A farm-style TURD where speed gets scaled by (i * moduleSlots + 1)."""
    return {
        "auog-upgrade": {
            "affected_entities": ["auog-paddock-mk01", "auog-paddock-mk02"],
            "module_category": "auog",
            "sub_techs": {
                "fast": {
                    "effects": [{"type": "module-effects",
                                 "speed": 0.2, "productivity": 0.1}],
                },
            },
        }
    }
