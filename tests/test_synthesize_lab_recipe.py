"""Unit tests for `synthesize_lab_recipe` — converts tech list into per-research
pack weights and mean research time.  Must skip trigger techs (bootstrap crafting
actions) so raw plates don't pollute lab_weights.
"""
import pytest
import pyano_optimizer as opt


def _tech(name, count, ingredients, flags=(), time=1.0):
    return {"name": name, "count": count, "flags": list(flags), "time": time,
            "ingredients": [{"goods": g, "amount": a} for g, a in ingredients]}


def test_empty_tech_list_returns_empty():
    weights, mean_time = opt.synthesize_lab_recipe([])
    assert weights == {}
    assert mean_time == 1.0


def test_single_tech_weighting():
    """Weights = avg packs per research unit = amount (not normalized to 1)."""
    techs = [_tech("t1", count=10, time=30.0,
                   ingredients=[("automation-science-pack", 2),
                                 ("py-science-pack-1", 3)])]
    weights, mean_time = opt.synthesize_lab_recipe(techs)
    # weights[g] = Σ(count × amount_g) / Σcount = amount_g (single tech)
    assert weights["automation-science-pack"] == pytest.approx(2.0)
    assert weights["py-science-pack-1"] == pytest.approx(3.0)
    assert mean_time == pytest.approx(30.0)


def test_trigger_techs_excluded():
    """hasResearchTriggerCraft techs (vanilla bootstrap) must not pollute weights.
    Without this filter, the lab would appear to consume iron-plate / copper-plate.
    """
    techs = [
        _tech("automation-science-pack", count=1000,
              ingredients=[("copper-plate", 10)],
              flags=["hasResearchTriggerCraft"]),
        _tech("steam-power", count=1000,
              ingredients=[("iron-plate", 10)],
              flags=["hasResearchTriggerCraft"]),
        _tech("regular-tech", count=100,
              ingredients=[("py-science-pack-1", 1)]),
    ]
    weights, _ = opt.synthesize_lab_recipe(techs)
    assert "copper-plate" not in weights
    assert "iron-plate" not in weights
    assert "py-science-pack-1" in weights


def test_zero_count_techs_excluded():
    """Techs with count ≤ 0 (e.g. unfinishable / hidden) skip the weighting."""
    techs = [_tech("normal", 100, [("py-science-pack-1", 1)]),
             _tech("zero", 0, [("automation-science-pack", 999)])]
    weights, _ = opt.synthesize_lab_recipe(techs)
    assert "automation-science-pack" not in weights
    assert "py-science-pack-1" in weights


def test_weights_are_per_research_unit_averages():
    """Weights sum to avg_N (average packs per research unit), not 1.0."""
    # Two techs: each needs 3 packs total per research unit (2+1)
    techs = [_tech(f"t{i}", count=100 * (i + 1),
                   ingredients=[("py-science-pack-1", i + 1),
                                ("automation-science-pack", 2)])
             for i in range(5)]
    weights, _ = opt.synthesize_lab_recipe(techs)
    # avg_N is count-weighted average of (i+1+2) for i in 0..4 = 3,4,5,6,7
    # counts = 100,200,300,400,500; Σcount=1500
    # Σ(count × N) = 100×3 + 200×4 + 300×5 + 400×6 + 500×7 = 300+800+1500+2400+3500 = 8500
    expected_avg_n = 8500 / 1500
    assert sum(weights.values()) == pytest.approx(expected_avg_n)


def test_other_trigger_flags_also_excluded():
    """Filter is `hasResearchTrigger*` prefix — covers craft/mine/build trigger variants."""
    techs = [
        _tech("a", 100, [("x", 1)], flags=["hasResearchTriggerMine"]),
        _tech("b", 100, [("y", 1)], flags=["hasResearchTriggerBuild"]),
        _tech("c", 100, [("z", 1)]),
    ]
    weights, _ = opt.synthesize_lab_recipe(techs)
    assert "x" not in weights
    assert "y" not in weights
    assert "z" in weights


def test_mean_time_is_count_weighted():
    """mean_time = Σ(count × time) / Σcount, not a simple average."""
    techs = [
        _tech("fast", count=100, time=10.0, ingredients=[("a", 1)]),
        _tech("slow", count=900, time=90.0, ingredients=[("b", 1)]),
    ]
    weights, mean_time = opt.synthesize_lab_recipe(techs)
    # mean_time = (100×10 + 900×90) / (100+900) = (1000 + 81000) / 1000 = 82.0
    assert mean_time == pytest.approx(82.0)


def test_two_tech_weighting():
    """Two techs: weights are count-weighted average amounts per research unit."""
    techs = [
        _tech("t1", count=100, ingredients=[("a", 1), ("b", 2)]),
        _tech("t2", count=100, ingredients=[("b", 3), ("c", 4)]),
    ]
    weights, mean_time = opt.synthesize_lab_recipe(techs)
    # weights[g] = Σ(count × amount_g) / Σcount
    # a: 100×1 / 200 = 0.5
    # b: (100×2 + 100×3) / 200 = 500/200 = 2.5
    # c: 100×4 / 200 = 2.0
    assert weights["a"] == pytest.approx(0.5)
    assert weights["b"] == pytest.approx(2.5)
    assert weights["c"] == pytest.approx(2.0)
    assert mean_time == pytest.approx(1.0)  # default time=1.0
