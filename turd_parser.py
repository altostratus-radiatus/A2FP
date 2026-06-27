#!/usr/bin/env python3
"""
Extract TURD (Technological Upgrade and Research Device) definitions from
the pyalienlife mod zip.

Walks every prototypes/upgrades/*.lua file inside pyalienlife_*.zip, parses
the top-level `return { ... }` table with a regex Lua reader, and emits
out/turd_definitions.json.

Output shape:
    { master_tech_name: {
        "module_category": str | None,
        "affected_entities": [str, ...],   # ordered mk01 -> mkN
        "sub_techs": { sub_tech_name: { "effects": [effect_dict, ...] }, ... }
      }, ... }

Conditional handling: arqad.lua uses an `is_pyse` flag to pick one of two
`cags_effects` tables.  We assume `pystellarexpedition` is NOT installed and
take the `else` branch.  Other upgrade files have no return-block conditionals.

Caching: regenerates only if the mod zip is newer than the JSON output.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8")

MOD_DIR        = os.path.join(os.environ.get("APPDATA", ""), "Factorio", "mods")
MOD_PATTERN    = "pyalienlife_*.zip"
OUTPUT_PATH    = os.path.join(os.path.dirname(__file__), "out", "turd_definitions.json")
FACTORIO_DATA_PATH = r"c:\Users\borys\miniprojects\factorio\yafc-ce\factorio_data.json"

# Upgrade files loaded from prototypes/turd.lua, partitioned by mod gate.
# Hardcoded since the gating logic is simple and the user has both pyhightech
# and pyalternativeenergy installed.
BASE_UPGRADES = {
    "biofactory", "compost", "creature", "incubator", "slaughterhouse",
    "arthurian", "dhilmos", "dingrits", "korlex", "fawogae", "moss",
    "scrondrix", "vonix", "yaedols",
}
PYHIGHTECH_UPGRADES = {
    "fwf", "cadaveric", "moondrop", "auog", "arqad", "phadai", "phagnot",
    "sponge", "tuuphra", "ulric", "vrauks", "xyhiphoe", "seaweed", "wpu",
}
PYALTENERGY_UPGRADES = {
    "atomizer", "bioreactor", "zungror", "numal", "data-array", "xeno",
    "fish", "cottongut", "guar", "kicalk", "rennea", "navens", "antelope",
    "bhoddos", "genlab", "grod", "research", "yotoi", "cridren", "kmauts",
    "trits", "ralesia", "mukmoux", "simikmetalMK01", "simikmetalMK02",
    "simikmetalMK03", "simikmetalMK04", "simikmetalMK05", "simikmetalMK06",
    "sap", "bioprinting", "zipir",
}

ENABLED_UPGRADES = BASE_UPGRADES | PYHIGHTECH_UPGRADES | PYALTENERGY_UPGRADES


# ---------------------------------------------------------------------------
# Lua text utilities
# ---------------------------------------------------------------------------

def strip_comments(text: str) -> str:
    """Remove Lua `--` line comments and `--[[ ... ]]` block comments."""
    # Block comments
    text = re.sub(r"--\[\[.*?\]\]", "", text, flags=re.DOTALL)
    # Line comments — careful not to break `--` inside strings
    out = []
    i = 0
    while i < len(text):
        c = text[i]
        if c == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                if text[j] == '\\':
                    j += 2
                else:
                    j += 1
            out.append(text[i:j+1])
            i = j + 1
        elif c == '-' and i + 1 < len(text) and text[i+1] == '-':
            # skip to end of line
            j = text.find('\n', i)
            if j == -1:
                break
            i = j  # keep the newline
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_brace(text: str, open_idx: int) -> int:
    """Given index of '{' in text, return index of matching '}'.  -1 if unmatched."""
    assert text[open_idx] == '{'
    depth = 0
    i = open_idx
    while i < len(text):
        c = text[i]
        if c == '"':
            i += 1
            while i < len(text) and text[i] != '"':
                if text[i] == '\\':
                    i += 2
                else:
                    i += 1
        elif c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def iter_top_level_chunks(body: str):
    """Yield each top-level `{...}` chunk inside body (depth-1 children)."""
    i = 0
    while i < len(body):
        c = body[i]
        if c == '{':
            end = find_matching_brace(body, i)
            if end == -1:
                return
            yield body[i+1:end]
            i = end + 1
        elif c == '"':
            i += 1
            while i < len(body) and body[i] != '"':
                if body[i] == '\\':
                    i += 2
                else:
                    i += 1
            i += 1
        else:
            i += 1


def parse_value(raw: str):
    """Coerce a raw Lua value string to a Python value (str, int, float, bool, None, or raw str)."""
    s = raw.strip().rstrip(',').strip()
    if not s:
        return None
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "nil":
        return None
    try:
        if '.' in s or 'e' in s or 'E' in s:
            return float(s)
        return int(s)
    except ValueError:
        return s   # unparsed identifier or expression — pass through as raw text


def parse_table_fields(body: str) -> dict:
    """Parse top-level `key = value` pairs inside a table body.  Returns {key: raw_value_str}."""
    fields = {}
    i = 0
    n = len(body)
    while i < n:
        # Skip whitespace, commas, semicolons
        while i < n and body[i] in ' \t\n\r,;':
            i += 1
        if i >= n:
            break
        # Match `name =` (with optional `[name] =` form, which we don't need here)
        m = re.match(r'(\w+)\s*=\s*', body[i:])
        if not m:
            # Skip until next comma or end
            while i < n and body[i] not in ',;':
                if body[i] == '{':
                    end = find_matching_brace(body, i)
                    i = end + 1 if end >= 0 else n
                elif body[i] == '"':
                    i += 1
                    while i < n and body[i] != '"':
                        if body[i] == '\\':
                            i += 2
                        else:
                            i += 1
                    i += 1
                else:
                    i += 1
            continue
        key = m.group(1)
        i += m.end()
        # Read value
        if i >= n:
            break
        c = body[i]
        if c == '{':
            end = find_matching_brace(body, i)
            if end == -1:
                break
            fields[key] = body[i:end+1]   # include braces
            i = end + 1
        elif c == '"':
            j = i + 1
            while j < n and body[j] != '"':
                if body[j] == '\\':
                    j += 2
                else:
                    j += 1
            fields[key] = body[i:j+1]
            i = j + 1
        else:
            j = i
            depth = 0
            while j < n and (depth > 0 or body[j] not in ',;\n'):
                if body[j] == '(':
                    depth += 1
                elif body[j] == ')':
                    depth -= 1
                j += 1
            fields[key] = body[i:j].strip()
            i = j
    return fields


def parse_string_list(body: str) -> list:
    """Parse `{"a", "b", "c"}` (the body, without outer braces) into a Python list."""
    return [m.group(1) for m in re.finditer(r'"([^"]*)"', body)]


# ---------------------------------------------------------------------------
# Conditional `local VAR / if X then VAR=A else VAR=B end` resolution
# ---------------------------------------------------------------------------

def resolve_conditional_locals(text: str) -> dict:
    """
    Find patterns like:
        local NAME
        ...
        if COND then NAME = TABLE_A else NAME = TABLE_B end
    Return a dict {NAME: TABLE_B_TEXT}, taking the else branch (assume is_pyse=false).
    """
    out = {}
    # Match `local NAME` declarations not followed by `=`
    for m in re.finditer(r'local\s+(\w+)\s*\n', text):
        name = m.group(1)
        # Look for `if COND then NAME = ... else NAME = ... end` after this declaration
        rest = text[m.end():]
        pat = re.compile(
            r'if\s+[^\n]+then\s+'
            + re.escape(name) + r'\s*=\s*(\{)'        # capture opening brace of A
        )
        if_m = pat.search(rest)
        if not if_m:
            continue
        a_open = m.end() + if_m.start(1)
        a_end = find_matching_brace(text, a_open)
        if a_end == -1:
            continue
        # Now look for `else NAME = {` after a_end
        rest2 = text[a_end+1:]
        else_m = re.search(r'else\s+' + re.escape(name) + r'\s*=\s*(\{)', rest2)
        if not else_m:
            continue
        b_open = a_end + 1 + else_m.start(1)
        b_end = find_matching_brace(text, b_open)
        if b_end == -1:
            continue
        out[name] = text[b_open:b_end+1]   # include braces
    return out


# ---------------------------------------------------------------------------
# Upgrade file parser
# ---------------------------------------------------------------------------

EFFECT_KEYS_NUMERIC = {"speed", "productivity", "consumption", "pollution", "quality"}
EFFECT_KEYS_STRING  = {"recipe", "old", "new", "type"}


# ---------------------------------------------------------------------------
# Hardcoded effects for upgrade files that build their `effects` list imperatively
# (via `local X = {}` + `table.insert(X, ...)`).  Our regex-based Lua parser doesn't
# unroll for-loops, so these effects come out empty.  Lists below mirror the
# corresponding upgrade .lua's runtime state with `yafc_turd_integration = true`.
#
# When pyalienlife mod changes any of these creature/recipe lists, the lists below
# need to be updated.  Each entry includes the source file:line for traceability.
# ---------------------------------------------------------------------------

# pyalienlife/prototypes/upgrades/creature.lua:1 — respiratory module-effect.
_CREATURE_RESPIRATORY_MODULE_EFFECT = {
    "consumption": 3.0, "speed": -0.1, "productivity": 0.0, "type": "module-effects"
}

# pyalienlife/prototypes/upgrades/creature.lua:25-55 — respiratory recipe-replacement
# targets every creature-chamber recipe whose ingredients contain an `earth-*-sample`
# or `strorix-unknown-sample`.  Resolved at runtime against factorio_data.json — the
# `<recipe>-earth-sample-turd` recipes are created statically by the same lua block.
_CREATURE_EARTH_SAMPLE_INGREDIENT_PATTERN = re.compile(r"^(earth-.+-sample|strorix-unknown-sample)$")

# pyalienlife/prototypes/upgrades/creature.lua:4-13 — units affected by the cc sub_tech.
_CC_UNITS = [
    "digosaurus", "thikat", "work-o-dile",
    "caravan", "flyavan", "nukavan", "fluidavan", "fluidflyavan",
]

# The subset of cc units that are dig-site creatures.  cc's +35% movement_speed shortens
# their walking time in the dig site; the optimizer synthesizes `nexelit-from-*-<c>-turd`
# parallel recipes in _patch_dig_site_recipes(), and we register the recipe-replacements
# here so cc activates them.
_DIG_SITE_CREATURES = frozenset(["digosaurus", "thikat", "work-o-dile"])

# pyalienlife/prototypes/upgrades/slaughterhouse.lua:4-37 — rendering recipes affected
# by all three sub_techs (laser-cutting, mercy-killing, lard-machine).  pyAE and pySE
# gates: we assume pyAE is installed (matches user setup) and pySE is not.
_RENDERING_RECIPES_BASE = [
    "full-render-zipir", "full-render-dhilmoss", "full-render-xenos", "full-render-kor",
    "full-render-auogs", "ex-used-auog", "full-render-mukmoux", "full-render-scrondrixs",
    "full-render-ulrics", "full-render-phagnots", "full-render-simik",
    "full-render-cottongut", "full-render-arthurian", "full-render-arqads",
    "full-render-phadais", "ex-used-dingrits", "full-render-dingrits",
    "full-render-kmauts", "full-render-trit", "full-render-vonix", "full-render-vrauks",
    "full-render-xyhiphoe", "full-render-fish",
]
_RENDERING_RECIPES_PYAE = ["full-render-num", "full-render-zun"]
_SLAUGHTERHOUSE_PATHS = {"laser-cutting": "laser", "mercy-killing": "music", "lard-machine": "lard"}


def _inject_creature_chamber_effects(upgrade: dict, factorio_recipes: list) -> None:
    """Fill in the respiratory and cc sub_techs of creature-chamber-upgrade.

    Modifies `upgrade["sub_techs"]` in-place.  Both sub_techs use the same dynamic
    construction pattern that our Lua parser doesn't handle.
    """
    sub = upgrade.get("sub_techs", {})

    if "respiratory" in sub:
        effects = [dict(_CREATURE_RESPIRATORY_MODULE_EFFECT)]
        for recipe in factorio_recipes:
            base_name = recipe["name"]
            # Look for the static `<recipe>-earth-sample-turd` replacement; only added
            # for creature-chamber recipes that have a matching DNA-sample ingredient.
            replacement = base_name + "-earth-sample-turd"
            if any(r["name"] == replacement for r in factorio_recipes):
                effects.append({"old": base_name, "new": replacement, "type": "recipe-replacement"})
        sub["respiratory"]["effects"] = effects

    if "cc" in sub:
        effects = []
        for unit in _CC_UNITS:
            effects.append({"old": unit, "new": unit + "-turd", "type": "recipe-replacement"})
        for unit in _CC_UNITS:
            effects.append({"recipe": unit + "-convert-from-base", "type": "unlock-recipe"})
        # Dig-site walking-time bonus: replace each `nexelit-from-<food>-<creature>` with
        # its `-turd` parallel (synthesized by optimizer).  Targets are recipes that ingest
        # one of the dig-site creatures.
        for recipe in factorio_recipes:
            if not recipe["name"].startswith("nexelit-from-"):
                continue
            if any(ing.get("goods") in _DIG_SITE_CREATURES
                   for ing in recipe.get("ingredients", [])):
                effects.append({
                    "old": recipe["name"],
                    "new": recipe["name"] + "-turd",
                    "type": "recipe-replacement",
                })
        sub["cc"]["effects"] = effects


def _inject_slaughterhouse_effects(upgrade: dict, pyae_installed: bool = True) -> None:
    """Fill in laser-cutting / mercy-killing / lard-machine sub_techs of slaughterhouse-upgrade."""
    sub = upgrade.get("sub_techs", {})
    rendering = list(_RENDERING_RECIPES_BASE)
    if pyae_installed:
        rendering.extend(_RENDERING_RECIPES_PYAE)
    for sub_name, path in _SLAUGHTERHOUSE_PATHS.items():
        if sub_name not in sub:
            continue
        effects = [
            {"old": r, "new": f"{r}-{path}", "type": "recipe-replacement"}
            for r in rendering
        ]
        sub[sub_name]["effects"] = effects


def _inject_imperative_effects(upgrades: dict, factorio_data_path: str) -> int:
    """Apply hardcoded effects to upgrades that use imperative Lua construction.

    Returns the number of effects injected (for the log).  Loads factorio_data.json
    just to enumerate creature-chamber recipes for the respiratory replacements.
    """
    if not os.path.exists(factorio_data_path):
        print(f"  WARN: {factorio_data_path} not found, skipping recipe enumeration")
        recipes = []
    else:
        with open(factorio_data_path, encoding="utf-8") as f:
            recipes = json.load(f).get("recipes", [])

    before = sum(len(s["effects"]) for u in upgrades.values() for s in u["sub_techs"].values())

    if "creature-chamber-upgrade" in upgrades:
        _inject_creature_chamber_effects(upgrades["creature-chamber-upgrade"], recipes)
    if "slaughterhouse-upgrade" in upgrades:
        _inject_slaughterhouse_effects(upgrades["slaughterhouse-upgrade"])

    after = sum(len(s["effects"]) for u in upgrades.values() for s in u["sub_techs"].values())
    return after - before


def parse_effect(body: str) -> dict:
    """Parse the body of one effect table (without outer braces) into a dict."""
    fields = parse_table_fields(body)
    eff = {}
    for k, raw in fields.items():
        if k in EFFECT_KEYS_STRING:
            eff[k] = parse_value(raw)
        elif k in EFFECT_KEYS_NUMERIC:
            v = parse_value(raw)
            eff[k] = float(v) if isinstance(v, (int, float)) else v
        elif k == "also_unlocked_by_techs":
            eff[k] = parse_value(raw)
        # ignore unknown fields
    return eff


def parse_upgrade_file(text: str) -> dict | None:
    """Parse one upgrade .lua file content.  Returns the upgrade dict or None on failure."""
    text = strip_comments(text)

    # Pre-resolve `is_pyse` style locals (else branch)
    locals_map = resolve_conditional_locals(text)

    # Find the `return {` block — typically the last `return {` in the file
    return_starts = [m.start() for m in re.finditer(r'\breturn\s*\{', text)]
    if not return_starts:
        return None
    # Use the last one (top-level returns appear at end of file)
    rs = return_starts[-1]
    open_idx = text.find('{', rs)
    end_idx = find_matching_brace(text, open_idx)
    if end_idx == -1:
        return None
    body = text[open_idx+1:end_idx]

    fields = parse_table_fields(body)

    # affected_entities
    aff_raw = fields.get("affected_entities", "")
    if not (aff_raw.startswith('{') and aff_raw.endswith('}')):
        return None
    affected = parse_string_list(aff_raw[1:-1])

    # module_category (optional)
    mc_raw = fields.get("module_category", '""')
    module_category = parse_value(mc_raw) if mc_raw else None
    if isinstance(module_category, str) and module_category == "":
        module_category = None

    # master_tech name
    mt_raw = fields.get("master_tech", "")
    if not (mt_raw.startswith('{') and mt_raw.endswith('}')):
        return None
    mt_fields = parse_table_fields(mt_raw[1:-1])
    master_tech_name = parse_value(mt_fields.get("name", ""))
    if not isinstance(master_tech_name, str):
        return None

    # sub_techs (list of tables)
    st_raw = fields.get("sub_techs", "")
    if not (st_raw.startswith('{') and st_raw.endswith('}')):
        return None
    sub_techs = {}
    for sub_chunk in iter_top_level_chunks(st_raw[1:-1]):
        sf = parse_table_fields(sub_chunk)
        st_name = parse_value(sf.get("name", ""))
        if not isinstance(st_name, str):
            continue
        eff_raw = sf.get("effects", "")
        if not eff_raw:
            sub_techs[st_name] = {"effects": []}
            continue
        # `effects = identifier` (e.g. `effects = cags_effects`) -> resolve
        if not eff_raw.startswith('{'):
            ident = eff_raw.strip().rstrip(',').strip()
            if ident in locals_map:
                eff_raw = locals_map[ident]
            else:
                # Unknown identifier — skip
                sub_techs[st_name] = {"effects": []}
                continue
        if not (eff_raw.startswith('{') and eff_raw.endswith('}')):
            continue
        effects = []
        for eff_chunk in iter_top_level_chunks(eff_raw[1:-1]):
            effects.append(parse_effect(eff_chunk))
        sub_techs[st_name] = {"effects": effects}

    return {
        "master_tech": master_tech_name,
        "module_category": module_category,
        "affected_entities": affected,
        "sub_techs": sub_techs,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def find_mod_zip() -> str:
    candidates = sorted(glob.glob(os.path.join(MOD_DIR, MOD_PATTERN)))
    if not candidates:
        raise FileNotFoundError(f"No {MOD_PATTERN} found in {MOD_DIR}")
    return candidates[-1]   # newest version


def main():
    mod_zip = find_mod_zip()
    print(f"Mod zip: {mod_zip}")

    if os.path.exists(OUTPUT_PATH):
        zip_mtime = os.path.getmtime(mod_zip)
        out_mtime = os.path.getmtime(OUTPUT_PATH)
        if out_mtime >= zip_mtime and "--force" not in sys.argv:
            print(f"Cached output is up to date: {OUTPUT_PATH}")
            return

    upgrades = {}
    n_skipped_disabled = 0
    n_failed = 0

    with zipfile.ZipFile(mod_zip) as zf:
        for info in zf.infolist():
            m = re.match(r'^pyalienlife/prototypes/upgrades/([^/]+)\.lua$', info.filename)
            if not m:
                continue
            stem = m.group(1)
            if stem not in ENABLED_UPGRADES:
                n_skipped_disabled += 1
                continue
            with zf.open(info) as f:
                text = f.read().decode("utf-8")
            try:
                parsed = parse_upgrade_file(text)
            except Exception as e:
                print(f"  PARSE ERROR {stem}: {e}")
                n_failed += 1
                continue
            if parsed is None:
                print(f"  PARSE FAILED (no return block): {stem}")
                n_failed += 1
                continue
            mt = parsed.pop("master_tech")
            upgrades[mt] = parsed

    # Patch in effects for upgrade files that build their `effects` list imperatively
    # (table.insert in for loops); these come out empty from the regex parser.
    injected = _inject_imperative_effects(upgrades, FACTORIO_DATA_PATH)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(upgrades, f, indent=2, sort_keys=True)

    n_subs = sum(len(u["sub_techs"]) for u in upgrades.values())
    n_eff  = sum(len(s["effects"]) for u in upgrades.values() for s in u["sub_techs"].values())
    n_blank = sum(1 for u in upgrades.values() for s in u["sub_techs"].values()
                  if len(s["effects"]) == 0)
    print(f"Parsed {len(upgrades)} upgrades, {n_subs} sub_techs, {n_eff} effects "
          f"(+{injected} injected)")
    print(f"  Skipped (mod-gated): {n_skipped_disabled}")
    print(f"  Failed:              {n_failed}")
    print(f"  Blank sub_techs:     {n_blank}")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
