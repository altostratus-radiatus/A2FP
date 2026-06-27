"""Add the finite-build fields to an existing vatbrain_frontier.json without
re-solving (reconstruct each cell from its stored entities + run the simulator)."""
import json

import vatbrain_cpsat as cp
from vatbrain_layout import Placed, Cell, DEFAULT_THROUGHPUT

PATH = "out/vatbrain_frontier.json"
d = json.load(open(PATH, encoding="utf-8"))
cart = DEFAULT_THROUGHPUT.cartridge_per_vatbrain
for p in d["frontier"]:
    ents = [Placed(e["kind"], e["x"], e["y"]) for e in p["entities"]
            if e["kind"] in ("lab", "vatbrain")]
    cell = Cell(p["cell"]["w"], p["cell"]["h"], ents)
    res = cp.finite_vatbrains_per_lab(cell)
    vf, tf = res if res is not None else (p["vatbrains_per_lab"], p["tiles_per_lab"])
    p["vatbrains_per_lab_finite"] = round(vf, 4)
    p["tiles_per_lab_finite"] = round(tf, 2)
    p["cartridges_per_lab_per_s_finite"] = round(vf * cart, 6)
json.dump(d, open(PATH, "w", encoding="utf-8"), indent=2)
print(f"patched {len(d['frontier'])} points with finite fields -> {PATH}")
