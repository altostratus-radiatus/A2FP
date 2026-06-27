"""Export FINITE vatbrain/lab builds (tiled cell + grown vatbrain border) for the
LP frontier points: an importable Factorio blueprint + a PNG render, so you can
SEE and build each layout (the cell blueprints stored in the frontier JSON are
only the infinite unit cell -- they don't show the real finite build with its
edge border).

    python finite_build_export.py            # every frontier point
    python finite_build_export.py 16 12      # only these eff/lab points
    python finite_build_export.py 16 --area 40000   # larger build

Writes blueprints/finite_e<E>.txt (blueprint) + blueprints/finite_e<E>.png.
The PNG shows labs (solid blue) and vatbrains (translucent green, so overlap and
the border frame are visible).  The blueprint includes the tiled support
(chests/poles/inserters); border vatbrains are bare -- wire power from the
adjacent interior poles in-game."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import vatbrain_cpsat as cp
import vatbrain_layout as vl
from vatbrain_layout import Placed, Cell


def _cell_from_point(p):
    ents = [Placed(e["kind"], e["x"], e["y"], e.get("direction")) for e in p["entities"]]
    return Cell(p["cell"]["w"], p["cell"]["h"], ents)


def render_png(build, path, title):
    fig, ax = plt.subplots(figsize=(min(22, max(4, build.W / 11)),
                                    min(22, max(3, build.H / 11))))
    style = {"lab": ("#1f6fb4", 1.0, 1), "vatbrain": ("#2ca02c", 0.30, 0)}
    for e in build.entities:
        st = style.get(e.kind)
        if st is None:
            continue                                   # support omitted from the picture
        s = vl.SPECS[e.kind]
        ax.add_patch(Rectangle((e.x, e.y), s.w, s.h, facecolor=st[0], zorder=st[2],
                               edgecolor="black", linewidth=0.15, alpha=st[1]))
    ax.set_xlim(-1, build.W + 1)
    ax.set_ylim(build.H + 1, -1)                         # y downward, Factorio-style
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main(argv):
    area = cp.LAB_BUILD_AREA
    if "--area" in argv:
        i = argv.index("--area"); area = int(argv[i + 1]); del argv[i:i + 2]
    want = [round(float(a), 2) for a in argv]
    d = json.load(open("out/vatbrain_frontier.json", encoding="utf-8"))
    pts = [p for p in d["frontier"]
           if not want or round(p["effects_per_lab"], 2) in want]
    os.makedirs("blueprints", exist_ok=True)
    for p in pts:
        E = p["effects_per_lab"]
        res = cp.finite_build(_cell_from_point(p), area)
        if res is None:
            print(f"eff {E:5.1f}: no labs/vatbrains, skipped"); continue
        build, vbl = res
        nlab = sum(1 for e in build.entities if e.kind == "lab")
        nvat = sum(1 for e in build.entities if e.kind == "vatbrain")
        tag = f"e{E:.1f}".replace(".", "_")
        with open(f"blueprints/finite_{tag}.txt", "w") as f:
            f.write(vl.to_blueprint(build))
        title = (f"eff/lab={E:.1f}   finite vb/lab={vbl:.3f}   {build.W}x{build.H} tiles"
                 f"   {nlab} labs / {nvat} vatbrains   (~{area} tile target)")
        render_png(build, f"blueprints/finite_{tag}.png", title)
        print(f"eff {E:5.1f}: vb/lab {vbl:.3f}  {build.W:>3}x{build.H:<3}  "
              f"{nlab:>4} labs {nvat:>4} vats  -> blueprints/finite_{tag}.{{txt,png}}")


if __name__ == "__main__":
    main(sys.argv[1:])
