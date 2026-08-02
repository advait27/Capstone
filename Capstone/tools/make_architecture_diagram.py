"""Generate the colimits architecture flow as an .excalidraw file."""

import json
import random

random.seed(20260730)
els = []


def _seed():
    return random.randint(1, 2**31 - 1)


def _id(prefix, n=[0]):
    n[0] += 1
    return f"{prefix}{n[0]:03d}"


BASE = dict(
    angle=0, strokeWidth=2, strokeStyle="solid", roughness=1, opacity=100,
    groupIds=[], frameId=None, isDeleted=False, link=None, locked=False, updated=1,
)


def text(x, y, content, size=16, color="#1e1e1e", align="left", bold_width=None):
    lines = content.split("\n")
    w = bold_width or int(max(len(l) for l in lines) * size * 0.55)
    h = int(len(lines) * size * 1.25)
    els.append({
        **BASE, "id": _id("t"), "type": "text", "x": x, "y": y, "width": w, "height": h,
        "strokeColor": color, "backgroundColor": "transparent", "fillStyle": "solid",
        "seed": _seed(), "version": 1, "versionNonce": _seed(), "boundElements": None,
        "roundness": None, "fontSize": size, "fontFamily": 5, "text": content,
        "textAlign": align, "verticalAlign": "top", "containerId": None,
        "originalText": content, "lineHeight": 1.25, "autoResize": True,
    })


def box(x, y, w, h, label, fill, stroke, size=15, sw=2, style="solid", shape="rectangle"):
    """Rectangle with centred bound text."""
    rid, tid = _id("r"), _id("bt")
    els.append({
        **BASE, "id": rid, "type": shape, "x": x, "y": y, "width": w, "height": h,
        "strokeColor": stroke, "backgroundColor": fill, "fillStyle": "solid",
        "strokeWidth": sw, "strokeStyle": style, "seed": _seed(), "version": 1,
        "versionNonce": _seed(), "roundness": {"type": 3},
        "boundElements": [{"type": "text", "id": tid}],
    })
    lines = label.split("\n")
    th = int(len(lines) * size * 1.25)
    els.append({
        **BASE, "id": tid, "type": "text", "x": x + 10, "y": y + max(6, (h - th) // 2),
        "width": w - 20, "height": th, "strokeColor": "#1e1e1e",
        "backgroundColor": "transparent", "fillStyle": "solid", "seed": _seed(),
        "version": 1, "versionNonce": _seed(), "boundElements": None, "roundness": None,
        "fontSize": size, "fontFamily": 5, "text": label, "textAlign": "center",
        "verticalAlign": "middle", "containerId": rid, "originalText": label,
        "lineHeight": 1.25, "autoResize": False,
    })
    return rid


def arrow(x1, y1, x2, y2, color="#1971c2", style="solid", sw=2, head="arrow", tail=None):
    els.append({
        **BASE, "id": _id("a"), "type": "arrow", "x": x1, "y": y1,
        "width": abs(x2 - x1), "height": abs(y2 - y1), "strokeColor": color,
        "backgroundColor": "transparent", "fillStyle": "solid", "strokeWidth": sw,
        "strokeStyle": style, "seed": _seed(), "version": 1, "versionNonce": _seed(),
        "boundElements": None, "roundness": {"type": 2},
        "points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None, "startArrowhead": tail,
        "endArrowhead": head, "elbowed": False,
    })


# ── palette ──────────────────────────────────────────────────────────────
SOLVER_BG, SOLVER_ST = "#dbe4ff", "#3b5bdb"
UPHH_BG, UPHH_ST = "#ffd8a8", "#e8590c"
BAR_BG, BAR_ST = "#ffd43b", "#f08c00"
DOM_BG, DOM_ST = "#a5d8ff", "#1971c2"
OPS_BG, OPS_ST = "#d0bfff", "#6741d9"
INST_BG, INST_ST = "#b2f2bb", "#2f9e44"
INFRA_BG, INFRA_ST = "#e9ecef", "#495057"
FIND_BG, FIND_ST = "#c5f6fa", "#0c8599"
GREY = "#5c5f66"

# ── title ────────────────────────────────────────────────────────────────
text(80, 34, "colimits  —  MSc BA Capstone IT6 architecture", 28, "#1e1e1e")
text(80, 72, "Where are the limits of state-of-the-art algorithms for combinatorial optimisation?"
             "   ·   ten problems, one barrier, one unified algorithm", 15, GREY)

# ══ 1 · SOLVER LAYER ═════════════════════════════════════════════════════
text(80, 122, "1 · SOLVER LAYER      sees nothing but the barrier", 17, SOLVER_ST)

box(80, 152, 520, 118,
    "9 BASELINE METAHEURISTICS\n"
    "hillclimb · SA · tabu · ILS · IG\nGA · GRASP · ALNS · random\n"
    "one implementation each, run on all ten problems",
    SOLVER_BG, SOLVER_ST, 14)

box(640, 152, 520, 118,
    "UPHH  —  UNIFIED PORTFOLIO HYPER-HEURISTIC\n"
    "the novel contribution\n"
    "one algorithm solves all ten problems\nwithout knowing which one it is looking at",
    UPHH_BG, UPHH_ST, 14, sw=3)

box(640, 296, 520, 196,
    "① compound arms  (perturbation × local search)\n"
    "② context-conditioned bandits  (6 search states)\n"
    "③ cost-normalised credit  (gain ÷ budget spent)\n"
    "④ acceptance portfolio  (LAHC · Metropolis · RRT …)\n"
    "⑤ elites + structured restarts\n"
    "⑥ landscape probe → budget-aware portfolio sizing",
    "#ffe8cc", UPHH_ST, 14, style="dashed")

text(658, 500, "every component switchable → ablation is measured, not asserted", 13, GREY)

# ══ 2 · THE BARRIER ══════════════════════════════════════════════════════
text(80, 538, "2 · THE DOMAIN BARRIER      HyFlex protocol  (ADR-0001)", 17, "#b8730a")

box(80, 566, 1080, 120,
    "n_heuristics()   ·   heuristics_of_type(MUTATION | RUIN_RECREATE | LOCAL_SEARCH | CROSSOVER)\n"
    "apply_heuristic(h, src, dst)  →  objective value        ·        depth_of_search, intensity_of_mutation\n\n"
    "NO instance data crosses this line:  no distance matrix, no capacity, no due dates",
    BAR_BG, BAR_ST, 15, sw=4)

# ══ 3 · DOMAIN + OPERATOR LAYER ══════════════════════════════════════════
text(80, 716, "3 · PROBLEM + OPERATOR LAYER      ten problems collapse onto four encodings", 17, OPS_ST)

box(80, 746, 1080, 104,
    "SHARED OPERATOR LIBRARY      one implementation serves every problem with the same encoding\n"
    "mutation · ruin-and-recreate · local search · VND composites · crossover\n"
    "optional delta hooks give O(1) incremental evaluation where the objective is separable",
    OPS_BG, OPS_ST, 14)

box(80, 876, 1080, 62,
    "4 ENCODINGS      permutation   ·   binary   ·   grouping   ·   route set",
    "#e5dbff", OPS_ST, 15)

fams = [
    (80, "ROUTING\nTSP · CVRP · VRPTW\nconstraint tightness"),
    (355, "SCHEDULING\nflow shop · job shop\nneutrality"),
    (630, "PACKING\nknapsack · bin packing\nGROUND TRUTH"),
    (905, "ASSIGNMENT + COVERING\nQAP · set cover · max-cut\nthe hard cases"),
]
for fx, flabel in fams:
    box(fx, 964, 255, 104, flabel, DOM_BG, DOM_ST, 13)

# ══ 4 · INSTANCE LAYER ═══════════════════════════════════════════════════
text(80, 1102, "4 · INSTANCE LAYER      generated for clean scaling curves, public for credibility", 17, INST_ST)

box(80, 1132, 520, 92,
    "SEEDED GENERATORS\nsize sweeps + structural sweeps:\nclustering · capacity tightness · value correlation",
    INST_BG, INST_ST, 14)
box(640, 1132, 520, 92,
    "BENCHMARK LOADERS\nTSPLIB · CVRPLIB · Solomon · Taillard\nQAPLIB · OR-Library · G-set",
    INST_BG, INST_ST, 14)

# ══ RIGHT COLUMN · EXPERIMENT PIPELINE ═══════════════════════════════════
text(1240, 122, "EXPERIMENT PIPELINE", 17, INFRA_ST)

box(1240, 152, 420, 150,
    "RUNNER + CLI\nfresh domain rebuilt per cell\nindependent seed stream per cell\n"
    "DUAL BUDGET\nwall seconds  +  objective evaluations\nboth reported",
    INFRA_BG, INFRA_ST, 14)

box(1240, 344, 420, 112,
    "RESULTS BUNDLE\n819 runs · anytime traces\nconfig · command · environment",
    INFRA_BG, INFRA_ST, 14)

box(1240, 498, 420, 130,
    "ANALYSIS\nscaling limits · domination matrix\nDolan-More performance profiles\n"
    "convergence split · ablation table",
    INFRA_BG, INFRA_ST, 14)

box(1240, 670, 420, 186,
    "FINDINGS\nUPHH best mean gap 2.30%\nand best mean rank 3.55\n"
    "never worse than 5th in any domain\n\n"
    "specialists win domains,\nthe portfolio avoids catastrophe",
    FIND_BG, FIND_ST, 14, sw=3)

box(1240, 898, 420, 170,
    "EXACT REFERENCES + BOUNDS\nknapsack DP · CP-SAT · analytic bounds\n\n"
    "deliberately BYPASS the barrier\n\nthree reference tiers:\nproven optimum > valid bound > best found",
    "#ffc9c9", "#c92a2a", 13, style="dashed")

# ── flow arrows: bottom-up through the stack ─────────────────────────────
arrow(340, 1132, 340, 1074, INST_ST)
arrow(900, 1132, 900, 1074, INST_ST)
arrow(620, 964, 620, 942, DOM_ST)
arrow(620, 876, 620, 856, OPS_ST)
arrow(620, 746, 620, 692, OPS_ST)

# barrier up into the two solver families
arrow(570, 566, 570, 276, BAR_ST, sw=3, tail="arrow")
arrow(900, 566, 900, 498, BAR_ST, sw=3, tail="arrow")
arrow(900, 296, 900, 276, UPHH_ST)


# runner drives solvers, produces results
arrow(1240, 212, 1166, 212, INFRA_ST)
text(1176, 178, "drives", 12, GREY)
arrow(1450, 302, 1450, 344, INFRA_ST)
arrow(1450, 456, 1450, 498, INFRA_ST)
arrow(1450, 628, 1450, 670, INFRA_ST)

# exact references reach the domains directly
arrow(1240, 1006, 1166, 1006, "#c92a2a", style="dashed")
text(560, 1076, "bypasses the barrier \u2192 supplies ground truth", 12, "#c92a2a")

# ── verification callout ─────────────────────────────────────────────────
box(80, 296, 440, 196,
    "VERIFICATION HARNESS\n154 tests · cross-domain invariants\n\n"
    "delta evaluation == full evaluation\n(worst error 3.7e-15)\n"
    "operators preserve feasibility\nno run beats a proven optimum\n\n"
    "caught 2 bugs that silently INFLATED results",
    "#ffec99", "#e67700", 13, style="dashed")

arrow(300, 296, 300, 276, "#e67700", style="dashed")
arrow(300, 492, 300, 528, "#e67700", style="dashed")

text(80, 1258, "read bottom-up: instances build domains \u2192 domains expose typed heuristics \u2192 the barrier hides everything else "
             "\u2192 solvers act through it \u2192 the runner turns that into evidence", 14, GREY)

doc = {
    "type": "excalidraw",
    "version": 2,
    "source": "https://excalidraw.com",
    "elements": els,
    "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
    "files": {},
}

with open("docs/architecture.excalidraw", "w") as f:
    json.dump(doc, f, indent=1)

print(f"elements: {len(els)}")
print(f"shapes: {sum(1 for e in els if e['type'] in ('rectangle','ellipse','diamond'))}, "
      f"arrows: {sum(1 for e in els if e['type']=='arrow')}, "
      f"text: {sum(1 for e in els if e['type']=='text')}")
