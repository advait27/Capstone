"""Render an .excalidraw file to SVG.

The diagram source of truth is the ``.excalidraw`` file, which is editable in
Excalidraw. But a JSON blob does not render in a README or a dissertation, so
this converts the same element data into a plain SVG.

Deliberately minimal: rectangles, arrows and text are all this diagram uses, and
a general-purpose Excalidraw renderer would be a project in itself. The output
is clean vector rather than hand-drawn, which suits a document better anyway.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

FONT = (
    "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
)


def render(src: Path, dst: Path, pad: int = 40) -> None:
    doc = json.loads(src.read_text())
    els = [e for e in doc["elements"] if not e.get("isDeleted")]
    by_id = {e["id"]: e for e in els}

    xs, ys = [], []
    for e in els:
        xs += [e["x"], e["x"] + e.get("width", 0)]
        ys += [e["y"], e["y"] + e.get("height", 0)]
        if e["type"] == "arrow":
            for px, py in e["points"]:
                xs.append(e["x"] + px)
                ys.append(e["y"] + py)
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_y, max_y = min(ys) - pad, max(ys) + pad
    w, h = max_x - min_x, max_y - min_y

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
        f'viewBox="{min_x:.0f} {min_y:.0f} {w:.0f} {h:.0f}" font-family="{FONT}">',
        f'<rect x="{min_x:.0f}" y="{min_y:.0f}" width="{w:.0f}" height="{h:.0f}" fill="#ffffff"/>',
        "<defs>",
    ]

    # One arrowhead marker per stroke colour, since SVG markers do not inherit it.
    colours = sorted({e["strokeColor"] for e in els if e["type"] == "arrow"})
    for i, c in enumerate(colours):
        out.append(
            f'<marker id="ah{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
            f'markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>'
        )
    out.append("</defs>")

    # Shapes first, then arrows, then text, so nothing is hidden.
    for e in els:
        if e["type"] != "rectangle":
            continue
        fill = e["backgroundColor"]
        fill = "none" if fill == "transparent" else fill
        dash = ' stroke-dasharray="10 6"' if e["strokeStyle"] == "dashed" else ""
        out.append(
            f'<rect x="{e["x"]}" y="{e["y"]}" width="{e["width"]}" height="{e["height"]}" '
            f'rx="10" fill="{fill}" stroke="{e["strokeColor"]}" '
            f'stroke-width="{e["strokeWidth"]}"{dash}/>'
        )

    for e in els:
        if e["type"] != "arrow":
            continue
        i = colours.index(e["strokeColor"])
        (x1, y1), (x2, y2) = e["points"][0], e["points"][-1]
        x1, y1, x2, y2 = e["x"] + x1, e["y"] + y1, e["x"] + x2, e["y"] + y2
        dash = ' stroke-dasharray="8 6"' if e["strokeStyle"] == "dashed" else ""
        start = f' marker-start="url(#ah{i})"' if e.get("startArrowhead") else ""
        end = f' marker-end="url(#ah{i})"' if e.get("endArrowhead") else ""
        out.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{e["strokeColor"]}" '
            f'stroke-width="{e["strokeWidth"]}"{dash}{start}{end}/>'
        )

    for e in els:
        if e["type"] != "text":
            continue
        size = e["fontSize"]
        lines = e["text"].split("\n")
        lh = size * 1.25
        container = by_id.get(e.get("containerId") or "")
        if container:
            cx = container["x"] + container["width"] / 2
            cy = container["y"] + container["height"] / 2
            top = cy - (len(lines) * lh) / 2 + lh * 0.78
            anchor = "middle"
        else:
            cx = e["x"]
            top = e["y"] + lh * 0.78
            anchor = "start"
        weight = "600" if size >= 17 else "400"
        out.append(f'<text x="{cx:.1f}" y="{top:.1f}" font-size="{size}" fill="{e["strokeColor"]}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">')
        for j, line in enumerate(lines):
            dy = 0 if j == 0 else lh
            out.append(f'<tspan x="{cx:.1f}" dy="{dy:.1f}">{escape(line)}</tspan>')
        out.append("</text>")

    out.append("</svg>")
    dst.write_text("\n".join(out))
    print(f"{dst}  ({w:.0f} x {h:.0f})")


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/architecture.excalidraw")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else src.with_suffix(".svg"))
    render(src, dst)
