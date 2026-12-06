"""Outline the ProgramFinder two-line wordmark in Flux with a loupe after Finder.

Modeled after cubwa/scripts/wordmark.py (90 units per em, default spacing).

Usage:
    python scripts/wordmark.py "/home/faurel1/Flux Regular.otf" \\
        docs/_static/logo_light.svg docs/_static/logo_dark.svg
"""

import sys

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

GREEN = "#73b301"
AMBER = "#e68c2c"
GREYS = {"light": "#4f4d4c", "dark": "#b0aaa9"}
SCALE = 0.09  # 90 units per em of 1000
LINE_STEP = 83.0  # vertical baseline step between "Program" and "Finder" (clears g/d)


def draw_word(glyphs, cmap, text: str, y_baseline: float) -> tuple[str, tuple[float, float, float, float]]:
    pen = SVGPathPen(glyphs, ntos=lambda v: f"{round(v, 2):g}")
    bounds = BoundsPen(glyphs)
    x = 0.0
    for ch in text:
        g = glyphs[cmap[ord(ch)]]
        t = (SCALE, 0, 0, -SCALE, x, y_baseline)
        g.draw(TransformPen(pen, t))
        g.draw(TransformPen(bounds, t))
        x += g.width * SCALE
    return pen.getCommands(), bounds.bounds


def main(font: str, out_light: str, out_dark: str) -> None:
    f = TTFont(font)
    glyphs = f.getGlyphSet()
    cmap = f.getBestCmap()

    prog_d, prog_b = draw_word(glyphs, cmap, "Program", y_baseline=0.0)
    find_d, find_b = draw_word(glyphs, cmap, "Finder", y_baseline=LINE_STEP)

    # Place a Flux-weight loupe cleanly after "Finder", aligned with its x-height / cap-height
    # Finder baseline sits at y = LINE_STEP; Flux lowercase height is ~40 units, cap ~62 units.
    loupe_cx = find_b[2] + 32.0
    loupe_cy = LINE_STEP - 29.0
    loupe_r = 17.5
    handle_x1 = loupe_cx + loupe_r * 0.72
    handle_y1 = loupe_cy + loupe_r * 0.72
    handle_x2 = handle_x1 + 15.0
    handle_y2 = handle_y1 + 15.0

    # Compute overall bounding box across both lines and the loupe (including stroke width)
    stroke_pad = 4.5
    x0 = min(prog_b[0], find_b[0]) - 1.0
    y0 = min(prog_b[1], find_b[1], loupe_cy - loupe_r - stroke_pad) - 1.0
    x1 = max(prog_b[2], find_b[2], handle_x2 + stroke_pad) + 1.0
    y1 = max(prog_b[3], find_b[3], handle_y2 + stroke_pad) + 1.0

    # Glint arc inside top-left of lens
    gr = loupe_r * 0.56
    gx1, gy1 = loupe_cx - gr * 0.78, loupe_cy - gr * 0.12
    gx2, gy2 = loupe_cx + gr * 0.10, loupe_cy - gr * 0.86

    for out, grey in ((out_light, GREYS["light"]), (out_dark, GREYS["dark"])):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {x1 - x0:.2f} {y1 - y0:.2f}" '
            f'role="img" aria-label="ProgramFinder">\n'
            f'  <g transform="translate({-x0:.2f} {-y0:.2f})">\n'
            f'    <path fill="{GREEN}" d="{prog_d}"/>\n'
            f'    <path fill="{grey}" d="{find_d}"/>\n'
            f'    <g fill="none" stroke-linecap="round" stroke-linejoin="round">\n'
            f'      <circle cx="{loupe_cx:.2f}" cy="{loupe_cy:.2f}" r="{loupe_r:.2f}" '
            f'stroke="{GREEN}" stroke-width="4.9"/>\n'
            f'      <path d="M{gx1:.2f} {gy1:.2f} A {gr:.2f} {gr:.2f} 0 0 1 {gx2:.2f} {gy2:.2f}" '
            f'stroke="{AMBER}" stroke-width="2.9"/>\n'
            f'      <line x1="{handle_x1:.2f}" y1="{handle_y1:.2f}" '
            f'x2="{handle_x2:.2f}" y2="{handle_y2:.2f}" '
            f'stroke="{grey}" stroke-width="5.6"/>\n'
            f'    </g>\n'
            f'  </g>\n'
            f'</svg>\n'
        )
        with open(out, "w") as fh:
            fh.write(svg)
    print(f"Wrote {out_light} and {out_dark} (viewBox {x1 - x0:.2f} x {y1 - y0:.2f})")


if __name__ == "__main__":
    main(*sys.argv[1:4])
