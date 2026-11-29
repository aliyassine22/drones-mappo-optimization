"""Generate the SVG figure sources (overview, g1_reward, protocol).

Why a generator: svglib (used for SVG -> PDF) mis-places <tspan> runs and
ignores CSS. So every text fragment is written as its own <text> element with
an explicit x position, computed from the DejaVu Sans metrics that the PDF
will use. Subscripts are written as q_{t}, superscripts as x^{-i}, bold runs
between ** markers. Arrowheads are explicit polygons.

Sizes: each SVG is about 500 units wide and is scaled to one IEEE column
(~252 pt), so 15-unit text prints at about 7.2-7.6 pt and 13-unit
subscripts at about 6.2-6.5 pt.

Run:  .venv\\Scripts\\python.exe paper\\figures\\make_svgs.py
then  .venv\\Scripts\\python.exe paper\\figures\\svg_to_pdf.py
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE = Path(__file__).resolve().parent
FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DJV", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DJV-B", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJV-I", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))

FONT = "DejaVu Sans"
FS = 15     # body text
FS_SUB = 13  # sub/superscripts
INK = "#222222"

# Okabe-Ito palette (+ light tints); groups also differ in grey value.
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")
T_BLUE, T_ORANGE, T_GREEN, T_PURPLE = "#D6E7F3", "#FBE5BF", "#D5EFE5", "#F4DDEB"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _parse(s: str):
    """Split markup into (text, kind, bold) runs; kind in n/sub/sup."""
    runs, bold = [], False
    pos = 0
    pat = re.compile(r"(\*\*|_\{[^}]*\}|\^\{[^}]*\})")
    for m in pat.finditer(s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], "n", bold))
        tok = m.group(0)
        if tok == "**":
            bold = not bold
        elif tok.startswith("_"):
            runs.append((tok[2:-1], "sub", bold))
        else:
            runs.append((tok[2:-1], "sup", bold))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], "n", bold))
    return runs


def _w(text, size, bold=False, italic=False):
    name = "DJV-B" if bold else ("DJV-I" if italic else "DJV")
    return pdfmetrics.stringWidth(text, name, size)


def text_width(s, size=FS, italic=False):
    return sum(_w(t, size if k == "n" else FS_SUB * size / FS, b, italic)
               for t, k, b in _parse(s))


def T(x, y, s, size=FS, anchor="start", fill=INK, bold=False, italic=False):
    """Rich text as separate <text> elements with explicit x positions."""
    sub_size = FS_SUB * size / FS
    total = sum(_w(t, size if k == "n" else sub_size, b or bold, italic)
                for t, k, b in _parse(s))
    if anchor == "middle":
        x0 = x - total / 2
    elif anchor == "end":
        x0 = x - total
    else:
        x0 = x
    out = []
    cx = x0
    for t, kind, b in _parse(s):
        b = b or bold
        sz = size if kind == "n" else sub_size
        dy = 0 if kind == "n" else (0.27 * size if kind == "sub" else -0.4 * size)
        lead = len(t) - len(t.lstrip(" "))
        body = t.strip(" ")
        cx += _w(" " * lead, sz, b, italic)
        if body:
            attrs = (f'x="{cx:.2f}" y="{y + dy:.2f}" font-family="{FONT}" '
                     f'font-size="{sz:g}" fill="{fill}"')
            if b:
                attrs += ' font-weight="bold"'
            if italic:
                attrs += ' font-style="italic"'
            out.append(f"<text {attrs}>{_esc(body)}</text>")
        cx += _w(body, sz, b, italic) + _w(" " * (len(t) - lead - len(body)), sz, b, italic)
    return "\n".join(out)


def rect(x, y, w, h, fill="none", stroke=INK, sw=1.0, rx=0, dash=None, opacity=None):
    a = f'x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'
    if rx:
        a += f' rx="{rx}"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    if opacity is not None:
        a += f' fill-opacity="{opacity}"'
    return f"<rect {a}/>"


def circle(cx, cy, r, fill="none", stroke="none", sw=1.0, dash=None, opacity=None):
    a = f'cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    if opacity is not None:
        a += f' fill-opacity="{opacity}"'
    return f"<circle {a}/>"


def line(x1, y1, x2, y2, stroke=INK, sw=1.0, dash=None):
    a = f'x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{sw}"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    return f"<line {a}/>"


def polyline(pts, stroke=INK, sw=1.0, dash=None, fill="none"):
    p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    a = f'points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    a += ' stroke-linejoin="round"'
    return f"<polyline {a}/>"


def polygon(pts, fill=INK, stroke="none", sw=0.6):
    p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    return f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def arrow(pts, stroke=INK, sw=1.4, head=9.0, half=5.0, dash=None):
    """Polyline with a filled triangular head at the last point."""
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    d = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    bx, by = x2 - ux * head, y2 - uy * head
    shaft = list(pts[:-1]) + [(bx + ux * 1.0, by + uy * 1.0)]
    out = [polyline(shaft, stroke, sw, dash) if len(shaft) > 2
           else line(shaft[0][0], shaft[0][1], shaft[1][0], shaft[1][1], stroke, sw, dash)]
    out.append(polygon([(bx - uy * half, by + ux * half), (bx + uy * half, by - ux * half),
                        (x2, y2)], fill=stroke))
    return "\n".join(out)


def star(cx, cy, r=8.5, fill=VERM):
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return polygon(pts, fill=fill, stroke=INK, sw=0.6)


def cross(cx, cy, r=5, stroke=VERM, sw=2.2):
    return "\n".join([line(cx - r, cy - r, cx + r, cy + r, stroke, sw),
                      line(cx - r, cy + r, cx + r, cy - r, stroke, sw)])


def svg(w, h, body, comment):
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<!-- {comment}\n'
            f'     Generated by make_svgs.py; edit that script, not this file. -->\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}">\n'
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>\n'
            + "\n".join(body) + "\n</svg>\n")


# ---------------------------------------------------------------------------
def overview():
    W, H = 526, 552
    b = []
    # action channel in the left gutter (actor -> environment)
    b.append(arrow([(44, 384), (20, 384), (20, 120), (34, 120)]))
    b.append('<g transform="rotate(-90 14 252)">')
    b.append(T(14, 252, "actions a_{i}: 8 moves or scan", anchor="middle"))
    b.append("</g>")
    b.append('<g transform="translate(26,0)">')

    # Row A: environment
    b.append(rect(8, 8, 232, 212, fill="#F4F4F4", stroke="#444444", rx=6))
    b.append(T(16, 27, "**Environment**"))
    b.append(rect(46, 36, 174, 174, fill="#FFFFFF", stroke=INK, sw=1.2))
    b.append(T(215, 203, "42 × 42 m", anchor="end", fill="#555555"))
    b.append(circle(150, 92, 33, stroke="#777777", sw=1.1, dash="2,3"))
    for cx, cy in [(82, 78), (178, 160)]:
        b.append(circle(cx, cy, 24, fill=SKY, stroke=BLUE, sw=1.1, dash="4,2", opacity=0.25))
    drones = {1: (82, 78), 2: (92, 168), 3: (178, 160)}
    for i, j in [(1, 2), (2, 3), (1, 3)]:
        (x1, y1), (x2, y2) = drones[i], drones[j]
        b.append(line(x1, y1, x2, y2, GREEN, 1.5, "5,3"))
    b.append(cross(130, 119))
    for k, (cx, cy) in drones.items():
        b.append(circle(cx, cy, 10, fill=INK))
        b.append(T(cx, cy + 5, f"**{k}**", size=14, anchor="middle", fill="#FFFFFF"))
    b.append(star(158, 87))
    b.append(arrow([(167, 80), (192, 63)], sw=1.3, head=8, half=4))

    # Row A: radio + legend
    b.append(rect(250, 8, 230, 212, fill="#FFFFFF", stroke="#444444", rx=6))
    b.append(T(258, 27, "**Lossy radio**"))
    for k, s in enumerate(["shares scan records over", "links that lose slots:",
                           "reliable, scattered, burst5,", "burst25, off"]):
        b.append(T(258, 47 + 18 * k, s))
    b.append(line(258, 113, 472, 113, "#BBBBBB", 0.8))
    b.append(circle(268, 129, 7, fill=INK))
    b.append(T(284, 134, "drone (3)"))
    b.append(circle(268, 150, 8, fill=SKY, stroke=BLUE, sw=1.1, dash="4,2", opacity=0.25))
    b.append(T(284, 155, "scan, radius 3.4 m"))
    b.append(star(268, 172, r=8))
    b.append(T(284, 176, "target, drifting"))
    b.append(circle(268, 192, 8, stroke="#777777", sw=1.1, dash="2,3"))
    b.append(T(284, 197, "noisy reported position"))
    b.append(line(259, 211, 277, 211, GREEN, 1.5, "5,3"))
    b.append(cross(268, 211, r=4, sw=1.8))
    b.append(T(284, 216, "link, slot lost"))

    # arrows into the belief
    b.append(arrow([(124, 220), (124, 241)]))
    b.append(T(132, 236, "own scans"))
    b.append(arrow([(300, 220), (300, 241)]))
    b.append(T(308, 236, "delivered records"))

    # Row B: particle belief
    b.append(rect(8, 241, 472, 92, fill="#FAFAFA", stroke="#444444", rx=6))
    b.append(T(16, 259, "**Particle belief: 2048 particles per belief**"))
    b.append(rect(18, 267, 222, 58, fill=T_GREEN, stroke=GREEN, sw=1.3, rx=4))
    b.append(T(129, 288, "**local b_{i}, one per drone**", anchor="middle"))
    b.append(T(129, 311, "own + received records", anchor="middle"))
    b.append(rect(248, 267, 222, 58, fill=T_BLUE, stroke=BLUE, sw=1.3, rx=4))
    b.append(T(359, 288, "**global b*, all records**", anchor="middle"))
    b.append(T(359, 311, "never the true target", anchor="middle"))
    b.append(arrow([(129, 325), (129, 354)]))
    b.append(arrow([(359, 325), (359, 354)]))

    # Row C: actor and critic
    b.append(rect(18, 354, 222, 60, fill="#FFFFFF", stroke=GREEN, sw=2, rx=4))
    b.append(T(129, 377, "**shared actor π(a_{i} | b_{i})**", anchor="middle"))
    b.append(T(129, 400, "CNN, decentralised", anchor="middle"))
    b.append(rect(248, 354, 222, 60, fill="#FFFFFF", stroke=BLUE, sw=2, rx=4))
    b.append(T(359, 377, "**central critic V(b*)**", anchor="middle"))
    b.append(T(359, 400, "G2: V(s, i), drone ID", anchor="middle"))
    b.append(arrow([(359, 414), (359, 442)]))
    b.append(T(367, 432, "values"))
    b.append(arrow([(129, 442), (129, 414)]))
    b.append(T(137, 432, "PPO update"))

    # q_t from the global belief (right channel)
    b.append(arrow([(470, 296), (490, 296), (490, 490), (480, 490)]))
    b.append(T(486, 384, "q_{t}", anchor="end"))

    # Row D: advantage with G1 / G2
    b.append(rect(8, 442, 472, 102, fill="#FAFAFA", stroke="#444444", rx=6))
    b.append(T(16, 460, "**Advantage (GAE) and PPO loss**"))
    b.append(rect(18, 468, 222, 68, fill=T_ORANGE, stroke="#9A6200", sw=1.8, rx=4))
    b.append(T(26, 486, "**G1**  reward q_{t} − c"))
    b.append(T(26, 505, "discount γ(1 − q_{t})"))
    b.append(T(26, 524, "weight s_{t} = Π_{k<t}(1 − q_{k})"))
    b.append(rect(248, 468, 222, 68, fill=T_PURPLE, stroke="#8E3F6E", sw=1.8, rx=4, dash="6,3"))
    b.append(T(256, 486, "**G2**  r_{i} = q_{t} − c + w D_{i}"))
    b.append(T(256, 505, "D_{i} = q_{t} − q_{t}^{−i}"))
    b.append(T(256, 524, "q^{−i}: without i's scan"))
    b.append("</g>")
    return svg(W, H, b, "fig:overview. System overview, one IEEE column wide.")


# ---------------------------------------------------------------------------
# Illustrative mission for fig:g1 (not data from a run).
T_STEPS = 40
T_DETECT = 31  # step of B4's lucky detection in this illustration
Q_ILLUSTRATIVE = [0, 0, 0, 0, 0.06, 0.08, 0, 0.05, 0.09, 0, 0.07, 0.11, 0, 0.04,
                  0.06, 0, 0.10, 0.05, 0, 0.03, 0.08, 0, 0.06, 0.04, 0, 0.09, 0.05,
                  0, 0.03, 0.07, 0, 0.05, 0.04, 0, 0.06, 0.03, 0, 0.04, 0.05, 0, 0.03]
GAMMA = 0.995


def g1_reward():
    W, H = 500, 400
    x0, x1 = 64, 486
    dx = (x1 - x0) / T_STEPS
    X = lambda t: x0 + t * dx  # noqa: E731
    b = []

    # ---- Panel A: B4 sampled reward
    ya0, ya1 = 118, 46  # value 0, value 1
    b.append(T(8, 20, "**B4, sampled:** reward 1[detected] − c"))
    b.append(line(x0, ya0, x1, ya0, INK, 0.8))
    b.append(line(x0, ya0, x0, ya1 - 6, INK, 0.8))
    for v, y in [(0, ya0), (1, ya1)]:
        b.append(line(x0 - 4, y, x0, y, INK, 0.8))
        b.append(T(x0 - 7, y + 5, str(v), anchor="end"))
    b.append(rect(X(T_DETECT) + 6, ya1 - 6, x1 - X(T_DETECT) - 6, ya0 - ya1 + 6,
                  fill="#EEEEEE", stroke="none"))
    b.append(T((X(T_DETECT) + 6 + x1) / 2, (ya0 + ya1) / 2 + 2, "episode", anchor="middle", fill="#555555"))
    b.append(T((X(T_DETECT) + 6 + x1) / 2, (ya0 + ya1) / 2 + 20, "over", anchor="middle", fill="#555555"))
    for t in range(T_DETECT):
        b.append(circle(X(t), ya0, 2.0, fill="#555555"))
    b.append(rect(X(T_DETECT) - 3.5, ya1, 7, ya0 - ya1, fill=BLUE, stroke=INK, sw=0.6))
    b.append(T(X(T_DETECT) - 10, ya1 + 12, "+1: lucky detection,", anchor="end"))
    b.append(T(X(T_DETECT) - 10, ya1 + 30, "episode ends", anchor="end"))
    b.append(T(X(T_DETECT) - 10, ya0 - 12, "zeros (−c not drawn)", anchor="end", fill="#555555"))

    # ---- banner
    b.append(rect(118, 136, 314, 26, fill="#FFFFFF", stroke=INK, sw=1.0, rx=13))
    b.append(T(275, 154, "**same expected return, less variance**", anchor="middle"))

    # ---- Panel B: G1 expected quantities (training rollout does not stop)
    b.append(T(8, 186, "**G1, expected:** training rollout does not stop"))
    q = Q_ILLUSTRATIVE
    s, sv = [], 1.0
    for t in range(T_STEPS + 1):
        s.append(sv)
        sv *= 1 - q[t]
    disc = [GAMMA * (1 - qt) for qt in q]
    # B1: q_t on its own scale (0 to 0.12)
    yq0, yq1, qmax = 248, 200, 0.12
    Yq = lambda v: yq0 - v / qmax * (yq0 - yq1)  # noqa: E731
    b.append(line(x0, yq0, x1, yq0, INK, 0.8))
    b.append(line(x0, yq0, x0, yq1, INK, 0.8))
    for v in (0, 0.1):
        b.append(line(x0 - 4, Yq(v), x0, Yq(v), INK, 0.8))
        b.append(T(x0 - 7, Yq(v) + 5, f"{v:g}", anchor="end"))
    for t in range(T_STEPS + 1):
        if q[t] > 0:
            b.append(rect(X(t) - 3.5, Yq(q[t]), 7, Yq(0) - Yq(q[t]),
                          fill=ORANGE, stroke="#7A4E00", sw=0.6))
    b.append(T(x0 + 6, yq1 + 14, "q_{t}", fill="#7A4E00", bold=True))
    # B2: survival and discount on 0..1
    ys0, ys1 = 352, 266
    Y = lambda v: ys0 - v * (ys0 - ys1)  # noqa: E731
    b.append(line(x0, ys0, x1, ys0, INK, 0.8))
    b.append(line(x0, ys0, x0, ys1 - 4, INK, 0.8))
    for v in (0, 0.5, 1):
        b.append(line(x0 - 4, Y(v), x0, Y(v), INK, 0.8))
        b.append(T(x0 - 7, Y(v) + 5, f"{v:g}", anchor="end"))
    b.append(polyline([(X(t), Y(disc[t])) for t in range(T_STEPS + 1)], INK, 1.2, "4,2.5"))
    spts = []
    for t in range(T_STEPS + 1):
        spts += [(X(t), Y(s[t])), (X(min(t + 1, T_STEPS)), Y(s[t]))]
    b.append(polyline(spts, BLUE, 2.2))
    b.append(T(x1, Y(0.76), "discount γ(1 − q_{t})", anchor="end"))
    b.append(T(X(8), Y(0.1), "survival s_{t} = Π_{k<t}(1 − q_{k})",
               fill=BLUE, bold=True))
    # x axis
    for t in range(0, T_STEPS + 1, 10):
        b.append(line(X(t), ys0, X(t), ys0 + 4, INK, 0.8))
        b.append(T(X(t), ys0 + 19, str(t), anchor="middle"))
    b.append(T((x0 + x1) / 2, 392, "step t (0.5 s each; illustrative mission)", anchor="middle"))
    return svg(W, H, b, "fig:g1. Sampled vs expected reward in one illustrative mission.")


# ---------------------------------------------------------------------------
def protocol():
    W, H = 500, 512
    b = []
    # Row 0: seed splits
    b.append(T(8, 18, "**Mission seed splits** (disjoint ranges)"))
    b.append(rect(8, 26, 196, 32, fill=T_BLUE, stroke=BLUE, sw=1.3))
    b.append(T(106, 47, "train", anchor="middle"))
    b.append(rect(208, 26, 150, 32, fill=T_ORANGE, stroke="#9A6200", sw=1.3))
    b.append(T(283, 47, "validation", anchor="middle"))
    b.append(rect(362, 26, 130, 32, fill="#FFFFFF", stroke="#888888", sw=1.3, dash="4,3"))
    b.append(T(427, 47, "test: unused", anchor="middle", fill="#666666"))

    # Row 1: training
    b.append(arrow([(106, 58), (106, 82)]))
    b.append(rect(8, 82, 232, 76, fill="#FFFFFF", stroke=BLUE, sw=1.8, rx=5))
    b.append(T(16, 101, "**Training**, per method"))
    b.append(T(16, 121, "4 seeds (0–3)"))
    b.append(T(16, 141, "2e6 joint steps → final.pt"))
    b.append(T(252, 101, "same code, seeds, budget", fill="#555555"))
    b.append(T(252, 121, "and evaluation missions", fill="#555555"))
    b.append(T(252, 141, "for every method", fill="#555555"))
    # validation -> evaluation (right channel), training -> evaluation
    b.append(arrow([(283, 58), (283, 70), (480, 70), (480, 182)]))
    b.append(T(474, 168, "1000 missions", anchor="end"))
    b.append(arrow([(124, 158), (124, 182)]))
    b.append(T(132, 176, "4 policies"))

    # Row 2: crossed evaluation grid
    b.append(rect(8, 182, 484, 158, fill="#FAFAFA", stroke="#444444", rx=6))
    b.append(T(16, 200, "**Evaluation**: every mission × every radio"))
    radios = ["reliable", "scattered", "burst5", "burst25", "off"]
    gx, gy, cw, ch = 104, 230, 20, 16
    b.append(T(gx, gy - 6, "mission 1, 2, 3, …, 1000", fill="#555555"))
    cols = [0, 1, 2, 3, 4, 5, None, 7]
    for r, name in enumerate(radios):
        y = gy + r * (ch + 5)
        b.append(T(gx - 8, y + 13, name, anchor="end"))
        for c, kind in enumerate(cols):
            x = gx + c * (cw + 3)
            if kind is None:
                b.append(T(x + cw / 2, y + 12, "…", anchor="middle"))
            else:
                b.append(rect(x, y, cw, ch, fill=ORANGE, stroke="#7A4E00", sw=0.5, opacity=0.55))
    tx = gx + len(cols) * (cw + 3) + 14
    for k, s in enumerate(["same 1000", "missions under", "all 5 radios;", "sampled actions"]):
        b.append(T(tx, gy + 16 + 21 * k, s))

    # Row 3: bootstrap
    b.append(arrow([(250, 340), (250, 362)]))
    b.append(rect(8, 362, 484, 62, fill="#FFFFFF", stroke="#444444", sw=1.2, rx=5))
    b.append(T(16, 381, "**Two-level bootstrap**, 10,000 resamples"))
    b.append(T(16, 401, "1) resample seeds, 2) resample missions"))
    b.append(T(16, 419, "as clusters → 95% interval of the difference"))

    # Row 4: claim rule
    b.append(arrow([(250, 424), (250, 446)]))
    b.append(rect(8, 446, 484, 60, fill=T_ORANGE, stroke="#9A6200", sw=2.0, rx=5))
    b.append(T(16, 465, "**Gain claim** only if both hold:"))
    b.append(T(16, 484, "• 95% interval entirely on the improving side"))
    b.append(T(16, 502, "• all seeds agree: 4/4 (⌈0.8 n⌉ for n = 4)"))
    return svg(W, H, b, "fig:protocol. Training and evaluation protocol.")


if __name__ == "__main__":
    for name, fn in [("overview", overview), ("g1_reward", g1_reward), ("protocol", protocol)]:
        (HERE / f"{name}.svg").write_text(fn(), encoding="utf-8", newline="\n")
        print("wrote", name + ".svg")
