"""Convert the SVG figure sources in this folder to PDF (svglib + reportlab).

The SVGs use the DejaVu Sans font (shipped with matplotlib) so Greek letters,
subscripts and math symbols render; the font is embedded in the PDF.

Run:  .venv\\Scripts\\python.exe paper\\figures\\svg_to_pdf.py [preview_dir]
If preview_dir is given, a PNG rendering of each converted drawing is written
there for visual checking.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
from reportlab.graphics import renderPDF
from svglib.fonts import register_font
from svglib.svglib import svg2rlg

HERE = Path(__file__).resolve().parent
FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"

register_font("DejaVu Sans", str(FONT_DIR / "DejaVuSans.ttf"))
register_font("DejaVu Sans", str(FONT_DIR / "DejaVuSans-Bold.ttf"), weight="bold")
register_font("DejaVu Sans", str(FONT_DIR / "DejaVuSans-Oblique.ttf"), style="italic")
register_font("DejaVu Sans", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf"),
              weight="bold", style="italic")

NAMES = ["overview", "g1_reward", "protocol"]


def main(preview_dir: str | None = None) -> None:
    for name in NAMES:
        src = HERE / f"{name}.svg"
        drawing = svg2rlg(str(src))
        if drawing is None:
            raise RuntimeError(f"svglib could not parse {src}")
        out = HERE / f"{name}.pdf"
        renderPDF.drawToFile(drawing, str(out))
        print(f"{src.name} -> {out.name}  ({drawing.width:.0f} x {drawing.height:.0f} pt)")
        if preview_dir:
            from reportlab.graphics import renderPM
            os.makedirs(preview_dir, exist_ok=True)
            renderPM.drawToFile(drawing, os.path.join(preview_dir, f"{name}.png"),
                                fmt="PNG", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
