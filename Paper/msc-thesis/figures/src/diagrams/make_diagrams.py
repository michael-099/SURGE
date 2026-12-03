"""Architecture diagrams of FROST for the thesis (Chapter 4), generated from frost_architecture.yaml.

    python make_diagrams.py                   # SVG and PDF of every figure (the PDF is printed by Chrome or Edge)
    python make_diagrams.py --figs main       # one figure
    python make_diagrams.py --no-pdf          # SVG only
    python make_diagrams.py --png 300         # also PNG previews (needs pdftoppm)
    python make_diagrams.py --refresh-assets  # re-extract the example frames and map (needs DHF1K and runs/thesis)

Outputs: figures/svg/frost_<fig>.svg (editable: every component is a <g> named after its id in the specification,
text is text, and the Latin Modern fonts are embedded as subsets) and figures/frost_<fig>.pdf for \\includegraphics.
Each figure is drawn at its printed width, 439.4 pt = 15.5 cm, the text width of the thesis, so the font sizes in the
code are the printed sizes.

The script draws only the nodes and edges that the specification lists for a figure, and it stops if one of them is
not drawn. It also reports overlapping elements and connections that cross a component (svgkit.Canvas.check);
--strict turns these reports into a failure.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import svgkit as K  # noqa: E402
from common import HERE as _H, THESIS, Spec, refresh_assets  # noqa: E402,F401
import fig_main  # noqa: E402

FIGS = {"main": fig_main.build}
try:  # the decomposition figures, when present
    import fig_modules  # noqa: E402
    FIGS["modules"] = fig_modules.build
except ImportError:
    pass
try:
    import fig_temporal  # noqa: E402
    FIGS["temporal"] = fig_temporal.build
except ImportError:
    pass


def browser() -> str:
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              shutil.which("chromium") or "", shutil.which("google-chrome") or "", shutil.which("chrome") or ""):
        if p and Path(p).exists():
            return p
    raise FileNotFoundError("no Chrome or Edge found for the PDF export")


def to_pdf(svg: str, w: float, h: float, pdf: Path):
    """Print the SVG to a one-page PDF of exactly w x h points (vector; text stays text)."""
    with tempfile.TemporaryDirectory() as td:
        page = Path(td) / "page.html"
        page.write_text("<!doctype html><html><head><meta charset='utf-8'><style>"
                        f"@page{{size:{w:.2f}pt {h:.2f}pt;margin:0}}html,body{{margin:0;padding:0;overflow:hidden}}"
                        f"svg{{display:block}}</style></head><body>{svg}</body></html>", encoding="utf-8")
        out = Path(td) / "out.pdf"
        subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                        "--disable-extensions", f"--user-data-dir={Path(td) / 'profile'}",
                        "--virtual-time-budget=4000", f"--print-to-pdf={out}", page.as_uri()],
                       check=True, capture_output=True, timeout=180)
        from pypdf import PdfReader
        r = PdfReader(str(out))
        if len(r.pages) != 1:
            raise RuntimeError(f"{pdf.name}: {len(r.pages)} pages")
        box = r.pages[0].mediabox
        if abs(float(box.width) - w) > 1 or abs(float(box.height) - h) > 1:
            raise RuntimeError(f"{pdf.name}: page {box.width} x {box.height}, expected {w} x {h}")
        shutil.copyfile(out, pdf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs", default=",".join(FIGS))
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--png", type=int, default=0, help="also write PNG previews at this resolution (dpi)")
    ap.add_argument("--refresh-assets", action="store_true")
    ap.add_argument("--svg-dir", default=str(THESIS / "figures" / "svg"))
    ap.add_argument("--pdf-dir", default=str(THESIS / "figures"))
    ap.add_argument("--strict", action="store_true", help="fail on layout warnings")
    a = ap.parse_args()
    if a.refresh_assets:
        refresh_assets()
    spec = Spec(HERE / "frost_architecture.yaml")
    bad = 0
    for name in a.figs.split(","):
        fonts = {k: K.Font(k) for k in ("sans", "bold", "math")}
        cv = FIGS[name](spec, fonts)
        missing = spec.missing()
        if missing:
            raise RuntimeError(f"{name}: specification items not drawn: {missing}")
        probs = cv.check()
        for p in probs:
            print(f"[{name}] {p}")
        bad += len(probs)
        svg = cv.svg()
        Path(a.svg_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.svg_dir) / f"frost_{name}.svg").write_text(svg, encoding="utf-8")
        if not a.no_pdf:
            pdf = Path(a.pdf_dir) / f"frost_{name}.pdf"
            to_pdf(svg, cv.w, cv.h, pdf)
            if a.png:
                subprocess.run(["pdftoppm", "-r", str(a.png), "-png", "-singlefile", str(pdf),
                                str(Path(a.svg_dir) / f"frost_{name}")], check=True)
        print(f"{name}: {len(spec.drawn)} specification items drawn, {len(probs)} layout warnings, "
              f"{cv.w:.1f} x {cv.h:.1f} pt")
    if a.strict and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
