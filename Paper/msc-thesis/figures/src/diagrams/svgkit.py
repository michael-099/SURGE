"""Small SVG toolkit for the FROST diagrams: Latin Modern fonts (measured with fontTools and embedded as subsets),
a LaTeX-like label markup, drawing primitives that record their bounding boxes, and layout checks.

Units are PostScript points (1/72 in). A figure drawn W points wide is inserted into the thesis at the same width, so
the font sizes used here are the printed sizes.
"""
from __future__ import annotations

import base64
import contextlib
import html
import io
import math
import os
import string
from dataclasses import dataclass
from pathlib import Path

from fontTools import subset as ftsubset
from fontTools.ttLib import TTFont

# ------------------------------------------------------------------------------------------------ fonts
FONT_FILES = {"sans": "lmsans10-regular.otf", "bold": "lmsans10-bold.otf", "math": "latinmodern-math.otf"}
FONT_SUBDIRS = ["lm", "lm-math", "."]
CSS_FAMILY = {  # the embedded subset first, then installed fonts, then generic fallbacks
    "sans": "'FROST LM Sans', 'Latin Modern Sans', 'LM Sans 10', Helvetica, Arial, sans-serif",
    "bold": "'FROST LM Sans Bold', 'Latin Modern Sans', 'LM Sans 10', Helvetica, Arial, sans-serif",
    "math": "'FROST LM Math', 'Latin Modern Math', 'Cambria Math', 'STIX Two Math', serif",
}
EMBED_NAME = {"sans": "FROST LM Sans", "bold": "FROST LM Sans Bold", "math": "FROST LM Math"}
CSS_CLASS = {"sans": "s", "bold": "b", "math": "m"}


def font_dirs() -> list[Path]:
    """Where the Latin Modern OpenType fonts are looked for: $FROST_FONT_DIR, then MiKTeX and TeX Live trees."""
    roots = [Path(os.environ["FROST_FONT_DIR"])] if os.environ.get("FROST_FONT_DIR") else []
    roots += [Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public",
              Path("C:/Program Files/MiKTeX/fonts/opentype/public"),
              Path("/usr/share/texmf/fonts/opentype/public"), Path("/usr/share/texlive/texmf-dist/fonts/opentype/public")]
    for base in (Path("C:/texlive"), Path("/usr/local/texlive")):
        if base.exists():
            roots += sorted(base.glob("*/texmf-dist/fonts/opentype/public"))
    return roots


def find_font(name: str) -> Path:
    for r in font_dirs():
        for sub in FONT_SUBDIRS:
            p = r / sub / name
            if p.exists():
                return p
    raise FileNotFoundError(f"{name} not found; install the TeX packages lm and lm-math or set FROST_FONT_DIR")


class Font:
    def __init__(self, key: str):
        self.key = key
        self.path = find_font(FONT_FILES[key])
        self.tt = TTFont(str(self.path))
        self.cmap = self.tt.getBestCmap()
        self.upm = self.tt["head"].unitsPerEm
        self.hmtx = self.tt["hmtx"].metrics
        self.used: set[str] = set()

    def has(self, ch: str) -> bool:
        return ord(ch) in self.cmap

    def adv(self, ch: str) -> float:
        return self.hmtx[self.cmap[ord(ch)]][0] / self.upm

    def embed_css(self) -> str:
        """@font-face rule with a WOFF subset: the glyphs used plus printable ASCII, so that labels stay editable."""
        keep = ({ord(c) for c in self.used} | set(range(0x20, 0x7F))) & set(self.cmap)
        opts = ftsubset.Options()
        opts.flavor = "woff"
        opts.layout_features = ["*"]
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        opts.drop_tables += ["MATH"]
        f = TTFont(str(self.path))
        sub = ftsubset.Subsetter(opts)
        sub.populate(unicodes=sorted(keep))
        sub.subset(f)
        _cff_to_truetype(f)  # PDF printers embed TrueType outlines as TrueType fonts (CFF would become Type 3)
        buf = io.BytesIO()
        f.flavor = "woff"
        f.save(buf)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"@font-face{{font-family:'{EMBED_NAME[self.key]}';src:url(data:font/woff;base64,{b64}) format('woff');}}"


def _cff_to_truetype(font: TTFont, max_err: float = 0.5):
    """Replace the CFF outlines of an OpenType font by quadratic TrueType outlines (after fontTools' otf2ttf)."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import newTable

    if "CFF " not in font:
        return
    order = font.getGlyphOrder()
    gs = font.getGlyphSet()
    glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, max_err, reverse_direction=True))
        glyphs[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = glyphs
    del font["CFF "]
    if "VORG" in font:
        del font["VORG"]
    glyf.compile(font)
    hmtx = font["hmtx"]
    for name, g in glyf.glyphs.items():
        if hasattr(g, "xMin"):
            hmtx[name] = (hmtx[name][0], g.xMin)
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions"):
        setattr(maxp, k, 1 if k == "maxZones" else 0)
    maxp.maxComponentElements = 0
    maxp.compile(font)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font["head"].glyphDataFormat = 0
    font.sfntVersion = "\000\001\000\000"


# ------------------------------------------------------------------------------------------------ label markup
ITAL = {c: chr(0x1D434 + i) for i, c in enumerate(string.ascii_uppercase)}
ITAL.update({c: chr(0x1D44E + i) for i, c in enumerate(string.ascii_lowercase)})
ITAL["h"] = "\u210E"  # the math italic h lives in the letterlike block
SCRIPT = {c: chr(0x1D49C + i) for i, c in enumerate(string.ascii_uppercase)}
SCRIPT.update({"B": "\u212C", "E": "\u2130", "F": "\u2131", "H": "\u210B", "I": "\u2110", "L": "\u2112",
               "M": "\u2133", "R": "\u211B"})
GREEK = {"alpha": 0x1D6FC, "beta": 0x1D6FD, "gamma": 0x1D6FE, "delta": 0x1D6FF, "epsilon": 0x1D716, "theta": 0x1D703,
         "lambda": 0x1D706, "mu": 0x1D707, "pi": 0x1D70B, "sigma": 0x1D70E, "tau": 0x1D70F, "phi": 0x1D719,
         "varphi": 0x1D711, "omega": 0x1D714}
SYMBOLS = {"times": "\u00D7", "uparrow": "\u2191", "downarrow": "\u2193", "to": "\u2192", "rightarrow": "\u2192",
           "leftarrow": "\u2190", "oplus": "\u2295", "odot": "\u2299", "ell": "\u2113", "in": "\u2208",
           "cdot": "\u22C5", "dots": "\u2026", "ldots": "\u2026", "sum": "\u2211", "circ": "\u2218",
           "approx": "\u2248", "le": "\u2264", "ge": "\u2265", "infty": "\u221E", "lfloor": "\u230A",
           "rfloor": "\u230B", "lbrace": "{", "rbrace": "}", "|": "\u2016", "{": "{", "}": "}"}
BB = {"R": "\u211D", "N": "\u2115"}
FUNCS = {"log", "exp", "max", "min", "softmax", "diag", "Gauss", "upsample", "normalise"}
BIN = set("+\u2212\u00D7\u2295\u22C5\u2218\u2299")
REL = set("=\u2208\u2192\u2190\u2248\u2264\u2265")
MED, THICK, THIN = 4 / 18, 5 / 18, 3 / 18


@dataclass
class Run:
    text: str
    font: str              # "sans" | "bold" | "math"
    scale: float = 1.0     # relative to the base size
    shift: float = 0.0     # baseline shift in em of the base size, positive = down
    dx: float = 0.0        # space before the run, em of the base size
    sgroup: int = 0        # index of the sub/superscript the run belongs to (0 = base line)
    back: int = 0          # if set: start at the x of script group `back` (sub- and superscript stacked)
    accent: str = ""       # accent drawn over the last glyph of the run


class _MathParser:
    def __init__(self):
        self.out: list[Run] = []
        self.ngroups = 0

    def parse(self, src: str, scale: float = 1.0, shift: float = 0.0, script: bool = False, sgroup: int = 0):
        i, n = 0, len(src)
        prev = None             # TeX atom class of the previous atom
        last_script = None      # (kind "_" or "^", group id) of a script that just ended

        def emit(text: str, kind: str = "ord", font: str = "math"):
            nonlocal prev, last_script
            if kind == "bin" and prev in (None, "bin", "rel", "open", "punct", "op"):
                kind = "ord"    # unary minus etc.
            dx = 0.0
            if not script and prev is not None:
                if kind == "bin" or prev == "bin":
                    dx = MED
                elif (kind == "rel") != (prev == "rel"):
                    dx = THICK
                elif prev == "punct":
                    dx = THIN
                elif prev == "op" and kind == "ord":
                    dx = THIN
            o = self.out
            if (o and o[-1].font == font and o[-1].scale == scale and o[-1].shift == shift and o[-1].sgroup == sgroup
                    and dx == 0 and not o[-1].accent):
                o[-1].text += text
            else:
                o.append(Run(text, font, scale, shift, dx * scale, sgroup))
            prev = kind
            last_script = None

        def group(j: int) -> tuple[str, int]:
            if src[j] == "{":
                depth = 0
                for k in range(j, n):
                    depth += src[k] == "{"
                    depth -= src[k] == "}"
                    if depth == 0:
                        return src[j + 1:k], k + 1
                raise ValueError(f"unbalanced braces in {src!r}")
            if src[j] == "\\":
                k = j + 1
                while k < n and src[k].isalpha():
                    k += 1
                return src[j:k], k
            return src[j], j + 1

        while i < n:
            c = src[i]
            if c == " ":
                i += 1
                continue
            if c == "{":  # a braced group is one ordinary atom, as in TeX (2{,}048)
                body, i = group(i)
                n0 = len(self.out)
                self.parse(body, scale, shift, True, sgroup)
                if len(self.out) > n0 and not script and prev is not None:
                    gap = MED if prev == "bin" else THICK if prev == "rel" else THIN if prev in ("punct", "op") else 0
                    self.out[n0].dx += gap * scale
                prev, last_script = "ord", None
                continue
            if c in "_^":
                body, i = group(i + 1)
                self.ngroups += 1
                gid = self.ngroups
                start = len(self.out)
                sh = shift + (0.24 if c == "_" else -0.40) * scale
                self.parse(body, scale * 0.71, sh, True, gid)
                if last_script is not None and last_script[0] != c and start < len(self.out):
                    self.out[start].back = last_script[1]
                    last_script = None
                else:
                    last_script = (c, gid)
                prev = "ord"
                continue
            if c == "\\":
                k = i + 1
                if k < n and not src[k].isalpha():
                    sym, i = src[k], k + 1
                    if sym in ",; ":
                        self.out.append(Run("", "math", scale, shift, {",": THIN, ";": THICK, " ": 0.33}[sym] * scale,
                                            sgroup))
                    else:
                        emit(SYMBOLS.get(sym, sym), "open" if sym == "{" else "ord")
                    continue
                while k < n and src[k].isalpha():
                    k += 1
                cmd, i = src[i + 1:k], k
                if cmd in ("mathcal", "mathrm", "hat", "text", "mathbb"):
                    body, i = group(i)
                    if cmd == "mathcal":
                        emit("".join(SCRIPT.get(ch, ch) for ch in body))
                    elif cmd == "mathrm":
                        emit(body.replace("-", "\u2212"))
                    elif cmd == "text":
                        emit(body, font="sans")
                    elif cmd == "mathbb":
                        emit("".join(BB.get(ch, ch) for ch in body))
                    else:
                        n0 = len(self.out)
                        self.parse(body, scale, shift, script, sgroup)
                        if len(self.out) > n0:
                            self.out[-1].accent = "\u02C6"
                        prev = "ord"
                    continue
                if cmd in GREEK:
                    emit(chr(GREEK[cmd]))
                elif cmd in FUNCS:
                    emit(cmd, "op")
                elif cmd in SYMBOLS:
                    s = SYMBOLS[cmd]
                    emit(s, "bin" if s in BIN else "rel" if s in REL else "ord")
                else:
                    raise ValueError(f"unknown command \\{cmd} in {src!r}")
                continue
            if c.isalpha():
                emit(ITAL[c])
            elif c.isdigit() or c == ".":
                emit(c)
            elif c == "-":
                emit("\u2212", "bin")
            elif c == "+":
                emit(c, "bin")
            elif c in "=<>":
                emit(c, "rel")
            elif c in "([":
                emit(c, "open")
            elif c in ",;":
                emit(c, "punct")
            elif c == "'":
                emit("\u2032")
            else:
                emit(c, "bin" if c in BIN else "rel" if c in REL else "ord")
            i += 1


def parse(label: str, base: str = "sans") -> list[Run]:
    """Text with $...$ math into runs. Text outside math uses `base` ("sans" or "bold")."""
    parts = label.split("$")
    if len(parts) % 2 == 0:
        raise ValueError(f"unbalanced $ in {label!r}")
    runs: list[Run] = []
    for k, p in enumerate(parts):
        if not p:
            continue
        if k % 2 == 0:
            runs.append(Run(p, base))
        else:
            mp = _MathParser()
            mp.parse(p)
            off = max([r.sgroup for r in runs] + [0])
            for r in mp.out:  # keep script-group ids unique across math segments
                if r.sgroup:
                    r.sgroup += off
                if r.back:
                    r.back += off
            runs += mp.out
    return runs


# ------------------------------------------------------------------------------------------------ geometry
@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def l(self): return self.x

    @property
    def r(self): return self.x + self.w

    @property
    def t(self): return self.y

    @property
    def b(self): return self.y + self.h

    @property
    def cx(self): return self.x + self.w / 2

    @property
    def cy(self): return self.y + self.h / 2

    def inter(self, o: "Rect", tol: float = 0.0) -> bool:
        return self.l < o.r - tol and o.l < self.r - tol and self.t < o.b - tol and o.t < self.b - tol

    def contains(self, o: "Rect", tol: float = 0.3) -> bool:
        return o.l >= self.l - tol and o.r <= self.r + tol and o.t >= self.t - tol and o.b <= self.b + tol

    def __repr__(self):
        return f"Rect({self.x:.1f}, {self.y:.1f}, {self.w:.1f}, {self.h:.1f})"


def seg_hits_rect(p, q, r: Rect, pad: float = 0.0) -> bool:
    """Whether the segment p-q passes through the rectangle grown by pad (Liang-Barsky clipping)."""
    x0, y0 = p
    dx, dy = q[0] - x0, q[1] - y0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - (r.l - pad)), (dx, (r.r + pad) - x0), (-dy, y0 - (r.t - pad)), (dy, (r.b + pad) - y0)):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    return t0 < t1 - 1e-9


def esc(s: str) -> str:
    return html.escape(s, quote=True)


# ------------------------------------------------------------------------------------------------ canvas
@dataclass
class Item:
    kind: str            # "shape" | "text" | "line" | "panel" | "image"
    gid: str
    rect: Rect | None = None
    pts: list | None = None
    solid: bool = True   # takes part in the overlap check


class Canvas:
    def __init__(self, w: float, h: float, fonts: dict[str, Font], title: str, desc: str):
        self.w, self.h = w, h
        self.fonts = fonts
        self.title, self.desc = title, desc
        self.layers: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
        self.items: list[Item] = []
        self._stack: list[tuple[str, int, list[str], dict]] = []
        self.warnings: list[str] = []
        self.allow: set = set()  # pairs of group ids allowed to overlap (by design)

    # ------------------------------------------------------------------ grouping
    @contextlib.contextmanager
    def group(self, gid: str, layer: int = 2, **attrs):
        """Everything drawn inside, in drawing order, goes into one <g id=gid>. Layers: 0 panels, 1 connections,
        2 components, 3 annotations; a later layer is drawn on top."""
        buf: list[str] = []
        self._stack.append((gid, layer, buf, attrs))
        try:
            yield
        finally:
            self._stack.pop()
            extra = "".join(f' {k.replace("_", "-")}="{esc(str(v))}"' for k, v in attrs.items() if v is not None)
            self._emit(f'<g id="{esc(gid)}"{extra}>' + "".join(buf) + "</g>", layer)

    def _gid(self) -> str:
        return self._stack[-1][0] if self._stack else "_"

    def _emit(self, s: str, layer: int):
        if self._stack:
            self._stack[-1][2].append(s)
        else:
            self.layers[layer].append(s)

    # ------------------------------------------------------------------ text
    def runs(self, label: str, base: str = "sans") -> list[Run]:
        """Parsed runs, split wherever a glyph is missing from the run's font (it then comes from the other font)."""
        out: list[Run] = []
        for r in parse(label, base):
            if not r.text:
                out.append(r)
                continue
            first = True
            for ch in r.text:
                f = r.font
                if not self.fonts[f].has(ch):
                    f = "math" if f != "math" else "sans"
                    if not self.fonts[f].has(ch):
                        raise ValueError(f"no font has {ch!r} (U+{ord(ch):04X}) in {label!r}")
                if first or out[-1].font != f:
                    out.append(Run("", f, r.scale, r.shift, r.dx if first else 0.0, r.sgroup,
                                   r.back if first else 0))
                    first = False
                out[-1].text += ch
            out[-1].accent = r.accent
        return out

    def _width(self, r: Run, size: float) -> float:
        return sum(self.fonts[r.font].adv(ch) for ch in r.text) * size * r.scale

    def layout(self, runs: list[Run], size: float) -> tuple[list[tuple[Run, float, float]], float]:
        """[(run, dx in points before the run, x where its glyphs start)], total width."""
        x, xmax = 0.0, 0.0
        g_start: dict[int, float] = {}
        g_end: dict[int, float] = {}
        restore = None  # (group being stacked, x to resume at)
        out = []
        for r in runs:
            dx = r.dx * size
            if restore and r.sgroup != restore[0]:
                if x + dx < restore[1]:
                    dx = restore[1] - x
                restore = None
            if r.back:
                dx = g_start[r.back] - x
                restore = (r.sgroup, g_end[r.back])
            x += dx
            if r.sgroup and r.sgroup not in g_start:
                g_start[r.sgroup] = x
            out.append((r, dx, x))
            x += self._width(r, size)
            if r.sgroup:
                g_end[r.sgroup] = x
            xmax = max(xmax, x)
        return out, xmax

    def measure(self, label: str, size: float, base: str = "sans") -> float:
        return self.layout(self.runs(label, base), size)[1]

    def text(self, x: float, y: float, label: str, size: float, anchor: str = "middle", base: str = "sans",
             fill: str = "#1F2328", gid: str | None = None, solid: bool = True) -> Rect:
        """One line of text; (x, y) is the anchor point on the baseline. Returns its ink box (approximate)."""
        runs = self.runs(label, base)
        placed, width = self.layout(runs, size)
        x0 = x - width / 2 if anchor == "middle" else x - width if anchor == "end" else x
        parts, accents = [], []
        cur, pending, first_x = 0.0, 0.0, None
        for r, dx, xs in placed:
            pending += dx
            if not r.text:
                continue
            for ch in r.text:
                self.fonts[r.font].used.add(ch)
            a = f'<tspan class="{CSS_CLASS[r.font]}"'
            if abs(r.scale - 1) > 1e-6:
                a += f' font-size="{size * r.scale:.2f}"'
            if first_x is None:
                first_x = x0 + xs
            elif abs(pending) > 1e-6:
                a += f' dx="{pending:.2f}"'
            pending = 0.0
            if abs(r.shift - cur) > 1e-6:
                a += f' dy="{(r.shift - cur) * size:.2f}"'
                cur = r.shift
            parts.append(a + ">" + esc(r.text) + "</tspan>")
            if r.accent:
                w_last = self.fonts[r.font].adv(r.text[-1]) * size * r.scale
                end = x0 + xs + self._width(r, size)
                aw = self.fonts["math"].adv(r.accent) * size * r.scale
                self.fonts["math"].used.add(r.accent)
                ax = end - w_last / 2 - aw / 2 + 0.17 * size * r.scale  # italic: the top of the glyph leans right
                ay = y + r.shift * size - 0.16 * size * r.scale
                accents.append(f'<text x="{ax:.2f}" y="{ay:.2f}" font-size="{size * r.scale:.2f}" fill="{fill}">'
                               f'<tspan class="m">{esc(r.accent)}</tspan></text>')
        if first_x is None:
            first_x = x0
        s = f'<text x="{first_x:.2f}" y="{y:.2f}" font-size="{size:.2f}" fill="{fill}">' + "".join(parts) + "</text>"
        self._emit(s + "".join(accents), 3)
        lo = min([0.0] + [r.shift - (0.72 * r.scale - 0.72) for r in runs])
        hi = max([0.0] + [r.shift for r in runs])
        top = y - 0.72 * size + lo * size - (0.14 * size if accents else 0.0)
        rect = Rect(x0, top, width, (y + 0.21 * size + hi * size) - top)
        self.items.append(Item("text", gid or self._gid(), rect, solid=solid))
        return rect

    def text_c(self, x: float, cy: float, label: str, size: float, **kw) -> Rect:
        """Text whose cap band is centred on cy."""
        return self.text(x, cy + 0.345 * size, label, size, **kw)

    def lines(self, x: float, cy: float, labels: list[str], size: float, lead: float = 1.2, sizes=None, fills=None,
              bases=None, **kw) -> Rect:
        """Several lines (anchor as in text) whose block is vertically centred on cy."""
        sizes = sizes or [size] * len(labels)
        steps = [s * lead for s in sizes[:-1]]
        total = sum(steps) + 0.69 * sizes[-1]
        y = cy - total / 2 + 0.69 * sizes[0]
        rects = []
        for i, lab in enumerate(labels):
            kw2 = dict(kw)
            if fills:
                kw2["fill"] = fills[i]
            if bases:
                kw2["base"] = bases[i]
            rects.append(self.text(x, y, lab, sizes[i], **kw2))
            if i < len(steps):
                y += steps[i] if i + 1 >= len(sizes) else 0.5 * (sizes[i] + sizes[i + 1]) * lead
        l, t = min(r.l for r in rects), min(r.t for r in rects)
        return Rect(l, t, max(r.r for r in rects) - l, max(r.b for r in rects) - t)

    # ------------------------------------------------------------------ shapes
    def rect(self, x, y, w, h, fill="#FFFFFF", stroke="#2B2F36", sw=0.6, rx=2.0, dash=None, solid=True,
             layer=2, opacity=None) -> Rect:
        a = f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:.2f}" fill="{fill}"'
        a += f' stroke="{stroke}" stroke-width="{sw:.2f}"' if stroke != "none" else ' stroke="none"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' fill-opacity="{opacity}"'
        self._emit(a + "/>", layer)
        r = Rect(x, y, w, h)
        self.items.append(Item("shape" if solid else "panel", self._gid(), r, solid=solid))
        return r

    def circle(self, cx, cy, r, fill="#FFFFFF", stroke="#2B2F36", sw=0.6, dash=None) -> Rect:
        a = f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        self._emit(a + "/>", 2)
        rr = Rect(cx - r, cy - r, 2 * r, 2 * r)
        self.items.append(Item("shape", self._gid(), rr))
        return rr

    def poly(self, pts, fill, stroke="none", sw=0.5, close=True, record=True, layer=2):
        d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + (" Z" if close else "")
        a = f'<path d="{d}" fill="{fill}"'
        a += f' stroke="{stroke}" stroke-width="{sw:.2f}" stroke-linejoin="round"' if stroke != "none" else ""
        self._emit(a + "/>", layer)
        if record:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            self.items.append(Item("shape", self._gid(), Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))))

    def line(self, pts, stroke="#2B2F36", sw=0.7, dash=None, record=True, cap="butt", layer=1):
        d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        a = (f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw:.2f}" stroke-linejoin="round"'
             f' stroke-linecap="{cap}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        self._emit(a + "/>", layer)
        if record:
            self.items.append(Item("line", self._gid(), pts=[tuple(p) for p in pts]))

    def arrow(self, pts, color="#2B2F36", sw=0.7, dash=None, head=4.0, width=3.4):
        """Polyline with a filled arrowhead at the end (a polygon, so every renderer draws it alike)."""
        pts = [tuple(p) for p in pts]
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        L = math.hypot(x2 - x1, y2 - y1)
        if L < head + 1.0:
            self.warnings.append(f"{self._gid()}: last arrow segment is short ({L:.1f} pt)")
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        self.line(pts[:-1] + [(x2 - ux * head * 0.6, y2 - uy * head * 0.6)], stroke=color, sw=sw, dash=dash)
        self.items[-1].pts = pts
        bx, by = x2 - ux * head, y2 - uy * head
        px, py = -uy * width / 2, ux * width / 2
        notch = 0.2 * head
        self.poly([(x2, y2), (bx + px, by + py), (bx + ux * notch, by + uy * notch), (bx - px, by - py)], fill=color,
                  record=False, layer=1)

    def image(self, x, y, w, h, uri: str, stroke="#4B5563", sw=0.4) -> Rect:
        self._emit(f'<image x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" preserveAspectRatio="none" '
                   f'href="{uri}"/>', 2)
        if stroke:
            self._emit(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="none" '
                       f'stroke="{stroke}" stroke-width="{sw:.2f}"/>', 2)
        r = Rect(x, y, w, h)
        self.items.append(Item("image", self._gid(), r))
        return r

    def raw(self, s: str, layer: int = 2):
        """Literal SVG (not recorded for the layout checks)."""
        self._emit(s, layer)

    # ------------------------------------------------------------------ checks
    def check(self, allow: set | None = None) -> list[str]:
        """Overlaps between elements of different groups: shapes or texts that intersect, lines that cross a shape
        or a text, and anything outside the canvas. A shape inside another shape is allowed (a chip in a panel)."""
        allow = (allow or set()) | self.allow
        probs = list(self.warnings)
        solid = [it for it in self.items if it.kind in ("shape", "text", "image") and it.solid]

        def related(a: str, b: str) -> bool:
            return (a == b or a.startswith(b + ".") or b.startswith(a + ".") or frozenset((a, b)) in allow
                    or any(a.startswith(x) and b.startswith(y) or a.startswith(y) and b.startswith(x)
                           for x, y in (tuple(s) for s in allow if len(s) == 2)))

        for i in range(len(solid)):
            for j in range(i + 1, len(solid)):
                a, b = solid[i], solid[j]
                if related(a.gid, b.gid) or not a.rect.inter(b.rect, tol=0.15):
                    continue
                if "text" not in (a.kind, b.kind) and (a.rect.contains(b.rect) or b.rect.contains(a.rect)):
                    continue
                probs.append(f"overlap: {a.gid} ({a.kind}) x {b.gid} ({b.kind})")
        for ln in [it for it in self.items if it.kind == "line"]:
            for it in solid:
                if related(ln.gid, it.gid):
                    continue
                pad = 0.5 if it.kind == "text" else -0.8
                if any(seg_hits_rect(p, q, it.rect, pad) for p, q in zip(ln.pts[:-1], ln.pts[1:])):
                    probs.append(f"line {ln.gid} crosses {it.gid} ({it.kind})")
        for it in solid:
            r = it.rect
            if r.l < -0.3 or r.t < -0.3 or r.r > self.w + 0.3 or r.b > self.h + 0.3:
                probs.append(f"outside the canvas: {it.gid} ({it.kind}) {r}")
        return probs

    # ------------------------------------------------------------------ output
    def svg(self) -> str:
        css = "\n".join(f.embed_css() for f in self.fonts.values() if f.used)
        css += ("\ntext{font-kerning:none;font-variant-ligatures:none;font-synthesis:none;white-space:pre;}"
                + "".join(f"\n.{CSS_CLASS[k]}{{font-family:{CSS_FAMILY[k]};}}" for k in CSS_FAMILY))
        body = "\n".join("\n".join(self.layers[k]) for k in sorted(self.layers))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w:.2f}pt" height="{self.h:.2f}pt" '
                f'viewBox="0 0 {self.w:.2f} {self.h:.2f}" role="img" aria-labelledby="title desc">\n'
                f'<title id="title">{esc(self.title)}</title>\n<desc id="desc">{esc(self.desc)}</desc>\n'
                f'<defs><style>\n{css}\n</style></defs>\n'
                f'<rect id="background" width="{self.w:.2f}" height="{self.h:.2f}" fill="#FFFFFF"/>\n'
                f"{body}\n</svg>\n")
