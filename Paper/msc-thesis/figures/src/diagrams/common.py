"""Shared pieces of the FROST diagrams: the specification, colours and sizes, example images, and drawing helpers
that name every component after its id in the specification."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import yaml

import svgkit as K

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[2]          # Paper/msc-thesis
REPO = THESIS.parents[1]          # repository root
TEXTWIDTH = 439.4                 # pt; A4 with 3 cm and 2.5 cm margins (preamble.tex)

INK, MUTED, LINE, FAINT = "#1F2328", "#555E6B", "#2B2F36", "#9AA1AB"
STAGE = {  # panel tint, component fill, stroke
    "enc": ("#F3F5F8", "#DCE3EC", "#4E5E73"),
    "fpn": ("#EEF4FB", "#D3E3F6", "#2C65A6"),
    "dec": ("#FCF4EB", "#F8DCBF", "#B0601B"),
    "out": ("#EFF7F0", "#D2EAD6", "#3A7D4D"),
    "pri": ("#F5F0FA", "#E6DBF2", "#6A4A97"),
    "aux": ("#FFFFFF", "#FFFFFF", "#6E747D"),
    "gen": ("#F7F7F8", "#FFFFFF", "#2B2F36"),
}
DASH = "2.2 1.5"
FS = {"title": 8.0, "sub": 6.5, "label": 7.1, "chip": 7.8, "dim": 6.4, "leg": 6.4, "tiny": 6.0}


def shade(hex_color: str, f: float) -> str:
    """Lighten (f > 0) or darken (f < 0) a colour."""
    c = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    c = [round(v + (255 - v) * f) if f > 0 else round(v * (1 + f)) for v in c]
    return "#" + "".join(f"{max(0, min(255, v)):02X}" for v in c)


def dims(shape: str) -> str:
    """'256 × 8 × 64 × 64' -> math markup."""
    return "$" + shape.replace(" × ", r" \times ") + "$"


# ------------------------------------------------------------------------------------------------ spec
class Spec:
    """The architecture specification, with a record of what the current figure has drawn."""

    def __init__(self, path: Path):
        self.raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.nodes = {n["id"]: n for n in self.raw["nodes"]}
        self.edges = {e["id"]: e for e in self.raw["edges"]}
        if len(self.nodes) != len(self.raw["nodes"]) or len(self.edges) != len(self.raw["edges"]):
            raise ValueError("duplicate ids in the specification")
        self.c = self.raw["constants"]
        self.cfg = self.raw["configs"]
        for e in self.edges.values():
            for end in ("from", "to"):
                if e[end] not in self.nodes:
                    raise KeyError(f"edge {e['id']}: unknown node {e[end]}")
                if not set(e["figs"]) <= set(self.nodes[e[end]]["figs"]):
                    raise ValueError(f"edge {e['id']} is drawn in a figure that lacks node {e[end]}")
        self.fig = None
        self.drawn: set[str] = set()

    def start(self, fig: str):
        self.fig, self.drawn = fig, set()

    def node(self, nid: str) -> dict:
        n = self.nodes[nid]
        if self.fig not in n["figs"]:
            raise KeyError(f"node {nid} is not listed for figure {self.fig}")
        self.drawn.add("node." + nid)
        return n

    def edge(self, eid: str) -> dict:
        e = self.edges[eid]
        if self.fig not in e["figs"]:
            raise KeyError(f"edge {eid} is not listed for figure {self.fig}")
        self.drawn.add("edge." + eid)
        return e

    def missing(self) -> list[str]:
        want = {"node." + k for k, n in self.nodes.items() if self.fig in n["figs"]}
        want |= {"edge." + k for k, e in self.edges.items() if self.fig in e["figs"]}
        return sorted(want - self.drawn)


# ------------------------------------------------------------------------------------------------ example images
ASSETS = HERE / "assets"
EXAMPLE = {"video": "0685", "window_start": 264, "frames": [264, 274, 284, 294], "map_frame": 282}
# DHF1K validation video 0685. The window that starts at frame 264 (0-based) serves frames 272-287 (Algorithm 4.1), so
# the map of frame 282 comes from this clip. The map is the prediction of the ViT-g three-seed ensemble saved for the
# qualitative figure (runs/thesis/qualitative.npz; frame 283 in the 1-based numbering of the files).


def refresh_assets():
    import numpy as np
    from PIL import Image

    ASSETS.mkdir(exist_ok=True)
    for f in EXAMPLE["frames"]:
        src = Path("D:/DHF1K/frames") / EXAMPLE["video"] / f"{f + 1:04d}.jpg"
        Image.open(src).convert("RGB").resize((192, 108), Image.LANCZOS).save(ASSETS / f"frame_{f + 1:04d}.jpg",
                                                                                quality=90)
    z = np.load(REPO / "runs/thesis/qualitative.npz")
    info = json.loads((REPO / "runs/thesis/qualitative.json").read_text())
    assert info[EXAMPLE["video"]]["frame"] == EXAMPLE["map_frame"] + 1
    m = z[EXAMPLE["video"] + "__ours"].astype("float64")
    m = (m - m.min()) / (m.max() - m.min())
    Image.fromarray((m * 255).astype("uint8")).resize((192, 108), Image.LANCZOS).save(
        ASSETS / f"map_{EXAMPLE['map_frame'] + 1:04d}.png")
    (ASSETS / "README.md").write_text(
        "Example data drawn in the diagrams (written by `make_diagrams.py --refresh-assets`).\n\n"
        f"- `frame_*.jpg`: frames {', '.join(str(f + 1) for f in EXAMPLE['frames'])} (1-based file names) of DHF1K "
        f"validation video {EXAMPLE['video']}, i.e. sampled positions k = 0, 5, 10, 15 of the window that starts at "
        f"frame {EXAMPLE['window_start']} (0-based); resized to 192 x 108.\n"
        f"- `map_{EXAMPLE['map_frame'] + 1:04d}.png`: the saliency map of frame {EXAMPLE['map_frame'] + 1} (1-based), "
        "predicted by the ViT-g three-seed ensemble at native resolution (blur sigma 8; runs/thesis/qualitative.npz), "
        "min-max scaled to grey levels for display.\n", encoding="utf-8")


def uri(name: str) -> str:
    p = ASSETS / name
    mime = "image/jpeg" if p.suffix == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


# ------------------------------------------------------------------------------------------------ drawing helpers
class Draw:
    """Figure-level helpers on top of the canvas: every component is a group named after its spec id."""

    def __init__(self, cv: K.Canvas, spec: Spec):
        self.cv, self.spec = cv, spec

    def chip(self, nid: str, cx: float, cy: float, stage: str, w: float | None = None, h: float = 12.0,
             label: str | None = None, dash: bool = False, size: float | None = None, gid: str | None = None) -> K.Rect:
        n = self.spec.node(nid)
        lab = label if label is not None else n["label"]
        size = size or (FS["chip"] if "$" in lab else FS["label"])
        w = w or max(h, self.cv.measure(lab, size) + 5.0)
        _, fill, stroke = STAGE[stage]
        with self.cv.group(gid or "node." + nid, data_src=n.get("src")):
            r = self.cv.rect(cx - w / 2, cy - h / 2, w, h, fill="#FFFFFF" if dash else fill, stroke=stroke, sw=0.6,
                             rx=2.2, dash=DASH if dash else None)
            self.cv.text_c(cx, cy, lab, size)
        return r

    def box(self, nid: str, x: float, y: float, w: float, h: float, stage: str, lines: list[str],
            sizes: list[float] | None = None, fills=None, dash: bool = False, gid: str | None = None,
            rx: float = 2.5, plain: bool = False, also: list[str] | None = None) -> K.Rect:
        """A component box; plain=True draws an operation without parameters (white, outlined in the stage colour).
        `also`: further spec nodes that this one drawing stands for (the same operation on another path)."""
        n = self.spec.node(nid)
        for a in also or []:
            self.spec.node(a)
        _, fill, stroke = STAGE[stage]
        sizes = sizes or [FS["label"]] * len(lines)
        with self.cv.group(gid or "node." + nid, data_src=n.get("src"), data_also=" ".join(also) if also else None):
            r = self.cv.rect(x, y, w, h, fill="#FFFFFF" if (dash or plain) else fill, stroke=stroke, sw=0.6, rx=rx,
                             dash=DASH if dash else None)
            self.cv.lines(x + w / 2, y + h / 2, lines, sizes[0], sizes=sizes, fills=fills)
        for ln, s in zip(lines, sizes):
            if self.cv.measure(ln, s) > w - 3:
                self.cv.warnings.append(f"node.{nid}: text wider than its box: {ln!r}")
        return r

    def op(self, nid: str, cx: float, cy: float, kind: str, r: float = 4.3, gid: str | None = None,
           also: list[str] | None = None) -> K.Rect:
        n = self.spec.node(nid)
        for a in also or []:
            self.spec.node(a)
        with self.cv.group(gid or "node." + nid, data_src=n.get("src"), data_also=" ".join(also) if also else None):
            rr = op_symbol(self.cv, cx, cy, kind, r)
        return rr

    def cuboid(self, nid: str, x: float, cy: float, a: float, stage: str, d: float = 5.0, name: str | None = "above",
               name_dx: float = 0.0, dim: str | None = None, gid: str | None = None,
               dim_right: float | None = None) -> K.Rect:
        """Feature volume: front face a x a (its spatial size), depth d (its time steps), centred on cy. Returns the
        bounding box of the drawing (front face and depth). dim_right: right-align the size label at this x."""
        n = self.spec.node(nid)
        with self.cv.group(gid or "node." + nid, data_src=n.get("src")):
            box = cuboid(self.cv, x, cy, a, stage, d)
            if name == "above":
                self.cv.text(box.cx + name_dx, box.t - 2.0, n["label"], FS["chip"])
            if dim:
                if dim_right is None:
                    self.cv.text(box.cx, box.b + 6.6, dim, FS["dim"], fill=MUTED)
                else:
                    self.cv.text(dim_right, box.b + 6.6, dim, FS["dim"], fill=MUTED, anchor="end")
        return box

    def edge(self, eid: str, pts, kind: str | None = None, label: str | None = None, label_at=None,
             anchor: str = "middle", label_size: float | None = None, also: list[str] | None = None):
        e = self.spec.edge(eid)
        for a in also or []:
            self.spec.edge(a)
        k = kind or e.get("kind", "data")
        color = {"topdown": STAGE["dec"][2], "training": STAGE["aux"][2]}.get(k, LINE)
        with self.cv.group("edge." + eid, layer=1, data_from=e["from"], data_to=e["to"], data_src=e.get("src"),
                           data_also=" ".join(also) if also else None):
            self.cv.arrow(pts, color=color, sw=0.7, dash=DASH if k in ("training", "optional") else None)
            lab = label if label is not None else e.get("label")
            if lab and label_at:
                self.cv.text(label_at[0], label_at[1], lab, label_size or FS["dim"], anchor=anchor, fill=MUTED)


def cuboid(cv: K.Canvas, x: float, cy: float, a: float, stage: str, d: float = 5.0) -> K.Rect:
    _, fill, stroke = STAGE[stage]
    y = cy - a / 2 + d / 2
    cv.poly([(x, y), (x + d, y - d), (x + a + d, y - d), (x + a, y)], fill=shade(fill, 0.45), stroke=stroke, sw=0.45)
    cv.poly([(x + a, y), (x + a + d, y - d), (x + a + d, y + a - d), (x + a, y + a)], fill=shade(fill, -0.10),
            stroke=stroke, sw=0.45)
    cv.rect(x, y, a, a, fill=fill, stroke=stroke, sw=0.45, rx=0)
    return K.Rect(x, y - d, a + d, a + d)


def op_symbol(cv: K.Canvas, cx: float, cy: float, kind: str, r: float = 4.3) -> K.Rect:
    rr = cv.circle(cx, cy, r, fill="#FFFFFF", stroke=LINE, sw=0.65)
    if kind == "add":
        d = r * 0.62
        cv.line([(cx - d, cy), (cx + d, cy)], stroke=LINE, sw=0.65, record=False, layer=2)
        cv.line([(cx, cy - d), (cx, cy + d)], stroke=LINE, sw=0.65, record=False, layer=2)
    elif kind == "concat":
        cv.text_c(cx, cy, "C", r * 1.3, solid=False)
    elif kind == "up":
        cv.text_c(cx, cy - 0.2, r"$\uparrow$", r * 1.55, solid=False)
    return rr


def snowflake(cv: K.Canvas, cx: float, cy: float, r: float, color: str):
    for k in range(3):
        a = math.pi / 2 + k * math.pi / 3
        dx, dy = r * math.cos(a), r * math.sin(a)
        cv.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], stroke=color, sw=0.55, record=False, layer=2, cap="round")
        for s in (-1, 1):
            bx, by = cx + s * dx * 0.62, cy + s * dy * 0.62
            for t in (-1, 1):
                b = a + t * math.pi / 4 + (0 if s > 0 else math.pi)
                cv.line([(bx, by), (bx + 0.34 * r * math.cos(b), by + 0.34 * r * math.sin(b))], stroke=color,
                        sw=0.5, record=False, layer=2, cap="round")
    cv.items.append(K.Item("shape", cv._gid(), K.Rect(cx - r, cy - r, 2 * r, 2 * r)))


# ------------------------------------------------------------------------------------------------ legend
def flow_legend(cv: K.Canvas, entries, x0: float, y0: float, x1: float, row_h: float = 12.0, gap: float = 11.0,
                pad: float = 6.0, frame: bool = True) -> float:
    """Legend entries [(symbol_width, draw_symbol(x, cy), text)] placed left to right and wrapped to new rows.
    An entry None starts a new row. Returns the bottom y."""
    fs = FS["leg"]
    rows, cur, w_cur = [], [], 0.0
    avail = x1 - x0 - 2 * pad
    for e in entries:
        if e is None:
            rows.append(cur)
            cur, w_cur = [], 0.0
            continue
        sw_, _, text = e
        w = sw_ + (3.5 + cv.measure(text, fs) if text else 0.0)
        if cur and w_cur + gap + w > avail:
            rows.append(cur)
            cur, w_cur = [], 0.0
        cur.append((e, w))
        w_cur += (gap if len(cur) > 1 else 0.0) + w
    if cur:
        rows.append(cur)
    y_bottom = y0 + pad + row_h * len(rows) - (row_h - 9.0) + pad - 2
    with cv.group("legend", layer=3):
        if frame:
            cv.rect(x0, y0, x1 - x0, y_bottom - y0, fill="#FFFFFF", stroke=FAINT, sw=0.5, rx=3, dash="2 1.5",
                    solid=False, layer=3)
        y = y0 + pad + 4.5
        for row in rows:
            x = x0 + pad
            for (sw_, draw, text), w in row:
                draw(x, y)
                if text:
                    cv.text(x + sw_ + 3.5, y + 0.345 * fs, text, fs, anchor="start")
                x += w + gap
            y += row_h
    return y_bottom


def swatch(cv, stage, dash=False, w=11.0, plain=False):
    def draw(x, cy):
        _, f, s = STAGE[stage]
        cv.rect(x, cy - 4.5, w, 9.0, fill="#FFFFFF" if (dash or plain) else f, stroke=s, sw=0.55, rx=1.8,
                dash=DASH if dash else None)
    return w, draw


def swatches(cv, stages, w=9.0, step=10.5):
    def draw(x, cy):
        for i, st in enumerate(stages):
            _, f, s = STAGE[st]
            cv.rect(x + i * step, cy - 4.5, w, 9.0, fill=f, stroke=s, sw=0.55, rx=1.8)
    return (len(stages) - 1) * step + w, draw


def sym_chip(cv, label, w=12.0, size=6.8):
    def draw(x, cy):
        cv.rect(x, cy - 5.0, w, 10.0, fill="#FFFFFF", stroke=MUTED, sw=0.5, rx=1.8)
        cv.text_c(x + w / 2, cy, label, size)
    return w, draw


def sym_op(cv, kind, r=3.9):
    def draw(x, cy):
        op_symbol(cv, x + r, cy, kind, r)
    return 2 * r, draw


def sym_line(cv, color, dash=None, w=14.0):
    def draw(x, cy):
        cv.arrow([(x, cy), (x + w, cy)], color=color, sw=0.7, dash=dash, head=3.4, width=2.9)
    return w, draw


def sym_cuboid(cv, stage="fpn", a=7.0, d=3.0):
    def draw(x, cy):
        cuboid(cv, x, cy, a, stage, d)
    return a + d, draw
