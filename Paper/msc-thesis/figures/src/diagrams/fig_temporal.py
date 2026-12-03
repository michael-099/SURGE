"""Figure 3 (temporal): frame sampling, tubelets, time steps and central positions within one window, the
per-frame post-processing, and how consecutive windows tile a video (Algorithm 4.1). All positions are computed
from the constants of the specification (T, s, the central set and the hop)."""
from __future__ import annotations

import svgkit as K
from common import DASH, EXAMPLE, FAINT, FS, INK, LINE, MUTED, STAGE, TEXTWIDTH, Draw, Spec, shade, uri

GREEN, GREEN_L = STAGE["out"][2], STAGE["out"][1]
ENC, ENC_F = STAGE["enc"][2], STAGE["enc"][1]
DEC, DEC_F = STAGE["dec"][2], STAGE["dec"][1]


def window_frames(c: dict) -> dict:
    """The arithmetic of Algorithm 4.1 for one window that starts at offset 0 (frame b)."""
    T, s = c["T"], c["s"]
    hop, off = (T // 2) * s, (T // 4) * s
    assert hop == c["hop"] and off == c["first_central_offset"]
    sampled = [k * s for k in range(T)]                       # offsets n_k - b
    tubelets = [(sampled[2 * j], sampled[2 * j + 1]) for j in range(T // 2)]
    lo, hi = c["central"]
    served = {}
    for m in range(off, off + hop):                           # frames b + c ... b + c + h - 1
        q = m / s
        j = int(q)
        served[m] = (j, j + 1, q - j) if q != j else (j, None, 0.0)
    return {"T": T, "s": s, "hop": hop, "off": off, "sampled": sampled, "tubelets": tubelets, "central": (lo, hi),
            "served": served}


def build(spec: Spec, fonts) -> K.Canvas:
    spec.start("temporal")
    W, H = TEXTWIDTH, 260.0
    cv = K.Canvas(W, H, fonts, "FROST windows in time",
                  "Within one window, 16 frames are sampled with a stride of 2 from 31 original frames, grouped into 8 "
                  "tubelets, decoded into 8 time steps and interpolated back to the 16 sampled positions; the central "
                  "eight positions serve 16 original frames, the frames between two sampled positions taking the "
                  "average of the two maps. Each map is upsampled to the native resolution, blurred and normalised. "
                  "Consecutive windows start 16 frames apart, so the frames they serve tile the video.")
    D = Draw(cv, spec)
    cv.allow |= {frozenset(("note.axis", "node.t_windows")), frozenset(("note.axis", "node.t_clamp"))}
    g = window_frames(spec.c)
    y = panel_window(cv, D, spec, g, 1.0)
    y = panel_video(cv, D, spec, g, y + 5.0)
    cv.h = round(y + 1.0, 1)
    return cv


def header(cv, x0, y0, x1, h, key, title, where):
    with cv.group(f"panel.{key}", layer=0):
        cv.rect(x0, y0, x1 - x0, h, fill="#F6F7F9", stroke="none", rx=4, solid=False, layer=0)
        cv.text(x0 + 6, y0 + 10.0, title, FS["title"], base="bold", anchor="start")
        cv.text(x1 - 6, y0 + 10.0, where, FS["sub"], fill=MUTED, anchor="end")


# ------------------------------------------------------------------------------------------------ (a) one window
def panel_window(cv: K.Canvas, D: Draw, spec: Spec, g: dict, y0: float) -> float:
    W = cv.w
    h = 176.0
    header(cv, 1.0, y0, W - 1.0, h, "a", "(a) One window of 16 sampled frames",
           "in the main figure: input clip, encoder, trilinear in time, inference")
    n_cells = 32
    X0, X1 = 104.0, W - 8.0
    cw = (X1 - X0) / n_cells

    def fx(off):  # left edge of the cell of frame b + off
        return X0 + off * cw

    def cx(off):
        return fx(off) + cw / 2

    XL = X0 - 9.0                         # right edge of the row labels
    rows = {"f": y0 + 30.0, "k": y0 + 46.0, "t": y0 + 61.0, "L": y0 + 78.0, "S": y0 + 101.0, "v": y0 + 122.0}
    fs = FS["dim"]

    def row_label(key, lines):
        with cv.group(f"note.row.{key}", layer=3):
            cv.lines(XL, rows[key], lines, fs, anchor="end", fills=[INK] + [MUTED] * (len(lines) - 1))

    # original frames
    n = spec.node("t_frames")
    with cv.group("node.t_frames", data_src=n["src"]):
        for off in range(n_cells):
            sampled = off in g["sampled"]
            cv.rect(fx(off) + 0.6, rows["f"] - 4.0, cw - 1.2, 8.0, fill=ENC if sampled else "#FFFFFF", stroke=ENC,
                    sw=0.4, rx=0.8)
        for off in range(0, n_cells, 4):
            cv.text(cx(off), rows["f"] - 6.5, "$b$" if off == 0 else f"$b + {off}$", FS["tiny"], fill=MUTED)
    row_label("f", ["original frames", "30 per second"])
    # sampled positions
    n = spec.node("t_sampled")
    with cv.group("node.t_sampled", data_src=n["src"]):
        for k, off in enumerate(g["sampled"]):
            cv.text(cx(off), rows["k"] + 2.2, str(k), FS["tiny"], fill=INK)
    row_label("k", [r"sampled $n_k = b + ks$", r"$k = 0, \dots, 15$; $s = 2$"])
    # tubelets
    n = spec.node("t_tubelets")
    with cv.group("node.t_tubelets", data_src=n["src"]):
        for j, (a, b) in enumerate(g["tubelets"]):
            cv.rect(fx(a) + 0.8, rows["t"] - 5.0, fx(b) + cw - fx(a) - 1.6, 10.0, fill=ENC_F, stroke=ENC, sw=0.5, rx=2)
            cv.text_c((fx(a) + fx(b) + cw) / 2, rows["t"], f"{j}", FS["tiny"])
    row_label("t", ["tubelets (2 frames)", "8 per clip"])
    # logits: one time step per tubelet
    n = spec.node("t_steps")
    with cv.group("node.t_steps", data_src=n["src"]):
        for j, (a, b) in enumerate(g["tubelets"]):
            cv.rect(fx(a) + 0.8, rows["L"] - 5.0, fx(b) + cw - fx(a) - 1.6, 10.0, fill=DEC_F, stroke=DEC, sw=0.5, rx=2)
            cv.text_c((fx(a) + fx(b) + cw) / 2, rows["L"], f"$L_{j}$", FS["tiny"])
    row_label("L", [r"logits $L$", "one step per tubelet"])
    # interpolated to the 16 sampled positions, softmax
    lo, hi = g["central"]
    n = spec.node("S")
    with cv.group("node.S", data_src=n["src"]):
        for k, off in enumerate(g["sampled"]):
            keep = lo <= k <= hi
            cv.circle(cx(off), rows["S"], 3.0, fill=GREEN if keep else "#FFFFFF", stroke=GREEN if keep else FAINT,
                      sw=0.6)
    row_label("S", [r"$S_k$ at the 16 sampled", "positions (after softmax)"])
    cen = spec.node("central")
    x_a, x_b = cx(g["sampled"][lo]) - 4.5, cx(g["sampled"][hi]) + 4.5
    with cv.group("node.central", data_src=cen["src"]):
        cv.text((x_a + x_b) / 2, rows["S"] - 5.5, r"central: $k \in \mathcal{O} = \{4, \dots, 11\}$", FS["tiny"],
                fill=GREEN)
    e = spec.edge("tw6")
    with cv.group("edge.tw6", layer=1, data_from=e["from"], data_to=e["to"], data_src=e["src"]):
        cv.line([(x_a, rows["S"] + 4.5), (x_a, rows["S"] + 6.5), (x_b, rows["S"] + 6.5), (x_b, rows["S"] + 4.5)],
                stroke=GREEN, sw=0.6)
    # frames served by this window
    n = spec.node("t_served")
    with cv.group("node.t_served", data_src=n["src"]):
        for off in range(n_cells):
            if off in g["served"]:
                j, j2, w = g["served"][off]
                cv.rect(fx(off) + 0.6, rows["v"] - 4.0, cw - 1.2, 8.0, fill=GREEN if j2 is None else GREEN_L,
                        stroke=GREEN, sw=0.4, rx=0.8)
            else:
                cv.rect(fx(off) + 0.6, rows["v"] - 4.0, cw - 1.2, 8.0, fill="#FFFFFF", stroke=FAINT, sw=0.35, rx=0.8)
        a, b = g["off"], g["off"] + g["hop"] - 1
        cv.text(cx(a), rows["v"] + 11.0, f"$b + {a}$", FS["tiny"], fill=MUTED)
        cv.text(cx(b), rows["v"] + 11.0, f"$b + {b}$", FS["tiny"], fill=MUTED)
    row_label("v", ["16 frames served", "by this window"])
    # central positions to frames: on a sampled position the map itself, between two the average
    e = spec.edge("tw7")
    j, j2, w = g["served"][23]
    assert (j, j2, w) == (11, 12, 0.5) and g["served"][9][:2] == (4, 5) and g["served"][8][1] is None
    with cv.group("edge.tw7", layer=1, data_from=e["from"], data_to=e["to"], data_src=e["src"]):
        for off in (8, 9, 23):
            j, j2, w = g["served"][off]
            for kk in [j] + ([j2] if j2 is not None else []):
                cv.line([(cx(g["sampled"][kk]), rows["S"] + 3.2), (cx(off), rows["v"] - 4.2)], stroke=GREEN,
                        sw=0.45)
        ymid = (rows["S"] + rows["v"]) / 2 + 2.0
        cv.text(cx(24) + 2.0, ymid, r"frame $b + 23$: ½$(S_{11} + S_{12})$", FS["tiny"], anchor="start", fill=INK)
        cv.text(cx(8) - 4.0, ymid, r"frame $b + 9$: ½$(S_4 + S_5)$", FS["tiny"], anchor="end", fill=INK)
    # steps between the rows (left margin)
    xa = XL + 4.0
    for eid, r1, r2 in (("tw1", "f", "k"), ("tw2", "k", "t"), ("tw3", "t", "L")):
        D.edge(eid, [(xa, rows[r1] + 4.5), (xa, rows[r2] - 5.0)])
    ym = (rows["L"] + rows["S"]) / 2
    ti = spec.node("tinterp")
    with cv.group("node.tinterp", data_src=ti["src"]):
        cv.text(X0 + 1.0, ym + 2.0, r"trilinear in time, $8 \to 16$", FS["tiny"], anchor="start", fill=MUTED)
    D.edge("tw4", [(xa, rows["L"] + 5.0), (xa, ym - 1.5)])
    D.edge("tw5", [(xa, ym + 1.5), (xa, rows["S"] - 3.0)])
    # post-processing of every served frame
    yp = y0 + 152.0
    pn = spec.node("post")
    specs = [("t_up", ["Bilinear", r"to native $H \times W$"]),
             ("t_blur", [r"Gaussian blur $\sigma$", "native pixels"]),
             ("t_norm", ["Normalise", "to sum 1"])]
    x = 178.0
    boxes = []
    for nid, lines in specs:
        w = max(cv.measure(l, s) for l, s in zip(lines, [FS["label"], FS["dim"]])) + 8.0
        boxes.append(D.box(nid, x, yp - 10.0, w, 20.0, "out", lines, sizes=[FS["label"], FS["dim"]],
                           fills=[INK, MUTED], plain=True))
        x += w + 15.0
    with cv.group("node.post", data_src=pn["src"]):
        cv.lines(XL, yp, ["at inference,", "for every frame"], FS["dim"], anchor="end", fills=[INK, MUTED])
    D.edge("tp1", [(cx(10), rows["v"] + 4.5), (cx(10), boxes[0].t)], label=r"$M$: $64 \times 64$",
           label_at=(cx(10) + 3.0, (rows["v"] + boxes[0].t) / 2 + 4.0), anchor="start")
    D.edge("tp2", [(boxes[0].r, yp), (boxes[1].l, yp)])
    D.edge("tp3", [(boxes[1].r, yp), (boxes[2].l, yp)])
    sh = spec.node("Shat")
    with cv.group("node.Shat", data_src=sh["src"]):
        im = cv.image(boxes[2].r + 16.0, yp - 9.5, 34.0, 19.1, uri(f"map_{EXAMPLE['map_frame'] + 1:04d}.png"))
        cv.text(im.r + 3.0, yp + 2.5, r"$\hat{S}_m$", FS["chip"], anchor="start")
    D.edge("tp4", [(boxes[2].r, yp), (im.l, yp)])
    en = spec.node("ensemble")
    with cv.group("node.ensemble", data_src=en["src"]):
        et = cv.text(X0 + 1.0, yp + 2.2, "ensemble: mean of the", FS["tiny"], anchor="start", fill=MUTED)
        et2 = cv.text(X0 + 1.0, yp + 9.0, r"members' maps $M$", FS["tiny"], anchor="start", fill=MUTED)
    D.edge("tp5", [(max(et.r, et2.r) + 2.0, yp + 3.5), (boxes[0].l, yp + 3.5)], kind="optional")
    return y0 + h


# ------------------------------------------------------------------------------------------------ (b) whole video
def panel_video(cv: K.Canvas, D: Draw, spec: Spec, g: dict, y0: float) -> float:
    W = cv.w
    h = 74.0
    header(cv, 1.0, y0, W - 1.0, h, "b", "(b) Whole video: consecutive windows",
           r"windows start $h = (T/2)\,s = 16$ frames apart; first window at $b = -8$")
    f_lo, f_hi = -8, 58
    X0, X1 = 104.0, W - 8.0
    sc = (X1 - X0) / (f_hi - f_lo)

    def gx(f):
        return X0 + (f - f_lo) * sc

    yax = y0 + 64.0
    wn = spec.node("t_windows")
    span = (g["T"] - 1) * g["s"] + 1                      # 31 original frames
    with cv.group("node.t_windows", data_src=wn["src"]):
        for i in range(3):
            b = -g["off"] + i * g["hop"]
            y = y0 + 21.0 + i * 11.0
            cv.rect(gx(b), y - 3.5, span * sc, 7.0, fill=shade(ENC_F, 0.35), stroke=ENC, sw=0.4, rx=1.5)
            s0, s1 = b + g["off"], b + g["off"] + g["hop"]
            cv.rect(gx(s0), y - 3.5, (s1 - s0) * sc, 7.0, fill=GREEN, stroke=GREEN, sw=0.4, rx=1.5)
            cv.text(X0 - 9.0, y + 2.2, f"window {i + 1}, $b = {b}$", FS["dim"], anchor="end")
        cv.text(gx(55.5), y0 + 32.0 + 2.2, r"$\dots$", FS["chip"], fill=MUTED)
    cl = spec.node("t_clamp")
    with cv.group("node.t_clamp", data_src=cl["src"]):
        y = y0 + 21.0
        x_a, x_b = gx(-8), gx(0)
        for k in range(4):
            xx = x_a + 1.5 + k * (x_b - x_a - 3.0) / 3.5
            cv.line([(xx, y + 3.4), (xx + 3.4, y - 3.4)], stroke=ENC, sw=0.4, record=False, layer=2)
        cv.lines(x_a + 1.0, y + 13.0, ["repeats", "frame 0"], FS["tiny"], anchor="start", fill=MUTED)
    with cv.group("note.axis", layer=3):
        cv.line([(gx(f_lo), yax), (gx(f_hi), yax)], stroke=LINE, sw=0.5, layer=3)
        for f in (0, 16, 32, 48):
            cv.line([(gx(f), yax), (gx(f), yax + 2.5)], stroke=LINE, sw=0.5, layer=3)
            cv.line([(gx(f), y0 + 15.0), (gx(f), y0 + 47.0)], stroke=FAINT, sw=0.4, dash="1.2 1.4",
                    layer=0)
            cv.text(gx(f), yax + 9.0, str(f), FS["tiny"], fill=MUTED)
        cv.text(X0 - 9.0, yax + 2.2, "video frame", FS["dim"], anchor="end", fill=MUTED)
    with cv.group("note.legend.b", layer=3):
        lx = X0 + 4.0
        cv.rect(lx, y0 + 52.0, 9.0, 5.0, fill=shade(ENC_F, 0.35), stroke=ENC, sw=0.4, rx=1)
        cv.text(lx + 12.0, y0 + 56.5, "31 frames seen by the window", FS["tiny"], anchor="start")
        cv.rect(lx + 104.0, y0 + 52.0, 9.0, 5.0, fill=GREEN, stroke=GREEN, sw=0.4, rx=1)
        cv.text(lx + 116.0, y0 + 56.5, "16 frames served: they tile the video without gaps or overlaps", FS["tiny"],
                anchor="start")
    return y0 + h
