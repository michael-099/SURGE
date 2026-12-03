"""Figure 1 (main): the complete FROST pipeline, from the input clip to the saliency map of a frame."""
from __future__ import annotations

import svgkit as K
from common import (DASH, EXAMPLE, FAINT, FS, INK, LINE, MUTED, STAGE, TEXTWIDTH, Draw, Spec, dims, flow_legend,
                    snowflake, swatch, swatches, sym_chip, sym_cuboid, sym_line, sym_op, uri)


def build(spec: Spec, fonts) -> K.Canvas:
    spec.start("main")
    W, H = TEXTWIDTH, 326.0
    cv = K.Canvas(W, H, fonts, "FROST architecture",
                  "A clip of 16 frames passes through the frozen V-JEPA 2 encoder. Four intermediate blocks feed a "
                  "three-dimensional simple feature pyramid, which a top-down (2+1)D decoder and a head turn into "
                  "logits at 64 x 64 for 8 time steps. The logits are interpolated to the 16 sampled frames, a learned "
                  "centre prior is added and a softmax over pixels gives one saliency distribution per frame; the "
                  "central eight are kept and, at inference, turned into maps at the native resolution.")
    D = Draw(cv, spec)
    XE, XF, XD, XO = (4.0, 82.0), (90.0, 198.0), (206.0, 338.0), (346.0, W - 1.5)
    ecx = (XE[0] + XE[1]) / 2

    # ---------------------------------------------------------------- legend (top band, right of the input)
    leg_bottom = legend(cv, XF[0], 2.0, XO[1])
    PANEL_T = leg_bottom + 5.0
    y1 = PANEL_T + 64.0
    y2 = y1 + 41.0
    y3 = y2 + 37.0
    y4 = y3 + 34.0
    y35 = (y3 + y4) / 2
    ROWS = [y1, y2, y3, y4]
    PANEL_B = y4 + 40.0

    # ---------------------------------------------------------------- panels
    titles = {
        "enc": (XE, "Encoder", ["frozen V-JEPA 2"]),
        "fpn": (XF, "3D simple feature pyramid", [r"$C = 256$ channels, 8 time steps"]),
        "dec": (XD, "Top-down (2+1)D decoder", [r"$D_k$ has the size of $P_k$"]),
        "out": (XO, "Output", ["head, centre prior, softmax"]),
    }
    for st, ((x0, x1), title, subs) in titles.items():
        with cv.group(f"panel.{st}", layer=0):
            cv.rect(x0, PANEL_T, x1 - x0, (H - 1.5 if st == "out" else PANEL_B) - PANEL_T, fill=STAGE[st][0],
                    stroke="none", rx=4, solid=False, layer=0)
            t = cv.text((x0 + x1) / 2 - (5 if st == "enc" else 0), PANEL_T + 9.5, title, FS["title"], base="bold")
            for i, s in enumerate(subs):
                cv.text((x0 + x1) / 2, PANEL_T + 17.6 + 7.2 * i, s, FS["sub"], fill=MUTED)
            if st == "enc":
                snowflake(cv, t.r + 6.0, PANEL_T + 7.2, 3.5, STAGE["enc"][2])

    # ---------------------------------------------------------------- input clip
    clip = spec.node("clip")
    fw, fh, off = 40.0, 22.5, 3.0
    with cv.group("node.clip", data_src=clip["src"]):
        x0 = ecx - (fw + 3 * off) / 2 - 3.0
        y0 = 3.0
        for i, f in enumerate(EXAMPLE["frames"]):
            cv.image(x0 + i * off, y0 + i * off, fw, fh, uri(f"frame_{f + 1:04d}.jpg"))
        stack = K.Rect(x0, y0, fw + 3 * off, fh + 3 * off)
        lab = cv.lines(ecx - 3.0, stack.b + 12.5, ["Input clip", "16 frames, stride 2", dims(clip["shape"])],
                       FS["dim"], fills=[INK, MUTED, MUTED])
    x_in = XE[1] - 5.0

    # ---------------------------------------------------------------- encoder
    tub = D.box("tubelet", XE[0] + 4.0, PANEL_T + 24.0, XE[1] - XE[0] - 8.0, 25.0, "enc",
                ["Tubelet embedding", r"$2 \times 16 \times 16$ pixels", r"2,048 tokens, width $D$"],
                sizes=[FS["label"], FS["dim"], FS["dim"]], fills=[INK, MUTED, MUTED])
    D.edge("e_clip", [(stack.r, stack.cy), (x_in, stack.cy), (x_in, tub.t)])
    gw, gh = 64.0, 15.0
    blocks = [D.box(f"blocks{i + 1}", ecx - gw / 2, y - gh / 2, gw, gh, "enc", [spec.nodes[f"blocks{i + 1}"]["label"]])
              for i, y in enumerate(ROWS)]
    D.edge("e_b0", [(ecx, tub.b), (ecx, blocks[0].t)])
    for i in range(3):
        D.edge(f"e_b{i + 1}", [(ecx, blocks[i].b), (ecx, blocks[i + 1].t)])
    with cv.group("note.taps", layer=3):
        cv.lines(ecx, blocks[3].b + 14.0, [r"taps $h^{(\ell_i)}$: outputs of", r"blocks $\ell_i$, reshaped from",
                                           r"$2{,}048 \times D$ to $D \times 8 \times 16 \times 16$"],
                 FS["tiny"], fill=MUTED)

    # ---------------------------------------------------------------- feature pyramid
    xw, step = XF[0] + 11.0, 18.0
    branch = {1: ["W1", "phi1", "U4a", "U4b"], 2: ["W2", "phi2", "U8"], 3: ["W3", "phi3"], 4: ["W4", "phi4"]}
    fedges = {1: ["f1a", "f1b", "f1c", "f1d"], 2: ["f2a", "f2b", "f2c"], 3: ["f3a", "f3b"], 4: ["f4a", "f4b"]}
    ptens = {1: "P4", 2: "P8", 3: "P16a", 4: "P16b"}
    face = {64: 21.0, 32: 15.5, 16: 11.0}
    depth = 5.0
    px1 = XF[1] - 5.0
    pbox = {}
    for row, ids in branch.items():
        y = ROWS[row - 1]
        chips = [D.chip(nid, xw + j * step, y, "fpn", w=12.5 if nid.startswith("W") else 10.5) for j, nid in
                 enumerate(ids)]
        D.edge(f"tap{row}", [(blocks[row - 1].r, y), (chips[0].l, y)], label=spec.edges[f"tap{row}"]["label"],
               label_at=((blocks[row - 1].r + chips[0].l) / 2, y - 3.4), label_size=FS["sub"])
        for j in range(len(chips) - 1):
            D.edge(fedges[row][j], [(chips[j].r, y), (chips[j + 1].l, y)])
        pn = ptens[row]
        a = face[spec.nodes[pn]["res"]]
        pbox[pn] = D.cuboid(pn, px1 - a - depth, y, a, "fpn", d=depth, dim=dims(spec.nodes[pn]["shape"]),
                            dim_right=XF[1] - 3.0)
        D.edge(fedges[row][-1], [(chips[-1].r, y), (pbox[pn].l, y)])

    # ---------------------------------------------------------------- decoder
    xa = XD[0] + 10.0                      # sums and concatenation
    x_r = XD[0] + 72.0                     # the R stages
    dx1 = XD[0] + 86.0                     # decoder volumes
    cat = D.op("cat16", xa, y35, "concat")
    D.edge("c16a", [(pbox["P16a"].r, y3), (xa, y3), (xa, cat.t)])
    D.edge("c16b", [(pbox["P16b"].r, y4), (xa, y4), (xa, cat.b)])
    fuse = D.chip("fuse16", xa + 22.5, y35, "dec", size=FS["tiny"])
    phi16 = D.chip("phi16", fuse.r + 11.0, y35, "dec", w=10.5)
    r16 = D.chip("R16", x_r, y35, "dec", w=12.0)
    D.edge("d16a", [(cat.r, y35), (fuse.l, y35)])
    D.edge("d16b", [(fuse.r, y35), (phi16.l, y35)])
    D.edge("d16c", [(phi16.r, y35), (r16.l, y35)])
    dbox = {"D16": D.cuboid("D16", dx1, y35, face[16], "dec", d=depth, name_dx=3.0)}
    D.edge("d16d", [(r16.r, y35), (dbox["D16"].l, y35)])
    adds = {}
    for row, lvl, P in ((2, "8", "P8"), (1, "4", "P4")):
        y = ROWS[row - 1]
        adds[lvl] = D.op(f"add{lvl}", xa, y, "add")
        D.edge(f"lat{lvl}", [(pbox[P].r, y), (adds[lvl].l, y)])
        rr = D.chip(f"R{lvl}", x_r, y, "dec", w=12.0)
        D.edge(f"d{lvl}a", [(adds[lvl].r, y), (rr.l, y)])
        dn = f"D{lvl}"
        a = face[spec.nodes[dn]["res"]]
        dbox[dn] = D.cuboid(dn, dx1, y, a, "dec", d=depth, name_dx=3.0 if lvl == "8" else 0.0)
        D.edge(f"d{lvl}b", [(rr.r, y), (dbox[dn].l, y)])
    # top-down path: from the top of each coarser volume to the sum of the next finer level
    for lvl, src, y_fine in (("8", "D16", y2), ("4", "D8", y1)):
        sv = dbox[src]
        xs = sv.l + 2.6
        y_turn = y_fine + 23.5
        up = D.op(f"up{lvl}", xa, y_fine + 14.2, "up", r=3.9)
        D.edge(f"td{lvl}a", [(xs, sv.t + 0.8), (xs, y_turn), (xa, y_turn), (xa, up.b)], kind="topdown")
        D.edge(f"td{lvl}b", [(xa, up.t), (xa, adds[lvl].b)], kind="topdown")
    # auxiliary heads (training only)
    xa_aux = XD[1] - 11.0
    for lvl, y in (("16", y35), ("8", y2)):
        chip = D.chip(f"aux{lvl}", xa_aux, y, "aux", w=15.5, h=11.0, dash=True, size=FS["tiny"])
        src = dbox[f"D{lvl}"]
        D.edge(f"a{lvl}", [(src.r + 0.6, y), (chip.l, y)], kind="training")
        on = spec.node(f"auxout{lvl}")
        with cv.group(f"node.auxout{lvl}", data_src=on["src"]):
            t = cv.text(xa_aux, chip.b + 14.0, on["label"], FS["chip"])
        D.edge(f"a{lvl}o", [(xa_aux, chip.b), (xa_aux, t.t - 0.6)], kind="training")
    with cv.group("note.aux", layer=3):
        cv.lines((XD[0] + XD[1]) / 2, PANEL_B - 13.0,
                 [r"aux: $1 \times 1 \times 1$ conv, training only;", r"its logits are upsampled to $64 \times 64$",
                  r"and treated as $L$ (loss weight 0.25)"], FS["tiny"], fill=MUTED)

    # ---------------------------------------------------------------- output column
    ow = 76.0
    ocx = XO[0] + 9.0 + ow / 2
    lane = XO[1] - 5.0
    prior = D.box("prior", XO[0] + 4.0, PANEL_T + 24.0, XO[1] - XO[0] - 8.0, 25.0, "pri",
                  [r"Centre prior $\log G_\theta$", r"8 Gaussians, 41 parameters", "learned, input-independent"],
                  sizes=[FS["label"], FS["dim"], FS["dim"]], fills=[INK, MUTED, MUTED])
    head = D.box("head", ocx - ow / 2, y1 - 12.5, ow, 25.0, "out",
                 ["Head", r"$1 \times 3 \times 3$ conv to 128,", r"GELU, $1 \times 1 \times 1$ conv to 1"],
                 sizes=[FS["label"], FS["dim"], FS["dim"]], fills=[INK, MUTED, MUTED])
    D.edge("o_head", [(dbox["D4"].r + 0.6, y1), (head.l, y1)])
    cy = head.b + 23.5
    tint = D.box("tinterp", ocx - ow / 2, cy - 9.0, ow, 18.0, "out",
                 ["Trilinear in time", r"8 $\to$ 16 sampled frames"], sizes=[FS["label"], FS["dim"]],
                 fills=[INK, MUTED], plain=True)
    D.edge("o_logits", [(ocx, head.b), (ocx, tint.t)])
    addp = D.op("addprior", ocx, tint.b + 18.0, "add")
    D.edge("o_lt", [(ocx, tint.b), (ocx, addp.t)])
    for eid, top, bot in (("o_logits", head.b, tint.t), ("o_lt", tint.b, addp.t)):
        name, size = spec.edges[eid]["label"].split(": ")  # '$L$: 8 × 64 × 64' -> two lines left of the arrow
        with cv.group(f"label.{eid}", layer=3):
            cv.lines(ocx - 3.0, (top + bot) / 2, [name, dims(size)], FS["tiny"], anchor="end", fill=MUTED)
    D.edge("o_prior", [(lane, prior.b), (lane, addp.cy), (addp.r, addp.cy)])
    sm = D.box("softmax", ocx - ow / 2, addp.b + 8.0, ow, 17.0, "out",
               ["Softmax over pixels", r"16 maps, $64 \times 64$ each"], sizes=[FS["label"], FS["dim"]],
               fills=[INK, MUTED], plain=True)
    D.edge("o_sm", [(ocx, addp.b), (ocx, sm.t)])
    # the 16 distributions: the loss uses the central eight (training); at inference a window serves 16 frames
    s_node = spec.node("S")
    sy = sm.b + 15.0
    with cv.group("node.S", data_src=s_node["src"]):
        for i in range(3):
            cv.rect(ocx - 7.7 + i * 2.2, sy - 7.0 + i * 1.8, 11.0, 11.0, fill="#24282E", stroke="#FFFFFF", sw=0.45,
                    rx=0)
        cv.text(ocx - 11.0, sy + 2.6, r"$S_t$", FS["chip"], anchor="end")
    s_bot = sy - 7.0 + 2 * 1.8 + 11.0
    D.edge("o_S", [(ocx, sm.b), (ocx, sy - 7.6)])
    ls = D.box("loss", ocx + 15.0, sy - 9.5, 27.0, 19.0, "aux", ["loss on", r"$t \in \mathcal{O}$"],
               sizes=[FS["dim"], FS["dim"]], fills=[INK, INK], dash=True)
    D.edge("o_c", [(ocx + 7.7 + 0.8, sy), (ls.l, sy)])
    post = D.box("post", ocx - ow / 2, s_bot + 9.0, ow, 41.0, "out",
                 ["Inference only", "16 frames per window,", "interpolation in time,", r"bilinear to $H \times W$,",
                  r"blur $\sigma$, sum to 1"], sizes=[FS["label"]] + [FS["dim"]] * 4,
                 fills=[INK] + [MUTED] * 4, plain=True)
    D.edge("o_post", [(ocx, s_bot + 0.5), (ocx, post.t)])
    with cv.group("node.Shat", data_src=spec.node("Shat")["src"]):
        im = cv.image(ocx - 30.0, post.b + 7.0, 34.0, 19.1, uri(f"map_{EXAMPLE['map_frame'] + 1:04d}.png"))
        cv.lines(im.r + 16.0, im.cy, [r"$\hat{S}_m$", r"$H \times W$"], FS["dim"], sizes=[FS["chip"], FS["dim"]],
                 fills=[INK, MUTED])
    D.edge("o_out", [(im.cx, post.b + 0.8), (im.cx, im.t)])
    if im.b > H - 2:
        cv.warnings.append(f"output column ends at {im.b:.1f}, canvas height {H}")

    # ---------------------------------------------------------------- configurations
    configs(cv, spec, XE[0] + 1.0, PANEL_B + 4.0, XD[1])
    return cv


def legend(cv: K.Canvas, x0: float, y0: float, x1: float) -> float:
    e = [
        (*swatch(cv, "enc"), "frozen"),
        (*swatches(cv, ["fpn", "dec", "out", "pri"]), "trained"),
        (*swatch(cv, "out", plain=True), "no parameters"),
        (*swatch(cv, "aux", dash=True), "training only"),
        (*sym_line(cv, STAGE["dec"][2]), "top-down path (coarse to fine)"),
        None,
        (*sym_chip(cv, r"$W_\ell$", w=13.0), r"$1 \times 1 \times 1$ conv, $D \to C$"),
        (*sym_chip(cv, r"$\phi$"), "group norm., then GELU"),
        (*sym_chip(cv, r"$U$"), r"transposed conv $1 \times 2 \times 2$, stride $1 \times 2 \times 2$, then $\phi$"),
        None,
        (*sym_chip(cv, r"$\mathcal{R}$"), "two (2+1)D residual blocks"),
        (*sym_op(cv, "up"), r"nearest-neighbour upsampling, $\times 2$ in space"),
        (*sym_op(cv, "add"), "element-wise sum"),
        None,
        (*sym_op(cv, "concat"), "channel concatenation"),
        (*sym_cuboid(cv), "feature volume (face: space; depth: time)"),
        (0.0, lambda x, y: None, "sizes: channels × time × height × width"),
    ]
    return flow_legend(cv, e, x0, y0, x1, row_h=12.2, gap=10.0)


def configs(cv: K.Canvas, spec: Spec, x0: float, y0: float, x1: float):
    L, G = spec.cfg["vitl"], spec.cfg["vitg"]
    rows = [("encoder", "blocks", r"width $D$", r"taps $\ell_1, \dots, \ell_4$", "parameters, frozen",
             "trained (decoder, prior)"),
            (L["name"], str(L["blocks"]), str(L["D"]), ", ".join(map(str, L["taps"])), L["encoder_params"],
             L["trained_params"]),
            (G["name"], str(G["blocks"]), str(G["D"]), ", ".join(map(str, G["taps"])), G["encoder_params"],
             G["trained_params"])]
    xs = [x0 + 3, x0 + 54, x0 + 86, x0 + 124, x0 + 196, x0 + 252]
    with cv.group("configurations", layer=3):
        for i, row in enumerate(rows):
            y = y0 + 8.0 + i * 8.8
            for j, cell in enumerate(row):
                cv.text(xs[j], y, cell, FS["dim"], anchor="start", fill=MUTED if i == 0 else INK)
        cv.line([(x0, y0 + 10.6), (x1 - 8, y0 + 10.6)], stroke=FAINT, sw=0.4, layer=3)
