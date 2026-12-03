"""Figure 2 (modules): inside the components of the main figure. (a) one branch of the 3D simple feature pyramid,
(b) the (2+1)D residual block, (c) the head, the auxiliary heads, the centre prior and the loss."""
from __future__ import annotations

import svgkit as K
from common import DASH, FS, INK, MUTED, STAGE, TEXTWIDTH, Draw, Spec, cuboid, dims


def build(spec: Spec, fonts) -> K.Canvas:
    spec.start("modules")
    W, H = TEXTWIDTH, 300.0
    cv = K.Canvas(W, H, fonts, "FROST modules",
                  "(a) One branch of the 3D simple feature pyramid: reshape, 1x1x1 convolution, group normalisation and "
                  "GELU, then k transposed-convolution stages. (b) The (2+1)D residual block: 1x3x3 and 3x1x1 "
                  "convolutions with group normalisation, GELU and an identity shortcut; R is two blocks. (c) The head "
                  "and the two auxiliary heads, the centre prior added to every frame, the softmax over pixels and the "
                  "loss on the central frames.")
    D = Draw(cv, spec)
    y = panel_a(cv, D, spec, 1.0)
    y = panel_b(cv, D, spec, y + 5.0)
    y = panel_c(cv, D, spec, y + 5.0)
    cv.h = round(y + 1.0, 1)
    return cv


# ------------------------------------------------------------------------------------------------ helpers
def header(cv: K.Canvas, x0, y0, x1, h, stage, key, title, where):
    with cv.group(f"panel.{key}", layer=0):
        cv.rect(x0, y0, x1 - x0, h, fill=STAGE[stage][0], stroke="none", rx=4, solid=False, layer=0)
        cv.text(x0 + 6, y0 + 10.0, title, FS["title"], base="bold", anchor="start")
        cv.text(x1 - 6, y0 + 10.0, where, FS["sub"], fill=MUTED, anchor="end")


def op_box(D: Draw, nid, cx, cy, lines, stage, w=None, h=None, plain=False, dash=False, also=None):
    """A small operation box of one or two lines, centred on (cx, cy)."""
    sizes = [FS["label"]] + [FS["dim"]] * (len(lines) - 1)
    w = w or max(D.cv.measure(l, s) for l, s in zip(lines, sizes)) + 7.0
    h = h or (12.0 if len(lines) == 1 else 20.0)
    return D.box(nid, cx - w / 2, cy - h / 2, w, h, stage, lines, sizes=sizes,
                 fills=[INK] + [MUTED] * (len(lines) - 1), plain=plain, dash=dash, rx=2.2, also=also)


def tensor_tag(cv: K.Canvas, D: Draw, nid, cx, cy, label, shape):
    n = D.spec.node(nid)
    with cv.group("node." + nid, data_src=n.get("src")):
        t = cv.text_c(cx, cy, label, FS["chip"])
        s = cv.text(cx, t.b + 6.4, shape, FS["dim"], fill=MUTED)
    return K.Rect(min(t.l, s.l), t.t, max(t.r, s.r) - min(t.l, s.l), s.b - t.t), t


def bracket(cv: K.Canvas, x0, x1, y, label):
    """A bracket under x0..x1 with a label below it."""
    cv.line([(x0, y), (x0, y + 3.0), (x1, y + 3.0), (x1, y)], stroke=MUTED, sw=0.5, layer=3)
    cv.text((x0 + x1) / 2, y + 10.0, label, FS["chip"] if label.startswith("$") else FS["dim"], fill=MUTED)


def chain(D: Draw, y, pairs):
    for eid, a, b in pairs:
        D.edge(eid, [(a.r, y), (b.l, y)])


# ------------------------------------------------------------------------------------------------ (a) pyramid branch
def panel_a(cv: K.Canvas, D: Draw, spec: Spec, y0: float) -> float:
    W, h = cv.w, 76.0
    header(cv, 1.0, y0, W - 1.0, h, "fpn", "a", "(a) One branch of the 3D simple feature pyramid",
           r"in the main figure: $W_\ell$, $\phi$ and $U$ in each row of the pyramid")
    y = y0 + 32.0
    tap, _ = tensor_tag(cv, D, "m_tap", 24.0, y, r"$h^{(\ell)}$", dims(spec.nodes["m_tap"]["shape"]))
    rs = op_box(D, "m_reshape", 70.0, y, ["reshape"], "fpn", plain=True)
    with cv.group("note.reshape", layer=3):
        cv.text(rs.cx, rs.b + 7.5, dims(spec.nodes["m_reshape"]["shape"]), FS["dim"], fill=MUTED)
    wl = op_box(D, "m_W", 128.0, y, [r"Conv $1 \times 1 \times 1$", r"$D \to 256$"], "fpn")
    g1 = op_box(D, "m_gn1", wl.r + 18.0, y, ["GN"], "fpn", w=17.0)
    a1 = op_box(D, "m_gelu1", g1.r + 21.0, y, ["GELU"], "fpn", w=23.0, plain=True)
    ct = op_box(D, "m_convT", a1.r + 45.0, y, ["ConvTranspose", r"kernel, stride $1 \times 2 \times 2$"], "fpn")
    g2 = op_box(D, "m_gn2", ct.r + 18.0, y, ["GN"], "fpn", w=17.0)
    a2 = op_box(D, "m_gelu2", g2.r + 21.0, y, ["GELU"], "fpn", w=23.0, plain=True)
    with cv.group("note.U", layer=3):
        cv.rect(ct.l - 5.0, y - 16.0, a2.r - ct.l + 10.0, 32.0, fill="none", stroke=STAGE["fpn"][2], sw=0.5, rx=3,
                dash=DASH, solid=False, layer=3)
        cv.text(a2.r + 3.0, y - 8.5, r"$\times k$", FS["chip"], anchor="end", fill=STAGE["fpn"][2])
    P = spec.node("m_P")
    with cv.group("node.m_P", data_src=P["src"]):
        pb = cuboid(cv, a2.r + 30.0, y, 14.0, "fpn", 4.5)
        cv.text(pb.cx, pb.t - 2.0, P["label"], FS["chip"])
        cv.text(W - 7.0, y + 24.0, r"$256 \times 8 \times 16 {\cdot} 2^k \times 16 {\cdot} 2^k$", FS["dim"],
                fill=MUTED, anchor="end")
    D.edge("ma1", [(tap.r + 2.0, y), (rs.l, y)])
    chain(D, y, [("ma2", rs, wl), ("ma3", wl, g1), ("ma4", g1, a1), ("ma5", a1, ct), ("ma6", ct, g2),
                 ("ma7", g2, a2), ("ma8", a2, pb)])
    with cv.group("note.brackets.a", layer=3):
        bracket(cv, wl.l, wl.r, y + 13.0, r"$W_\ell$")
        bracket(cv, g1.l, a1.r, y + 13.0, r"$\phi$")
        bracket(cv, ct.l, a2.r, y + 18.5, r"$U$")
        cv.text(W - 7.0, y0 + h - 5.0, r"$k = 2$ for $P_4$, $k = 1$ for $P_8$, $k = 0$ for $P_{16a}$ and $P_{16b}$;"
                r" each $U$ doubles height and width", FS["dim"], anchor="end", fill=MUTED)
    return y0 + h


# ------------------------------------------------------------------------------------------------ (b) residual block
def panel_b(cv: K.Canvas, D: Draw, spec: Spec, y0: float) -> float:
    W, h = cv.w, 72.0
    header(cv, 1.0, y0, W - 1.0, h, "dec", "b", r"(b) (2+1)D residual block $\mathcal{B}$",
           r"in the main figure: each $\mathcal{R}$ is two blocks in sequence")
    y = y0 + 40.0
    xt, _ = tensor_tag(cv, D, "b_x", 26.0, y, r"$x$", dims(spec.nodes["b_x"]["shape"]))
    cs = op_box(D, "b_cs", 90.0, y, [r"Conv $1 \times 3 \times 3$", "spatial"], "dec")
    g1 = op_box(D, "b_gn1", cs.r + 18.0, y, ["GN"], "dec", w=17.0)
    a1 = op_box(D, "b_gelu1", g1.r + 21.0, y, ["GELU"], "dec", w=23.0, plain=True)
    ctm = op_box(D, "b_ct", a1.r + 36.0, y, [r"Conv $3 \times 1 \times 1$", "temporal"], "dec")
    g2 = op_box(D, "b_gn2", ctm.r + 18.0, y, ["GN"], "dec", w=17.0)
    add = D.op("b_add", g2.r + 15.0, y, "add")
    a2 = op_box(D, "b_gelu2", add.r + 20.0, y, ["GELU"], "dec", w=23.0, plain=True)
    ob, _ = tensor_tag(cv, D, "b_out", a2.r + 30.0, y, spec.nodes["b_out"]["label"], dims(spec.nodes["b_out"]["shape"]))
    x_s = cs.l - 9.0
    D.edge("mb1", [(xt.r + 2.0, y), (cs.l, y)])
    chain(D, y, [("mb2", cs, g1), ("mb3", g1, a1), ("mb4", a1, ctm), ("mb5", ctm, g2), ("mb6", g2, add),
                 ("mb8", add, a2)])
    D.edge("mb9", [(a2.r, y), (ob.l - 2.0, y)])
    y_skip = y - 19.0
    D.edge("mb7", [(x_s, y), (x_s, y_skip), (add.cx, y_skip), (add.cx, add.t)], label="identity shortcut",
           label_at=((x_s + add.cx) / 2, y_skip - 2.5))
    cv.raw(f'<circle id="note.junction" cx="{x_s:.2f}" cy="{y:.2f}" r="1.1" fill="#2B2F36"/>', 3)
    with cv.group("note.kernels", layer=3):
        cv.text(cs.cx, cs.b + 8.0, "3 × 3 within each time step", FS["dim"], fill=MUTED)
        cv.text(ctm.cx, ctm.b + 8.0, "3 time steps; zero padding", FS["dim"], fill=MUTED)
        cv.text(ctm.cx, ctm.b + 15.0, "at the ends of the window", FS["dim"], fill=MUTED)
    rn = spec.node("b_R")
    with cv.group("node.b_R", data_src=rn["src"]):
        yr, bx = y + 21.0, W - 52.0
        cv.text(bx - 9.0, yr + 2.3, r"each $\mathcal{R}$:", FS["dim"], anchor="end")
        for i in range(2):
            cv.rect(bx + i * 21.0, yr - 6.0, 13.0, 12.0, fill=STAGE["dec"][1], stroke=STAGE["dec"][2], sw=0.6, rx=2.2)
            cv.text_c(bx + i * 21.0 + 6.5, yr, r"$\mathcal{B}$", FS["chip"])
        cv.arrow([(bx - 7.0, yr), (bx, yr)], sw=0.6, head=3.4, width=2.9)
        cv.arrow([(bx + 13.0, yr), (bx + 21.0, yr)], sw=0.6, head=3.4, width=2.9)
        cv.arrow([(bx + 34.0, yr), (bx + 41.0, yr)], sw=0.6, head=3.4, width=2.9)
    return y0 + h


# ------------------------------------------------------------------------------------------------ (c) heads and loss
def panel_c(cv: K.Canvas, D: Draw, spec: Spec, y0: float) -> float:
    W, h = cv.w, 124.0
    header(cv, 1.0, y0, W - 1.0, h, "out", "c", "(c) Head, auxiliary heads, centre prior and loss",
           "in the main figure: the output column and the aux heads")
    ym = y0 + 37.0            # main path
    ya = y0 + 88.0            # auxiliary path, one for each a in {8, 16}
    yp = (ym + ya) / 2        # centre prior
    xs = {"c1": 61.0, "up": 210.0, "ti": 264.0, "add": 302.0, "sm": 329.0, "S": 357.0}
    # inputs
    with cv.group("node.D4", data_src=spec.node("D4")["src"]):
        d4 = cuboid(cv, 9.0, ym, 13.0, "dec", 4.0)
        cv.text(d4.cx, d4.t - 2.0, spec.nodes["D4"]["label"], FS["chip"])
    with cv.group("node.D8", data_src=spec.node("D8")["src"]):
        d8 = cuboid(cv, 21.0, ya - 8.0, 9.0, "dec", 3.0)
        cv.text(d8.l - 2.5, d8.cy + 2.5, spec.nodes["D8"]["label"], FS["chip"], anchor="end")
    with cv.group("node.D16", data_src=spec.node("D16")["src"]):
        d16 = cuboid(cv, 22.5, ya + 8.0, 6.5, "dec", 2.5)
        cv.text(d16.l - 2.5, d16.cy + 2.5, spec.nodes["D16"]["label"], FS["chip"], anchor="end")
    # main path: the head
    c1 = op_box(D, "h_c1", xs["c1"], ym, [r"Conv $1 \times 3 \times 3$", r"$256 \to 128$"], "out")
    ac = op_box(D, "h_act", c1.r + 19.0, ym, ["GELU"], "out", w=23.0, plain=True)
    c2 = op_box(D, "h_c2", ac.r + 32.5, ym, [r"Conv $1 \times 1 \times 1$", r"$128 \to 1$"], "out")
    hn = spec.node("head")
    with cv.group("node.head", data_src=hn["src"]):
        cv.rect(c1.l - 4.0, ym - 15.0, c2.r - c1.l + 8.0, 30.0, fill="none", stroke=STAGE["out"][2], sw=0.5, rx=3,
                dash="1.2 1.2", solid=False, layer=2)
        cv.text(c1.l - 2.0, ym - 17.0, "Head", FS["label"], anchor="start")
    D.edge("mc1", [(d4.r + 0.6, ym), (c1.l, ym)])
    chain(D, ym, [("mc2", c1, ac), ("mc3", ac, c2)])
    ti = op_box(D, "tinterp", xs["ti"], ym, ["Trilinear", r"in time, $8 \to 16$"], "out", plain=True)
    D.edge("mc4", [(c2.r, ym), (ti.l, ym)], label=r"$L$: $8 \times 64 \times 64$",
           label_at=((c2.r + ti.l) / 2, ym - 3.5))
    ad = D.op("addprior", xs["add"], ym, "add")
    D.edge("mc5", [(ti.r, ym), (ad.l, ym)])
    sm = op_box(D, "softmax", xs["sm"], ym, ["Softmax"], "out", plain=True, w=31.0)
    D.edge("mc6", [(ad.r, ym), (sm.l, ym)])
    S = spec.node("S")
    with cv.group("node.S", data_src=S["src"]):
        st = cv.text_c(xs["S"], ym, S["label"], FS["chip"])
    D.edge("mc7", [(sm.r, ym), (st.l - 1.5, ym)])
    # auxiliary path, drawn once: one 1x1x1 convolution for each a in {8, 16}, then the same operations
    ax = op_box(D, "aux8", c2.cx, ya, [r"Conv $1 \times 1 \times 1$", r"$256 \to 1$"], "aux", plain=True,
                dash=True, w=c2.w, also=["aux16"])
    up = op_box(D, "aux_up8", xs["up"], ya, ["Trilinear", r"to $8 \times 64 \times 64$"], "aux", plain=True, dash=True,
                also=["aux_up16"])
    ta = op_box(D, "tinterp8", xs["ti"], ya, ["Trilinear", r"in time, $8 \to 16$"], "aux", plain=True, dash=True,
                w=ti.w, also=["tinterp16"])
    ada = D.op("addprior8", xs["add"], ya, "add", also=["addprior16"])
    sa = op_box(D, "softmax8", xs["sm"], ya, ["Softmax"], "aux", plain=True, dash=True, w=31.0, also=["softmax16"])
    on = spec.node("auxout8")
    spec.node("auxout16")
    with cv.group("node.auxout8", data_src=on["src"], data_also="auxout16"):
        oa = cv.text_c(xs["S"], ya, r"$S^{a}_t$", FS["chip"])
    D.edge("mc8", [(d8.r + 0.6, d8.cy), (ax.l - 7.0, d8.cy), (ax.l - 7.0, ya - 3.0), (ax.l, ya - 3.0)])
    D.edge("mc14", [(d16.r + 0.6, d16.cy), (ax.l - 11.0, d16.cy), (ax.l - 11.0, ya + 3.0), (ax.l, ya + 3.0)])
    D.edge("mc9", [(ax.r, ya), (up.l, ya)], also=["mc15"], label=r"$8 \times 64/a \times 64/a$",
           label_at=((ax.r + up.l) / 2, ya - 12.5))
    D.edge("mc10", [(up.r, ya), (ta.l, ya)], also=["mc16"])
    D.edge("mc11", [(ta.r, ya), (ada.l, ya)], also=["mc17"])
    D.edge("mc12", [(ada.r, ya), (sa.l, ya)], also=["mc18"])
    D.edge("mc13", [(sa.r, ya), (oa.l - 1.5, ya)], also=["mc19"])
    with cv.group("note.aux", layer=3):
        cv.text(ax.l - 2.0, ya + 18.0, r"auxiliary heads, training only: the path is applied to $D_8$ and to "
                r"$D_{16}$ separately ($a = 8, 16$)", FS["dim"], anchor="start", fill=MUTED)
    # centre prior: the same map is added to every frame of every path
    pr = spec.node("prior")
    with cv.group("node.prior", data_src=pr["src"]):
        bx0, bw = 214.0, 76.0
        cv.rect(bx0, yp - 11.0, bw, 22.0, fill=STAGE["pri"][1], stroke=STAGE["pri"][2], sw=0.6, rx=2.5)
        cv.lines(bx0 + bw / 2, yp, [r"Centre prior $\log G_\theta$", r"$64 \times 64$, 8 Gaussians"],
                 FS["dim"], sizes=[FS["dim"], FS["dim"]], fills=[INK, MUTED])
    D.edge("mp1", [(bx0 + bw, yp - 4.0), (xs["add"], yp - 4.0), (xs["add"], ad.b)])
    D.edge("mp2", [(bx0 + bw, yp + 4.0), (xs["add"], yp + 4.0), (xs["add"], ada.t)], also=["mp3"])
    # loss
    ln, tg = spec.node("loss"), spec.node("targets")
    lx0 = 371.0
    with cv.group("node.loss", data_src=ln["src"]):
        lb = cv.rect(lx0, ym - 12.0, W - 5.0 - lx0, ya - ym + 24.0, fill="#FFFFFF", stroke=STAGE["aux"][2], sw=0.6,
                     rx=2.5, dash=DASH)
        cv.lines(lb.cx, lb.cy - 1.0,
                 [r"Loss on $t \in \mathcal{O}$", r"$S_t$: KL + $(1 - \mathrm{CC})$", "− 0.1 NSS",
                  r"$S^{a}_t$: 0.25 $\times$", r"(KL + $1 - \mathrm{CC}$)"],
                 FS["dim"], sizes=[FS["label"]] + [FS["dim"]] * 4, fills=[INK] + [MUTED] * 4)
    with cv.group("node.targets", data_src=tg["src"]):
        tt = cv.text(lb.cx, lb.b + 12.0, r"targets $Y_t$, $F_t$ at $64 \times 64$", FS["dim"], fill=MUTED)
    D.edge("ml1", [(st.r + 1.5, ym), (lb.l, ym)], kind="training")
    D.edge("ml2", [(oa.r + 1.5, ya), (lb.l, ya)], kind="training", also=["ml3"])
    D.edge("ml4", [(lb.cx, tt.t - 0.8), (lb.cx, lb.b)], kind="training")
    return y0 + h
