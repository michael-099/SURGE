"""Checks of the diagrams against the implementation and of the outputs themselves.

    python -I verify_diagrams.py            # needs the repository's Python environment (torch, the frost package)

1. Tensor sizes written in the specification against a forward pass of the decoder (random weights and random
   encoder taps on the CPU; no checkpoint, no GPU), for the widths of ViT-L (1024) and ViT-g (1408).
2. Parameter counts of the specification (6.99 M, 7.39 M) against the decoder.
3. The window arithmetic of the temporal figure against frost/data.py inference_windows.
4. The specification: every node and edge cites the thesis; every SVG group named node.* or edge.* is a
   specification id; the SVG files are well-formed and keep their text as text.
5. The PDFs: one page each, fonts embedded.

The checks compare the specification with the code, which implements the thesis; where the thesis states a detail
the specification cites it, and the code is only a second source.
"""
from __future__ import annotations

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, THESIS, Spec  # noqa: E402
from fig_temporal import window_frames  # noqa: E402

sys.path.insert(0, str(REPO))
ok, bad = [], []


def check(cond: bool, what: str):
    (ok if cond else bad).append(what)


def sizes(shape: str) -> list[int]:
    """'256 × 8 × 64 × 64' -> [256, 8, 64, 64]; '2,048 × D' etc. are skipped by the caller."""
    return [int(x.replace(",", "")) for x in shape.split(" × ")]


def main():
    spec = Spec(HERE / "frost_architecture.yaml")
    # ------------------------------------------------------------ 1-2: decoder shapes and parameters
    import torch
    from frost.model import Decoder

    torch.manual_seed(0)
    want = {"P4": "P4", "P8": "P8", "P16a": "P16a", "P16b": "P16b", "D16": "D16", "D8": "D8", "D4": "D4",
            "cat16": "concat16"}
    for cfg in ("vitl", "vitg"):
        D = spec.cfg[cfg]["D"]
        dec = Decoder(d=D, c=spec.c["C"]).train()
        rec = {}

        def hook(key):
            return lambda _m, _i, o: rec.__setitem__(key, list(o.shape[1:]))

        dec.fpn.p4.register_forward_hook(hook("P4"))
        dec.fpn.p8.register_forward_hook(hook("P8"))
        dec.fpn.p16a.register_forward_hook(hook("P16a"))
        dec.fpn.p16b.register_forward_hook(hook("P16b"))
        dec.fuse16.register_forward_pre_hook(lambda _m, i: rec.__setitem__("concat16", list(i[0].shape[1:])))
        dec.r16.register_forward_hook(hook("D16"))
        dec.r8.register_forward_hook(hook("D8"))
        dec.r4.register_forward_hook(hook("D4"))
        dec.head[0].register_forward_hook(hook("head1"))
        dec.head.register_forward_hook(hook("logits"))
        dec.aux16.register_forward_hook(hook("aux16"))
        dec.aux8.register_forward_hook(hook("aux8"))
        t, hh, ww = spec.c["tokens"]
        taps = [torch.randn(1, D, t, hh, ww) for _ in range(4)]
        with torch.no_grad():
            out = dec(taps, T_out=spec.c["T"])
            prior = dec.prior(spec.c["out_hw"], spec.c["out_hw"], "cpu")
        for nid, key in want.items():
            check(sizes(spec.nodes[nid]["shape"]) == rec[key], f"{cfg}: size of {nid} {rec[key]}")
        check(rec["head1"] == [spec.c["head_channels"], t, 64, 64], f"{cfg}: head 1x3x3 conv to 128 channels")
        check(rec["logits"] == [1, t, 64, 64], f"{cfg}: logits L 1 x 8 x 64 x 64")
        check(rec["aux16"] == [1, t, 16, 16] and rec["aux8"] == [1, t, 32, 32], f"{cfg}: auxiliary logits 8 x 64/a")
        check(all(list(v.shape[1:]) == [spec.c["T"], 64, 64] for v in out.values()),
              f"{cfg}: outputs {sorted(out)} at 16 x 64 x 64 (main and auxiliary)")
        check(list(prior.shape) == [64, 64], f"{cfg}: prior 64 x 64")
        check(sum(p.numel() for p in dec.prior.parameters()) == spec.c["prior_params"], f"{cfg}: prior has 41 parameters")
        n = sum(p.numel() for p in dec.parameters())
        check(f"{n / 1e6:.2f} M" == spec.cfg[cfg]["trained_params"], f"{cfg}: trained parameters {n:,}")
        check(len(dec.prior.w) == spec.c["K"], f"{cfg}: K = 8 Gaussians")
    tok = spec.c["tokens"]
    check(tok[0] * tok[1] * tok[2] == 2048 and spec.c["T"] // spec.c["tubelet"][0] == tok[0]
          and spec.c["input_hw"] // spec.c["tubelet"][1] == tok[1], "tokens: 16 x 256 x 256 in 2 x 16 x 16 tubelets")
    # ------------------------------------------------------------ 3: windows
    from frost.data import inference_windows

    g = window_frames(spec.c)
    n_frames = 70
    wins = list(inference_windows(n_frames, spec.c["T"], spec.c["s"]))
    starts = [-g["off"] + i * g["hop"] for i in range(len(wins))]
    served_all = []
    for b, (idx, assign) in zip(starts, wins):
        check(idx == [min(max(b + k * spec.c["s"], 0), n_frames - 1) for k in range(spec.c["T"])],
              f"window b = {b}: sampled indices with clamping")
        for f, q in assign:
            off = f - b
            j, j2, w = g["served"][off]
            check(abs(q - (j + w)) < 1e-9, f"window b = {b}: frame {f} at position {q}")
            served_all.append(f)
    check(served_all == list(range(n_frames)), "served frames tile the video without gaps or overlaps")
    check(g["served"][23] == (11, 12, 0.5), "frame b + 23 is the mean of S_11 and S_12")
    # ------------------------------------------------------------ 4: specification and SVG
    for n in spec.raw["nodes"]:
        check(bool(n.get("src")), f"node {n['id']} cites the thesis")
    for e in spec.raw["edges"]:
        check(bool(e.get("src")), f"edge {e['id']} cites the thesis")
    for fig in ("main", "modules", "temporal"):
        p = THESIS / "figures" / "svg" / f"frost_{fig}.svg"
        root = ET.parse(p).getroot()
        ns = "{http://www.w3.org/2000/svg}"
        ids = [g.get("id") for g in root.iter(ns + "g") if g.get("id")]
        unknown = [i for i in ids if i.startswith(("node.", "edge.")) and i.split(".", 1)[1] not in
                   (spec.nodes if i.startswith("node.") else spec.edges)]
        check(not unknown, f"{fig}.svg: every node.* and edge.* group is a specification id {unknown}")
        drawn = {i for i in ids if i.startswith(("node.", "edge."))}
        for g_ in root.iter(ns + "g"):
            for a in (g_.get("data-also") or "").split():
                drawn.add(("node." if g_.get("id", "").startswith("node.") else "edge.") + a)
        want_ids = {"node." + k for k, n in spec.nodes.items() if fig in n["figs"]}
        want_ids |= {"edge." + k for k, e in spec.edges.items() if fig in e["figs"]}
        check(want_ids <= drawn, f"{fig}.svg: all {len(want_ids)} specification items present "
                                 f"{sorted(want_ids - drawn)}")
        n_text = sum(1 for _ in root.iter(ns + "text"))
        check(n_text > 50 and "@font-face" in p.read_text(encoding="utf-8"),
              f"{fig}.svg: {n_text} text elements, fonts embedded")
        # ------------------------------------------------------------ 5: PDF
        pdf = THESIS / "figures" / f"frost_{fig}.pdf"
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout
        check("Pages:           1" in info, f"{fig}.pdf: one page")
        rows = [r for r in fonts.splitlines()[2:] if r.strip()]
        check(rows and all(" yes yes " in r for r in rows), f"{fig}.pdf: {len(rows)} fonts, all embedded as subsets")
        w = float(re.search(r"Page size:\s+([\d.]+)", info).group(1))
        check(abs(w - 439.4) < 1.0, f"{fig}.pdf: width {w} pt = text width")
    print(f"{len(ok)} checks passed, {len(bad)} failed")
    for b in bad:
        print("FAILED:", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
