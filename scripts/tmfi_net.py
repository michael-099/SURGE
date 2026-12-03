"""TMFI-Net (Zhou et al., IEEE TCSVT 2023) as released, for research/log.md section 17.

The released model definition (D:/Research/baselines/TMFI-Net = github.com/wusonghe/TMFI-Net, commit cfe49c5) is
loaded from its two files by path, so nothing is put on sys.path; weights, when given, are read with
weights_only=True.

  count   17A: operations of one 32 x 224 x 384 clip on the CPU (PyTorch FLOP counter, two operations per multiply-add;
          Swin's attention products are explicit matrix products and are counted, shown as aten.bmm), for the whole
          model and the backbone alone. One map per pass, so this is also the count per output frame.
  maps    17B: the released test procedure (test_DHF1K.py) reproduced: frames resized to 224 x 384 (torchvision, PIL
          bilinear), ImageNet normalisation, the clip of frame i = frames i-31..i with the first frame repeated before
          the start, one map per clip, resized to the frame size (cv2), 11 x 11 Gaussian blur (cv2, sigma from the
          kernel size), min-max normalised and saved as an 8-bit PNG with the rounding of the released img_save.
          Output <out-dir>/<video>/<frame:04d>.png, the layout that scripts/evaluate.py --maps reads. Clips are
          batched (--batch), which changes nothing but the speed; fp32, as released.

    python -I scripts/tmfi_net.py count --out runs/review/tmfi/flops.json
    python -I scripts/tmfi_net.py maps --weights <file> --out-dir D:/Research/baselines/tmfi_val/maps
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = "D:/Research/baselines/TMFI-Net"
CLIP = 32
SIZE = (224, 384)  # H, W of the released transform


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_tmfi(repo: str = REPO, weights: str | None = None):
    """The released VideoSaliencyModel; model.py imports `swin_transformer` by name, so that one module is registered
    under its own name before model.py runs."""
    repo = Path(repo)
    _load_module("swin_transformer", repo / "swin_transformer.py")
    mod = _load_module("tmfi_model", repo / "model.py")
    model = mod.VideoSaliencyModel()
    info = {"repo": str(repo), "parameters": sum(p.numel() for p in model.parameters()),
            "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()), "weights": weights}
    if weights:
        st = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(st, dict) and "state_dict" in st and isinstance(st["state_dict"], dict):
            st = st["state_dict"]
        st = {k[7:] if k.startswith("module.") else k: v for k, v in st.items()}
        model.load_state_dict(st, strict=True)
    return model.eval(), info


def cmd_count(a):
    from torch.utils.flop_counter import FlopCounterMode
    torch.set_grad_enabled(False)
    model, info = load_tmfi(a.repo)
    x = torch.randn(1, 3, CLIP, *SIZE, generator=torch.Generator().manual_seed(0))
    with FlopCounterMode(display=False) as fc:
        y = model(x)
    total = fc.get_total_flops()
    by_op = {str(k): v / 1e12 for k, v in fc.get_flop_counts()["Global"].items()}
    with FlopCounterMode(display=False) as fc:
        model.backbone(x)
    backbone = fc.get_total_flops()
    res = {"model": "TMFI-Net (released definition, random weights)", **info,
           "input_BCTHW": [1, 3, CLIP, *SIZE], "output_shape": list(y.shape), "maps_per_pass": 1,
           "tflops_per_pass": total / 1e12, "tflops_per_output_frame": total / 1e12,
           "backbone_tflops_per_pass": backbone / 1e12, "decoder_tflops_per_pass": (total - backbone) / 1e12,
           "tflops_by_op": by_op, "torch": torch.__version__}
    print(json.dumps({k: v for k, v in res.items() if k != "tflops_by_op"}, indent=1))
    print("by op (TFLOPs):", {k: round(v, 4) for k, v in by_op.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), newline="\n")


def _save_like_img_save(smap: np.ndarray, path: Path):
    """utils1.img_save(..., normalize=True) of the release for one 2-D map: make_grid min-max normalisation (division by
    max(range, 1e-5)), then round(v * 255 + 0.5), clamped to 0..255, as uint8."""
    lo, hi = float(smap.min()), float(smap.max())
    v = (np.clip(smap, lo, hi) - lo) / max(hi - lo, 1e-5)
    out = np.clip(np.round(v * 255.0 + 0.5), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), out)


def cmd_maps(a):
    from PIL import Image
    from torchvision import transforms
    from frost.data import dhf1k_videos

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_tmfi(a.repo, a.weights)
    model = model.to(device)
    tf = transforms.Compose([transforms.Resize(SIZE), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    lo, hi = (int(s) for s in a.videos.split("-"))
    videos = dhf1k_videos(a.root, range(lo, hi + 1), with_labels=False)
    if a.max_videos:
        videos = videos[: a.max_videos]
    out_dir = Path(a.out_dir)
    stop = ROOT / "SAFETY_STOP.txt"
    t0, n_maps = time.time(), 0
    for v in videos:
        if stop.exists():
            print("SAFETY_STOP.txt found: stopping before video", v.name, flush=True)
            break
        d = out_dir / v.name
        if d.is_dir() and len(list(d.glob("*.png"))) == len(v.frames):
            continue  # finished earlier
        d.mkdir(parents=True, exist_ok=True)
        imgs, wh = [], None
        for p in v.frames:
            im = Image.open(p).convert("RGB")
            wh = im.size
            imgs.append(tf(im))
        frames = torch.stack(imgs)  # N, C, H, W
        idx = torch.arange(len(v.frames))
        with torch.no_grad():
            for s in range(0, len(idx), a.batch):
                ii = idx[s: s + a.batch]
                # clip of frame i: frames i-31 .. i, indices below 0 = frame 0 (the release repeats the first frame)
                cl = torch.stack([frames[(torch.arange(i - CLIP + 1, i + 1)).clamp(min=0)] for i in ii.tolist()])
                cl = cl.permute(0, 2, 1, 3, 4).to(device)  # B, C, T, H, W
                y = model(cl).float().cpu().numpy()
                for j, i in enumerate(ii.tolist()):
                    smap = cv2.resize(y[j], wh)
                    smap = cv2.GaussianBlur(smap, (11, 11), 0)
                    _save_like_img_save(smap, d / f"{i + 1:04d}.png")
                    n_maps += 1
        print(f"{v.name}: {len(v.frames)} maps, {time.time() - t0:.0f} s", flush=True)
    meta = {**info, "videos": a.videos, "max_videos": a.max_videos, "maps": n_maps, "seconds": time.time() - t0,
            "device": str(device), "batch": a.batch, "torch": torch.__version__}
    (out_dir / "tmfi_maps_meta.json").write_text(json.dumps(meta, indent=1), newline="\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--repo", default=REPO)
    c.add_argument("--out", required=True)
    m = sub.add_parser("maps")
    m.add_argument("--repo", default=REPO)
    m.add_argument("--weights", default=None, help="released DHF1K weights; without them only a smoke test")
    m.add_argument("--root", default="D:/DHF1K")
    m.add_argument("--videos", default="601-700")
    m.add_argument("--max-videos", type=int, default=None)
    m.add_argument("--batch", type=int, default=8)
    m.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    {"count": cmd_count, "maps": cmd_maps}[a.cmd](a)


if __name__ == "__main__":
    main()
