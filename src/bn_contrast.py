import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_cifar10, normalize, to_float
from .degrade import degrade
from .eval import recalibrate_bn
from .train import build_model

CONTRASTS = (0.6, 0.35, 0.2)
SIGMAS = (0.75, 1.5, 3.0)


@torch.no_grad()
def first_norm_output(model, x, train_mode):
    # Stem conv + norm (before ReLU). Train mode: batch statistics, running stats left untouched.
    conv, norm = model.stem[0], model.stem[1]
    is_bn = isinstance(norm, torch.nn.modules.batchnorm._BatchNorm)
    norm.train(train_mode)
    if is_bn:
        norm.track_running_stats = not train_mode
    try:
        return norm(conv(normalize(x))).float().flatten(1)
    finally:
        if is_bn:
            norm.track_running_stats = True
        norm.eval()


def compare(f0, f):
    # Per image: cosine similarity, relative L2 distance and norm ratio to the clean features; mean over images.
    cos = torch.nn.functional.cosine_similarity(f0, f, dim=1)
    rel = (f - f0).norm(dim=1) / f0.norm(dim=1)
    ratio = f.norm(dim=1) / f0.norm(dim=1)
    return {"cos": cos.mean().item(), "rel_l2": rel.mean().item(), "norm_ratio": ratio.mean().item()}


def bn_contrast(model, x_uint8, seed=0):
    # Does the network see a contrast (or blur) change of the whole batch? With batch statistics (train mode)
    # BatchNorm divides out a batch-wide contrast change; with fixed (recalibrated) statistics it does not.
    x = to_float(x_uint8)
    g = torch.Generator().manual_seed(seed)
    mixed_c = torch.tensor((1.0,) + CONTRASTS)[torch.randint(0, 4, (len(x),), generator=g)].to(x.device)
    mixed = torch.cat([degrade(x[i : i + 1], 0.0, float(c)) for i, c in enumerate(mixed_c)])
    low = mixed_c < 1
    res = {}
    for mode, train_mode in (("train", True), ("eval", False)):
        f0 = first_norm_output(model, x, train_mode)
        r = {f"c{c}": compare(f0, first_norm_output(model, degrade(x, 0.0, c), train_mode)) for c in CONTRASTS}
        r |= {f"s{s}": compare(f0, first_norm_output(model, degrade(x, s, 1.0), train_mode)) for s in SIGMAS}
        fm = first_norm_output(model, mixed, train_mode)
        r["mixed_low_c"] = compare(f0[low], fm[low])
        res[mode] = r
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=512)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    model = build_model(device, ck["cfg"].get("norm", "bn"))
    model.load_state_dict(ck["model"])
    data = load_cifar10(a.data_dir, device)
    recalibrate_bn(model, data)
    idx = torch.from_numpy(np.random.default_rng(0).choice(len(data["y_test"]), a.n, replace=False)).to(device)
    res = bn_contrast(model, data["x_test"][idx]) | {"ckpt": a.ckpt, "norm": ck["cfg"].get("norm", "bn")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print({m: round(res[m]["c0.35"]["norm_ratio"], 3) for m in ("train", "eval")})


if __name__ == "__main__":
    main()
