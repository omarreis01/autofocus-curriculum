import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import MEAN, load_cifar10, normalize, to_float
from .degrade import gaussian_blur
from .eval import recalibrate_bn
from .train import amp_dtype, autocast, build_model

SIGMAS = (1.0, 2.0, 3.0)
EPS = {"1/255": 1 / 255, "2/255": 2 / 255, "4/255": 4 / 255}
SWEEP = {f"{k}/255": k / 255 for k in (0.5, 1, 2, 4, 8, 16)}


def forward(model, x):
    # x: float images in [0,1] pixel space; the model sees them normalized, like prepare().
    x = normalize(x)
    if x.is_cuda:
        x = x.contiguous(memory_format=torch.channels_last)
    return model(x)


@torch.no_grad()
def predict(model, x, dtype, batch=1000):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        with autocast(dtype):
            out.append(forward(model, x[i : i + batch]).argmax(1))
    return torch.cat(out)


def highpass(x, sigma):
    # Wang et al. 2020 (HFC) feed the zero-mean high-frequency residual; we use a Gaussian instead of a
    # Fourier mask and add the dataset channel mean back, so the normalized input is centred on 0 like
    # clean images (a zero-mean residual would land at -mean/std, about -2). No clamping.
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    return x - gaussian_blur(x, sigma) + mean


def hybrid(a, b, sigma):
    # lowpass(A) + highpass(B) (Oliva-style hybrid, no gray offset, no clamping).
    return gaussian_blur(a, sigma) + b - gaussian_blur(b, sigma)


def pair_indices(y, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    yc = y.cpu()
    a = torch.randint(0, len(yc), (3 * n,), generator=g)
    b = torch.randint(0, len(yc), (3 * n,), generator=g)
    keep = yc[a] != yc[b]
    return a[keep][:n].to(y.device), b[keep][:n].to(y.device)


def low_freq_preference(model, x, y, a, b, sigma, dtype, batch=1000):
    # Hybrid-image low-frequency preference: share of low-frequency (class A) predictions among A or B answers.
    pred = predict(model, hybrid(x[a], x[b], sigma), dtype, batch)
    pa = (pred == y[a]).float().mean().item()
    pb = (pred == y[b]).float().mean().item()
    return {"bias": pa / (pa + pb) if pa + pb > 0 else None, "p_low": pa, "p_high": pb}


shape_bias = low_freq_preference  # backward-compatible alias


@torch.no_grad()
def rand_attack_accuracy(model, x, y, eps, trials=10, batch=500, seed=0):
    # Gradient-free L_inf random search (worst over `trials` uniform draws in [-eps, eps]) on the exact same
    # subset and budget as FGSM / PGD-10, to sanity-check against gradient masking (Athalye et al. 2018).
    model.eval()
    g = torch.Generator(device=x.device).manual_seed(seed)
    correct = 0
    for i in range(0, len(y), batch):
        xb, yb = x[i : i + batch], y[i : i + batch]
        still_ok = torch.ones(len(yb), dtype=torch.bool, device=x.device)
        for _ in range(trials):
            delta = (torch.rand(xb.shape, device=x.device, generator=g) * 2 - 1) * eps
            xa = (xb + delta).clamp(0, 1)
            still_ok &= predict(model, xa, None, batch) == yb
        correct += still_ok.sum().item()
    return correct / len(y)


def pgd(model, x, y, eps, steps, step_size, rand_start, generator=None):
    # L_inf attack in [0,1] pixel space, fp32, eval-mode BN. steps=1, step_size=eps, no start = FGSM.
    model.eval()
    delta = torch.zeros_like(x)
    if rand_start:
        delta = (torch.rand(x.shape, device=x.device, generator=generator) * 2 - 1) * eps
    delta = (x + delta).clamp(0, 1) - x
    for _ in range(steps):
        delta.requires_grad_(True)
        loss = F.cross_entropy(forward(model, x + delta).float(), y, reduction="sum")
        (grad,) = torch.autograd.grad(loss, delta)
        delta = (delta.detach() + step_size * grad.sign()).clamp(-eps, eps)
        delta = (x + delta).clamp(0, 1) - x
    return (x + delta).detach()


def adv_accuracy(model, x, y, eps, steps, batch=500, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    correct = 0
    for i in range(0, len(y), batch):
        xb, yb = x[i : i + batch], y[i : i + batch]
        if steps == 1:
            xa = pgd(model, xb, yb, eps, 1, eps, False)
        else:
            xa = pgd(model, xb, yb, eps, steps, eps / 4, True, g)
        correct += (predict(model, xa, None, batch) == yb).sum().item()
    return correct / len(y)


def worst_case_accuracy(model, x, y, eps, steps, restarts, batch=500, seed=0, source=None):
    # PGD with step 2.5*eps/steps and random starts; an image counts as robust only if it survives every
    # restart. With source, the attack is crafted on that model and scored on model (transfer).
    g = torch.Generator(device=x.device).manual_seed(seed)
    correct = 0
    for i in range(0, len(y), batch):
        xb, yb = x[i : i + batch], y[i : i + batch]
        ok = torch.ones(len(yb), dtype=torch.bool, device=yb.device)
        for _ in range(restarts):
            xa = pgd(model if source is None else source, xb, yb, eps, steps, 2.5 * eps / steps, True, g)
            ok &= predict(model, xa, None, batch) == yb
        correct += ok.sum().item()
    return correct / len(y)


def attacks(model, data, n=1000, batch=500, seed=0, source=None, sweep=SWEEP, restarts=3):
    # Same eps for every attack, so single-step vs iterative is a fair check for gradient masking:
    # PGD should be at least as strong as FGSM, and accuracy should fall towards 0 as eps grows.
    x, y = to_float(data["x_test"][:n]), data["y_test"][:n]
    t = time.time()
    res = {"clean_fp32": adv_accuracy(model, x, y, 0.0, 1, batch, seed)}
    res["fgsm"] = {k: adv_accuracy(model, x, y, e, 1, batch, seed) for k, e in sweep.items()}
    res["pgd10"] = {k: adv_accuracy(model, x, y, e, 10, batch, seed) for k, e in sweep.items()}
    res[f"pgd50x{restarts}"] = {k: worst_case_accuracy(model, x, y, e, 50, restarts, batch, seed) for k, e in sweep.items()}
    if source is not None:
        res["transfer_pgd10"] = {k: worst_case_accuracy(model, x, y, e, 10, 1, batch, seed, source) for k, e in sweep.items()}
    res["n"], res["sec"] = len(y), round(time.time() - t, 1)
    return res


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(device, ck.get("cfg", {}).get("norm", "bn"))
    model.load_state_dict(ck["model"])
    return model


def probe(model, data, n_hybrid=10000, n_pgd=2000, batch=1000, seed=0):
    x, y = to_float(data["x_test"]), data["y_test"]
    dtype = amp_dtype(x.device)
    acc = lambda xs: (predict(model, xs, dtype, batch) == y).float().mean().item()
    res, sec = {"clean": acc(x)}, {}

    t = time.time()
    res["lowpass"] = {str(s): acc(gaussian_blur(x, s)) for s in SIGMAS}
    res["highpass"] = {str(s): acc(highpass(x, s)) for s in SIGMAS}
    sec["filters"] = time.time() - t

    t = time.time()
    a, b = pair_indices(y, n_hybrid, seed)
    res["hybrid"] = {str(s): shape_bias(model, x, y, a, b, s, dtype, batch) for s in SIGMAS}
    sec["hybrid"] = time.time() - t

    t = time.time()
    res["fgsm"] = {k: adv_accuracy(model, x, y, e, 1, batch // 2, seed) for k, e in EPS.items()}
    sec["fgsm"] = time.time() - t

    t = time.time()
    xs, ys = x[:n_pgd], y[:n_pgd]
    res["pgd_clean_fp32"] = adv_accuracy(model, xs, ys, 0.0, 1, batch // 2, seed)
    # Matched-subset, matched-budget adversarial suite on the exact same n_pgd images:
    # gradient-free random search (10 trials), single-step FGSM, and iterative PGD-10 at each eps.
    res["rand10_matched"] = {k: rand_attack_accuracy(model, xs, ys, e, 10, batch // 2, seed) for k, e in EPS.items()}
    res["fgsm_matched"] = {k: adv_accuracy(model, xs, ys, e, 1, batch // 2, seed) for k, e in EPS.items()}
    res["pgd10"] = {k: adv_accuracy(model, xs, ys, e, 10, batch // 2, seed) for k, e in EPS.items()}
    sec["pgd10"] = time.time() - t

    res["n"] = {"test": len(y), "hybrid": len(a), "pgd": len(ys)}
    res["sec"] = {k: round(v, 1) for k, v in sec.items()}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-hybrid", type=int, default=10000)
    p.add_argument("--n-pgd", type=int, default=None, help="default 2000 for the probe, 1000 for --attacks")
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--attacks", action="store_true", help="only the matched-eps attack sweep (n = --n-pgd, default 1000)")
    p.add_argument("--transfer-from", default=None, help="with --attacks: also PGD-10 crafted on this checkpoint")
    p.add_argument("--eps", default=None, help="with --attacks: comma-separated eps numerators over 255 (default 0.5,1,2,4,8,16)")
    p.add_argument("--restarts", type=int, default=3, help="with --attacks: PGD-50 random restarts")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.ckpt, device)
    t0 = time.time()
    data = load_cifar10(a.data_dir, device)
    recalibrate_bn(model, data)
    if a.attacks:
        source = None
        if a.transfer_from:
            source = load_model(a.transfer_from, device)
            recalibrate_bn(source, data)
            source.eval()
        sweep = {f"{k}/255": float(k) / 255 for k in a.eps.split(",")} if a.eps else SWEEP
        res = attacks(model, data, a.n_pgd or 1000, a.batch // 2, source=source, sweep=sweep, restarts=a.restarts)
        res["ckpt"], res["source"] = a.ckpt, a.transfer_from
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"fgsm {res['fgsm']} pgd10 {res['pgd10']} ({res['sec']}s)")
        return
    res = probe(model, data, a.n_hybrid, a.n_pgd or 2000, a.batch)
    res["ckpt"] = a.ckpt
    res["sec"]["total"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    hb = {s: round(v["bias"], 3) if v["bias"] is not None else None for s, v in res["hybrid"].items()}
    print(f"clean {res['clean']:.4f} bias {hb} pgd10 {res['pgd10']} ({res['sec']['total']}s)")


if __name__ == "__main__":
    main()
