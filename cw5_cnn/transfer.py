# -*- coding: utf-8 -*-
"""SIECI NEURONOWE - cwiczenie 5, cz. 2: transfer learning z pretrenowanych modeli (ImageNet) na CIFAR-10.

Kod przygotowany z pomocą AI (Claude), zgodnie z pkt 11 regulaminu.

Uruchomienie:  python transfer.py            (wszystko, wyniki dopisywane do results_transfer.json,
                                              juz policzone przebiegi sa pomijane)
               python transfer.py --quick    (test na malym podzbiorze)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets, models

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "dane")
MODELS_DIR = os.path.join(HERE, "modele")
RESULTS = os.path.join(HERE, "results_transfer.json")
SEED = 42
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLASSES = ["samolot", "samochod", "ptak", "kot", "jelen", "pies", "zaba", "kon", "statek", "ciezarowka"]


def balanced_idx(targets, per_class, g, exclude=None):
    targets = np.asarray(targets)
    out = []
    for c in range(10):
        idx = np.where(targets == c)[0]
        if exclude is not None:
            idx = np.setdiff1d(idx, exclude)
        idx = idx[torch.randperm(len(idx), generator=g).numpy()]
        out.append(idx[:per_class])
    out = np.concatenate(out)
    return out[torch.randperm(len(out), generator=g).numpy()]


def load_subsets(n_train=500, n_val=100, n_test=200):
    """Zwraca uint8 (N,3,32,32) + etykiety. Skalowanie i normalizacja dzieja sie na batchu."""
    tr = datasets.CIFAR10(DATA, train=True, download=True)
    te = datasets.CIFAR10(DATA, train=False, download=True)
    g = torch.Generator().manual_seed(SEED)
    itr = balanced_idx(tr.targets, n_train, g)
    iva = balanced_idx(tr.targets, n_val, g, exclude=itr)
    ite = balanced_idx(te.targets, n_test, g)
    X = torch.tensor(tr.data).permute(0, 3, 1, 2)
    Xt = torch.tensor(te.data).permute(0, 3, 1, 2)
    y, yt = torch.tensor(tr.targets), torch.tensor(te.targets)
    return (X[itr], y[itr]), (X[iva], y[iva]), (Xt[ite], yt[ite])


def prep(xb, res):
    """uint8 32x32 -> float, skalowanie do res x res, normalizacja jak w ImageNet."""
    x = xb.float() / 255.0
    if res != 32:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


class TransferNet(nn.Module):
    """features: pretrenowany ekstraktor cech -> wektor 512;  head: nasza glowa 512 -> 10."""

    def __init__(self, arch, pretrained=True):
        super().__init__()
        if arch == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            m.fc = nn.Identity()
            self.features = m
        elif arch == "vgg11_bn":
            m = models.vgg11_bn(weights=models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        else:
            raise ValueError(arch)
        self.head = nn.Linear(512, 10)

    def forward(self, x):
        return self.head(self.features(x))


STRATEGIES = {
    "S0": dict(name="od zera (losowe wagi)", pretrained=False, freeze=0, lr_head=1e-3, lr_bb=1e-3, warmup=0),
    "S1": dict(name="zamrozony ekstraktor", pretrained=True, freeze=99, lr_head=1e-3, lr_bb=0.0, warmup=0),
    "S2": dict(name="pelne dotrenowanie, LR 1e-3", pretrained=True, freeze=0, lr_head=1e-3, lr_bb=1e-3, warmup=0),
    "S3": dict(name="zamrozony 2 ep., potem LR 1e-4", pretrained=True, freeze=2, lr_head=1e-4, lr_bb=1e-4,
               warmup=0, lr_head_frozen=1e-3),
    "S4": dict(name="rozne LR (1e-3 / 1e-4) + warmup", pretrained=True, freeze=0, lr_head=1e-3, lr_bb=1e-4,
               warmup=1),
}


@torch.no_grad()
def evaluate(model, X, y, res, bs=200):
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(y), bs):
        out = model(prep(X[i:i + bs], res))
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(y), correct / len(y)


def set_frozen(model, frozen):
    for p in model.features.parameters():
        p.requires_grad = not frozen


def train_run(arch, skey, res, data, epochs, bs=64, save=None, log=""):
    st = STRATEGIES[skey]
    torch.manual_seed(SEED)
    model = TransferNet(arch, pretrained=st["pretrained"])
    (Xtr, ytr), (Xva, yva) = data
    g = torch.Generator().manual_seed(SEED)
    sub = torch.randperm(len(ytr), generator=g)[:1000]
    opt = torch.optim.Adam([{"params": model.head.parameters(), "lr": st["lr_head"]},
                            {"params": model.features.parameters(), "lr": max(st["lr_bb"], 1e-12)}])
    steps_per_ep = (len(ytr) + bs - 1) // bs
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "epoch_time")}
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        frozen = ep < st["freeze"]
        set_frozen(model, frozen)
        te = time.time()
        perm = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(ytr), bs):
            model.train()
            if frozen:
                model.features.eval()
            w = min(1.0, (step + 1) / (st["warmup"] * steps_per_ep)) if st["warmup"] else 1.0
            lr_h = st.get("lr_head_frozen", st["lr_head"]) if frozen else st["lr_head"]
            opt.param_groups[0]["lr"] = lr_h * w
            opt.param_groups[1]["lr"] = 0.0 if frozen else st["lr_bb"] * w
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(prep(Xtr[idx], res)), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        trl, tra = evaluate(model, Xtr[sub], ytr[sub], res)
        vl, va = evaluate(model, Xva, yva, res)
        for k, v in zip(hist, (trl, tra, vl, va, time.time() - te)):
            hist[k].append(v)
        print(f"  {log:<34s} ep {ep + 1}/{epochs}  train {trl:.3f}/{tra:.3f}  val {vl:.3f}/{va:.3f}"
              f"  ({time.time() - t0:.0f}s){'  [zamrozony]' if frozen else ''}", flush=True)
    hist["time_s"] = time.time() - t0
    if save:
        os.makedirs(MODELS_DIR, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, save))
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)

    if args.quick:
        tr, va, te = load_subsets(20, 10, 10)
        E = 2
    else:
        tr, va, te = load_subsets()
        E = 6
    results = {}
    if os.path.exists(RESULTS) and not args.quick:
        with open(RESULTS, encoding="utf-8") as f:
            results = json.load(f)
    print(f"train {len(tr[1])}, val {len(va[1])}, test {len(te[1])}, epoki {E}", flush=True)

    def run(arch, skey, res, save=None):
        key = f"{arch}|{skey}|{res}"
        if key in results:
            print("  pomijam (juz policzone):", key)
            return
        model, h = train_run(arch, skey, res, (tr, va), E, save=save and not args.quick and save,
                             log=f"{arch} {skey} {res}px")
        tl, ta = evaluate(model, *te, res)
        results[key] = {"arch": arch, "strategy": skey, "strategy_name": STRATEGIES[skey]["name"], "res": res,
                        "history": h, "test_loss": tl, "test_acc": ta,
                        "best_val_acc": max(h["val_acc"]), "final_val_acc": h["val_acc"][-1]}
        print(f"  -> {key}: val {h['val_acc'][-1]:.3f} (max {max(h['val_acc']):.3f}), test {ta:.3f},"
              f" {h['time_s']:.0f}s", flush=True)
        results["config"] = {"epochs": E, "batch": 64, "optimizer": "Adam", "n_train": len(tr[1]),
                             "n_val": len(va[1]), "n_test": len(te[1]), "seed": SEED, "quick": args.quick}
        if not args.quick:
            with open(RESULTS, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)

    print("\n== C: strategie dotrenowania, 128 px ==", flush=True)
    for arch in ("resnet18", "vgg11_bn"):
        for s in ("S0", "S1", "S2", "S3", "S4"):
            run(arch, s, 128, save=f"{arch}_{s}_128.pt" if s == "S4" else None)

    print("\n== D: rozdzielczosc wejscia ==", flush=True)
    for res in (32, 64, 224):
        for s in ("S1", "S4"):
            run("resnet18", s, res, save="resnet18_S4_224.pt" if (s == "S4" and res == 224) else None)
    for s in ("S1", "S4"):
        run("vgg11_bn", s, 32)
    run("resnet18", "S0", 32)
    print("gotowe")


if __name__ == "__main__":
    main()
