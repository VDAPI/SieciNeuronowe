# -*- coding: utf-8 -*-
"""SIECI NEURONOWE - ćwiczenie 5, cz. 1: sieci konwolucyjne (CNN) w PyTorch, zbiór CIFAR-10.

Kod przygotowany z pomocą AI (Claude), zgodnie z pkt 11 regulaminu.

Uruchomienie:  python cnn.py            (wszystko, ok. 2 h na CPU)
               python cnn.py --quick    (szybki test, 1 epoka na mniejszym zbiorze)
Wyniki -> results.json, wykresy -> figures/.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "dane")
RESULTS = os.path.join(HERE, "results.json")
SEED = 42
N_VAL = 5000

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


def load_cifar(n_train=None):
    """CIFAR-10 jako tensory w pamięci: train 45 000 / val 5 000 (z oficjalnego train), test 10 000.
    Normalizacja: średnia i odchylenie każdego kanału liczone tylko na części treningowej.
    """
    tr = datasets.CIFAR10(DATA, train=True, download=True)
    te = datasets.CIFAR10(DATA, train=False, download=True)
    X = torch.tensor(tr.data).permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor(tr.targets)
    Xte = torch.tensor(te.data).permute(0, 3, 1, 2).float() / 255.0
    yte = torch.tensor(te.targets)

    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(y), generator=g)
    iv, it = perm[:N_VAL], perm[N_VAL:]
    if n_train:
        it = it[:n_train]
    Xtr, ytr, Xv, yv = X[it], y[it], X[iv], y[iv]

    mean = Xtr.mean(dim=(0, 2, 3), keepdim=True)
    std = Xtr.std(dim=(0, 2, 3), keepdim=True)
    norm = lambda a: (a - mean) / std
    return (norm(Xtr), ytr), (norm(Xv), yv), (norm(Xte), yte), tr.classes


class CNN(nn.Module):
    def __init__(self, channels=(32, 64), kernel=3, batchnorm=False, dropout=0.0, hidden=128):
        super().__init__()
        layers, c_in = [], 3
        for c_out in channels:
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=kernel, padding=kernel // 2))
            if batchnorm:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        head = [nn.Flatten(), nn.LazyLinear(hidden), nn.ReLU()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(hidden, 10))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


class MLP(nn.Module):
    """Baseline z ćw. 4: sieć w pełni połączona na spłaszczonym obrazku 3*32*32."""
    def __init__(self, hidden=(512, 256)):
        super().__init__()
        layers, d = [nn.Flatten()], 3 * 32 * 32
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def evaluate(model, X, y, loss_fn, bs=1000):
    model.eval()
    total, correct = 0.0, 0
    for i in range(0, len(y), bs):
        xb, yb = X[i:i + bs].to(device), y[i:i + bs].to(device)
        out = model(xb)
        total += loss_fn(out, yb).item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
    return total / len(y), correct / len(y)


def train(model, opt, tr, va, epochs, bs=128, seed=SEED, log=""):
    Xtr, ytr = tr
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(ytr), bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            opt.zero_grad()
        trl, tra = evaluate(model, Xtr, ytr, loss_fn)
        vl, vac = evaluate(model, *va, loss_fn)
        for k, v in zip(hist, (trl, tra, vl, vac)):
            hist[k].append(v)
        print(f"  {log:<28s} ep {ep + 1:2d}/{epochs}  train {trl:.3f}/{tra:.3f}  "
              f"val {vl:.3f}/{vac:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    hist["time_s"] = time.time() - t0
    return hist


def summarize(h):
    vl, va = np.array(h["val_loss"]), np.array(h["val_acc"])
    e = int(vl.argmin())
    return {
        "best_val_acc": float(va.max()),
        "best_val_acc_epoch": int(va.argmax()) + 1,
        "min_val_loss": float(vl.min()),
        "min_val_loss_epoch": e + 1,
        "final_val_loss": float(vl[-1]),
        "final_val_acc": float(va[-1]),
        "final_train_acc": float(h["train_acc"][-1]),
        "final_train_loss": float(h["train_loss"][-1]),
        "gap_acc": float(h["train_acc"][-1] - va[-1]),
        "val_loss_rise": float(vl[-1] - vl.min()),
        "time_s": float(h["time_s"]),
    }


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def run(name, make_model, make_opt, data, epochs, results, group):
    torch.manual_seed(SEED)
    model = make_model().to(device)
    model(data[0][0][:2].to(device))
    opt = make_opt(model.parameters())
    h = train(model, opt, data[0], data[1], epochs, log=name)
    s = summarize(h)
    s["params"] = n_params(model)
    results.setdefault(group, {})[name] = {"summary": s, "history": h}
    print(f"  -> {name}: best val acc {s['best_val_acc']:.4f}, params {s['params']:,}", flush=True)
    return model


def plot_group(results, group, names, fname, title, labels=None):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    cmap = plt.get_cmap("tab10")
    for i, n in enumerate(names):
        h = results[group][n]["history"]
        ep = np.arange(1, len(h["val_loss"]) + 1)
        lab = labels[i] if labels else n
        ax[0].plot(ep, h["train_loss"], "--", color=cmap(i), alpha=0.7)
        ax[0].plot(ep, h["val_loss"], "-", color=cmap(i), label=lab)
        ax[1].plot(ep, h["train_acc"], "--", color=cmap(i), alpha=0.7)
        ax[1].plot(ep, h["val_acc"], "-", color=cmap(i), label=lab)
    ax[0].set(title="koszt (linia ciągła: walidacja, przerywana: trening)", xlabel="epoka",
              ylabel="cross-entropy")
    ax[1].set(title="dokładność (ciągła: walidacja, przerywana: trening)", xlabel="epoka",
              ylabel="accuracy")
    for a in ax:
        a.grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=130)
    plt.close(fig)


def plot_bars(results, groups_names, fname, title):
    labels, best, final, gap = [], [], [], []
    for g, n in groups_names:
        s = results[g][n]["summary"]
        labels.append(n); best.append(s["best_val_acc"]); final.append(s["final_val_acc"])
        gap.append(s["gap_acc"])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(labels)), 4.5))
    ax.bar(x - 0.27, best, 0.27, label="najlepsza val acc")
    ax.bar(x, final, 0.27, label="val acc po ostatniej epoce")
    ax.bar(x + 0.27, gap, 0.27, label="luka train - val (koniec)")
    ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=130)
    plt.close(fig)


def plot_filters(model, fname):
    w = model.features[0].weight.detach().cpu()
    w = (w - w.amin(dim=(1, 2, 3), keepdim=True)) / (w.amax(dim=(1, 2, 3), keepdim=True)
                                                     - w.amin(dim=(1, 2, 3), keepdim=True) + 1e-8)
    n = min(32, w.shape[0])
    cols = 8
    fig, ax = plt.subplots(n // cols, cols, figsize=(cols * 1.1, n // cols * 1.1))
    for i, a in enumerate(ax.flat):
        a.imshow(w[i].permute(1, 2, 0).numpy(), interpolation="nearest")
        a.axis("off")
    fig.suptitle("Filtry pierwszej warstwy konwolucyjnej (najlepszy model)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["A", "B"], default=None)
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    os.makedirs(FIG, exist_ok=True)

    E_A, E_B = (1, 1) if args.quick else (15, 20)
    tr, va, te, classes = load_cifar(n_train=2000 if args.quick else None)
    data = (tr, va)
    print(f"device: {device}, threads: {torch.get_num_threads()}, train {len(tr[1])}, "
          f"val {len(va[1])}, test {len(te[1])}", flush=True)

    results = {}
    if args.only == "B" and os.path.exists(RESULTS):
        with open(RESULTS, encoding="utf-8") as f:
            results = json.load(f)
    adam = lambda lr=1e-3: (lambda p: torch.optim.Adam(p, lr=lr))

    if args.only in (None, "A"):
        print("\n== baseline MLP ==", flush=True)
        run("MLP 512-256", MLP, adam(), data, E_A, results, "baseline")

        print("\n== A1: liczba kanałów (2 warstwy, k=3) ==", flush=True)
        for c in (8, 16, 32, 64):
            run(f"kanały {c}-{2 * c}", lambda c=c: CNN((c, 2 * c)), adam(), data, E_A, results,
                "A1_channels")
        ref = results["A1_channels"]["kanały 32-64"]
        results["A2_layers"], results["A3_kernel"] = {}, {}

        print("\n== A2: liczba warstw (32 kanały, podwajane, k=3) ==", flush=True)
        for L in (1, 2, 3, 4):
            ch = tuple(32 * 2 ** i for i in range(L))
            if L == 2:
                results["A2_layers"]["2 warstw 32-64"] = ref
                continue
            run(f"{L} warstw " + "-".join(map(str, ch)), lambda ch=ch: CNN(ch), adam(), data, E_A,
                results, "A2_layers")

        print("\n== A3: rozmiar filtra (2 warstwy 32-64) ==", flush=True)
        for k in (1, 3, 5, 7):
            if k == 3:
                results["A3_kernel"]["filtr 3x3"] = ref
                continue
            run(f"filtr {k}x{k}", lambda k=k: CNN((32, 64), kernel=k), adam(), data, E_A, results,
                "A3_kernel")

        plot_group(results, "A1_channels", list(results["A1_channels"]), "A1_kanaly.png",
                   "A1: liczba kanałów wyjściowych (2 warstwy konwolucyjne, filtr 3x3)")
        plot_group(results, "A2_layers", list(results["A2_layers"]), "A2_warstwy.png",
                   "A2: liczba warstw konwolucyjnych (filtr 3x3)")
        plot_group(results, "A3_kernel", list(results["A3_kernel"]), "A3_filtr.png",
                   "A3: rozmiar filtra (2 warstwy, 32-64 kanały)")
        plot_bars(results, [("baseline", "MLP 512-256")]
                  + [(g, n) for g in ("A1_channels", "A2_layers", "A3_kernel") for n in results[g]],
                  "A_podsumowanie.png", "Część A: MLP vs CNN (Adam, bez regularyzacji)")

    if args.only in (None, "B"):
        CH = (32, 64, 128)
        base = lambda **kw: (lambda: CNN(CH, **kw))
        adamw = lambda wd: (lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=wd))
        configs = [
            ("bez regularyzacji (Adam)", base(), adam()),
            ("Dropout 0.3", base(dropout=0.3), adam()),
            ("Dropout 0.5", base(dropout=0.5), adam()),
            ("AdamW wd=0.01", base(), adamw(0.01)),
            ("AdamW wd=0.1", base(), adamw(0.1)),
            ("AdamW wd=0.5", base(), adamw(0.5)),
            ("BatchNorm", base(batchnorm=True), adam()),
            ("BN + Dropout 0.5", base(batchnorm=True, dropout=0.5), adam()),
            ("BN + Dropout 0.5 + AdamW 0.1", base(batchnorm=True, dropout=0.5), adamw(0.1)),
        ]
        print("\n== B: regularyzacja (CNN 32-64-128, k=3) ==", flush=True)
        models = {}
        for name, mm, mo in configs:
            models[name] = run(name, mm, mo, data, E_B, results, "B_regularization")

        names = [c[0] for c in configs]
        plot_group(results, "B_regularization", [names[0], names[2], names[4], names[6], names[8]],
                   "B_regularyzacja.png", "B: regularyzacja na CIFAR-10 (CNN 32-64-128)")
        plot_group(results, "B_regularization", names[:3], "B1_dropout.png", "B1: Dropout")
        plot_group(results, "B_regularization", [names[0]] + names[3:6], "B2_adamw.png",
                   "B2: AdamW - weight decay")
        plot_group(results, "B_regularization", [names[0]] + names[6:], "B3_batchnorm.png",
                   "B3: BatchNorm i kombinacje")
        plot_bars(results, [("B_regularization", n) for n in names], "B_podsumowanie.png",
                  "Część B: techniki regularyzacji")

        loss_fn = nn.CrossEntropyLoss()
        best = max(names, key=lambda n: results["B_regularization"][n]["summary"]["best_val_acc"])
        test = {}
        for n in dict.fromkeys([names[0], best]):
            tl, ta = evaluate(models[n], *te, loss_fn)
            test[n] = {"test_loss": tl, "test_acc": ta}
            print(f"  TEST {n}: loss {tl:.4f}, acc {ta:.4f}", flush=True)
        results["B_test"] = {"best_by_val": best, "models_after_last_epoch": test}
        plot_filters(models[best], "filtry_conv1.png")

    results["config"] = {"device": device, "epochs_A": E_A, "epochs_B": E_B, "batch": 128,
                         "lr": 1e-3, "seed": SEED, "n_train": len(tr[1]), "n_val": len(va[1]),
                         "n_test": len(te[1]), "torch": torch.__version__, "quick": args.quick}
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("zapisano", RESULTS)


if __name__ == "__main__":
    main()
