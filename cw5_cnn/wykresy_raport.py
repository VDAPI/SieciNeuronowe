# -*- coding: utf-8 -*-
"""Wykresy do raportu (PDF) z gotowych wynikow: results.json (cz. 1), results_transfer.json i
results_captum.json (cz. 2). Niczego nie trenuje, tylko rysuje.

Kod przygotowany z pomocą AI (Claude), zgodnie z pkt 11 regulaminu.

Uruchomienie:  python wykresy_raport.py   -> figures/R*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
C = plt.get_cmap("tab10")


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def curves(ax_loss, ax_acc, hists, labels, train=True):
    """Linia ciagla = walidacja, przerywana = trening."""
    for i, (h, lab) in enumerate(zip(hists, labels)):
        ep = np.arange(1, len(h["val_loss"]) + 1)
        ax_loss.plot(ep, h["val_loss"], "-", color=C(i), label=lab)
        ax_acc.plot(ep, h["val_acc"], "-", color=C(i), label=lab)
        if train:
            ax_loss.plot(ep, h["train_loss"], "--", color=C(i), alpha=0.6)
            ax_acc.plot(ep, h["train_acc"], "--", color=C(i), alpha=0.6)
    ax_loss.set(xlabel="epoka", ylabel="koszt (cross-entropy)")
    ax_acc.set(xlabel="epoka", ylabel="dokładność")
    for a in (ax_loss, ax_acc):
        a.xaxis.set_major_locator(MaxNLocator(integer=True))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=150)
    plt.close(fig)
    print("  ", name)


def part1(r):
    def group(gkey, names, labels, fname, note):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
        curves(ax[0], ax[1], [r[gkey][n]["history"] for n in names], labels)
        ax[1].legend(fontsize=8, loc="lower right")
        ax[0].set_title(note, fontsize=9)
        ax[1].set_title("linia ciągła: walidacja, przerywana: trening", fontsize=9)
        save(fig, fname)

    a1 = list(r["A1_channels"])
    group("A1_channels", a1, [n.replace("kanały ", "") + " kanałów" for n in a1], "R1_kanaly.png",
          "2 warstwy konwolucyjne, filtr 3×3, Adam 1e-3")
    a2 = list(r["A2_layers"])
    group("A2_layers", a2, [n.replace(" warstw ", " warstw: ") for n in a2], "R2_warstwy.png",
          "filtr 3×3, kanały podwajane od 32")
    a3 = list(r["A3_kernel"])
    group("A3_kernel", a3, a3, "R3_filtr.png", "2 warstwy 32-64, Adam 1e-3")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    curves(ax[0], ax[1], [r["baseline"]["MLP 512-256"]["history"],
                          r["A2_layers"]["3 warstw 32-64-128"]["history"]],
           ["MLP 3072-512-256-10 (jak ćw. 4)", "CNN 32-64-128, filtr 3×3"])
    ax[1].legend(fontsize=8, loc="lower right")
    ax[0].set_title("bez regularyzacji, Adam 1e-3", fontsize=9)
    ax[1].set_title("linia ciągła: walidacja, przerywana: trening", fontsize=9)
    save(fig, "R0_mlp_vs_cnn.png")

    B = r["B_regularization"]
    group("B_regularization", ["bez regularyzacji (Adam)", "Dropout 0.3", "Dropout 0.5"],
          ["bez regularyzacji", "Dropout 0,3", "Dropout 0,5"], "R4_dropout.png", "CNN 32-64-128, 20 epok")
    group("B_regularization", ["bez regularyzacji (Adam)", "AdamW wd=0.01", "AdamW wd=0.1", "AdamW wd=0.5"],
          ["Adam (bez wd)", "AdamW wd = 0,01", "AdamW wd = 0,1", "AdamW wd = 0,5"], "R5_adamw.png",
          "CNN 32-64-128, 20 epok")
    group("B_regularization", ["bez regularyzacji (Adam)", "BatchNorm", "BN + Dropout 0.5",
                               "BN + Dropout 0.5 + AdamW 0.1"],
          ["bez regularyzacji", "BatchNorm", "BN + Dropout 0,5", "BN + Dropout 0,5 + AdamW 0,1"],
          "R6_batchnorm.png", "CNN 32-64-128, 20 epok")

    names = list(B)
    lab = ["bez reg.", "Drop 0,3", "Drop 0,5", "AdamW 0,01", "AdamW 0,1", "AdamW 0,5", "BN", "BN+Drop",
           "BN+Drop+AdamW"]
    best = [B[n]["summary"]["best_val_acc"] for n in names]
    fin = [B[n]["summary"]["final_val_acc"] for n in names]
    gap = [B[n]["summary"]["gap_acc"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].bar(x - 0.2, best, 0.4, label="najlepsza val acc", color=C(0))
    ax[0].bar(x + 0.2, fin, 0.4, label="val acc po 20. epoce", color=C(1))
    ax[0].set_ylim(0.70, 0.81)
    ax[0].set_xticks(x, lab, rotation=35, ha="right", fontsize=8)
    ax[0].legend(fontsize=8)
    ax[0].set_title("dokładność walidacyjna", fontsize=9)
    ax[1].bar(x, gap, 0.6, color=C(3))
    ax[1].set_xticks(x, lab, rotation=35, ha="right", fontsize=8)
    ax[1].set_title("luka train − val (dokładność, 20. epoka)", fontsize=9)
    save(fig, "R7_regularyzacja_podsumowanie.png")


SNAME = {"S0": "S0 od zera", "S1": "S1 zamrożony ekstraktor", "S2": "S2 pełne, LR 1e-3",
         "S3": "S3 zamrożony 2 ep. → LR 1e-4", "S4": "S4 różne LR + warmup"}


def part2(t):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.0))
    for row, arch in enumerate(("resnet18", "vgg11_bn")):
        keys = [f"{arch}|S{i}|128" for i in range(5) if f"{arch}|S{i}|128" in t]
        curves(ax[row, 0], ax[row, 1], [t[k]["history"] for k in keys], [SNAME[k.split("|")[1]] for k in keys])
        nm = "ResNet18" if arch == "resnet18" else "VGG11-BN"
        ax[row, 0].set_title(f"{nm}, 128 px: koszt", fontsize=9)
        ax[row, 1].set_title(f"{nm}, 128 px: dokładność (ciągła: walidacja, przerywana: trening)", fontsize=9)
        ax[row, 1].legend(fontsize=7.5, loc="lower right")
        ax[row, 0].set_ylim(0, 2.3)
    save(fig, "R8_strategie.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    res = [32, 64, 128, 224]
    for i, (arch, s, lab) in enumerate([("resnet18", "S4", "ResNet18, S4 (dotrenowany)"),
                                        ("resnet18", "S1", "ResNet18, S1 (zamrożony)"),
                                        ("vgg11_bn", "S4", "VGG11-BN, S4"),
                                        ("vgg11_bn", "S1", "VGG11-BN, S1"),
                                        ("resnet18", "S0", "ResNet18, S0 (od zera)")]):
        rr = [q for q in res if f"{arch}|{s}|{q}" in t]
        if not rr:
            continue
        ls = "-" if arch == "resnet18" else ":"
        ax[0].plot(rr, [t[f"{arch}|{s}|{q}"]["test_acc"] for q in rr], ls, marker="o", color=C(i), label=lab)
        ax[1].plot(rr, [np.mean(t[f"{arch}|{s}|{q}"]["history"]["epoch_time"]) for q in rr], ls, marker="o",
                   color=C(i), label=lab)
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xticks(res, [str(q) for q in res])
        a.set_xlabel("rozmiar obrazka na wejściu sieci [px]")
    ax[0].set_ylabel("dokładność testowa")
    ax[1].set_ylabel("czas epoki [s] (5000 obrazków, CPU)")
    ax[1].set_yscale("log")
    ax[0].legend(fontsize=8)
    save(fig, "R9_rozdzielczosc.png")


def part2_captum(c):
    meths = ["Saliency", "SmoothGrad", "GradCAM", "Occlusion", "losowa maska"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, arch in zip(ax, c):
        d = c[arch]["deletion_drop"]
        fr = sorted(d, key=float)
        for i, m in enumerate(meths):
            a.plot([100 * float(f) for f in fr], [d[f][m] for f in fr], "--" if m == "losowa maska" else "-",
                   marker="o", color="k" if m == "losowa maska" else C(i), label=m)
        nm = "ResNet18, 224 px" if arch == "resnet18" else "VGG11-BN, 128 px"
        a.set_title(f"{nm}: 100 obrazków testowych", fontsize=9)
        a.set_xlabel("zasłonięte najważniejsze kwadraty siatki 14×14 [%]")
        a.set_xticks([5, 10, 20])
    ax[0].set_ylabel("średni spadek p(klasa)")
    ax[0].legend(fontsize=8)
    save(fig, "R10_test_usuwania.png")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    r = load("results.json")
    if r:
        part1(r)
    t = load("results_transfer.json")
    if t:
        part2(t)
    c = load("results_captum.json")
    if c:
        part2_captum(c)
