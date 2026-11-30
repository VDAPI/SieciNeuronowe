# -*- coding: utf-8 -*-
"""SIECI NEURONOWE - cwiczenie 5, cz. 2: mapy istotnosci (Captum) dla dotrenowanych modeli.

Kod przygotowany z pomocą AI (Claude), zgodnie z pkt 11 regulaminu.

Uruchomienie:  python captum_maps.py      (wymaga modele/*.pt z transfer.py)
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import LayerAttribution, LayerGradCam, NoiseTunnel, Occlusion, Saliency

from transfer import MODELS_DIR, TransferNet, load_subsets, prep

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "results_captum.json")
PL = ["samolot", "samochód", "ptak", "kot", "jeleń", "pies", "żaba", "koń", "statek", "ciężarówka"]
NAME = {"resnet18": "ResNet18", "vgg11_bn": "VGG11-BN"}

CONFIGS = [
    ("resnet18", 224, "resnet18_S4_224.pt", "features.layer4", 45, 22),
    ("vgg11_bn", 128, "vgg11_bn_S4_128.pt", "features.0.27", 26, 13),
]


def get_module(model, path):
    m = model
    for p in path.split("."):
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return m


def to_img(xb):
    """uint8 (3,32,32) -> obraz float HxWx3 w rozdzielczosci res (do podkladu pod mape)."""
    return xb.permute(1, 2, 0).numpy() / 255.0


class Explainer:
    def __init__(self, model, layer, res, occ_win, occ_stride):
        self.model, self.res = model, res
        self.sal = Saliency(model)
        self.nt = NoiseTunnel(self.sal)
        self.gc = LayerGradCam(model, layer)
        self.occ = Occlusion(model)
        self.win, self.stride = occ_win, occ_stride

    def saliency(self, x, t):
        return self.sal.attribute(x, target=t, abs=True).amax(1)[0]

    def smoothgrad(self, x, t):
        a = self.nt.attribute(x, nt_type="smoothgrad", nt_samples=20, stdevs=0.2, target=t)
        return a.abs().amax(1)[0]

    def gradcam(self, x, t):
        a = self.gc.attribute(x, target=t, relu_attributions=True)
        return LayerAttribution.interpolate(a, (self.res, self.res), interpolate_mode="bilinear")[0, 0]

    def occlusion(self, x, t):
        a = self.occ.attribute(x, target=t, sliding_window_shapes=(3, self.win, self.win),
                               strides=(3, self.stride, self.stride), baselines=0.0,
                               perturbations_per_eval=32)
        return a.sum(1)[0]


def norm01(a):
    a = a.detach().numpy()
    return (a - a.min()) / (a.max() - a.min() + 1e-12)


def show_map(ax, img, amap, signed=False):
    ax.imshow(img)
    a = amap.detach().numpy()
    if signed:
        m = np.abs(a).max() + 1e-12
        ax.imshow(a, cmap="RdBu_r", vmin=-m, vmax=m, alpha=0.6)
    else:
        ax.imshow(norm01(amap), cmap="jet", alpha=0.5)
    ax.set_xticks([]); ax.set_yticks([])


def explain_figure(ex, X, y, pred, prob, idxs, fname, title, wrong=False):
    cols = ["obraz", "Saliency", "SmoothGrad", "GradCAM (predykcja)", "Occlusion (predykcja)"]
    if wrong:
        cols.insert(4, "GradCAM (prawdziwa)")
    fig, axes = plt.subplots(len(idxs), len(cols), figsize=(2.05 * len(cols), 2.15 * len(idxs)))
    for r, i in enumerate(idxs):
        x = prep(X[i:i + 1], ex.res).requires_grad_()
        img = F.interpolate(X[i:i + 1].float() / 255, size=(ex.res, ex.res), mode="bilinear",
                            align_corners=False)[0].permute(1, 2, 0).numpy()
        p = int(pred[i])
        maps = [ex.saliency(x, p), ex.smoothgrad(x, p), ex.gradcam(x, p)]
        if wrong:
            maps.append(ex.gradcam(x, int(y[i])))
        maps.append(ex.occlusion(x.detach(), p))
        ax = axes[r]
        ax[0].imshow(img); ax[0].set_xticks([]); ax[0].set_yticks([])
        ax[0].set_ylabel(f"prawdziwa: {PL[int(y[i])]}\npredykcja: {PL[p]} ({prob[i]:.2f})", fontsize=8)
        for c, m in enumerate(maps, start=1):
            show_map(ax[c], img, m, signed=(c == len(maps)))
        if r == 0:
            for c, name in enumerate(cols):
                ax[c].set_title(name, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=140)
    plt.close(fig)


def deletion_test(ex, X, pred, idxs, fracs=(0.05, 0.10, 0.20), grid=14):
    """Test usuwania: obraz dzielimy na siatke grid x grid kwadratow, kazdy kwadrat dostaje sume
    wartosci mapy. Zaslaniamy (wartosc 0 = srednia ImageNet) frac najwazniejszych kwadratow i mierzymy
    spadek p(klasa). Kwadraty, a nie pojedyncze piksele: losowo rozrzucone zera same w sobie mocno
    psuja obraz, wiec porownanie z losowa maska byloby niesprawiedliwe.
    """
    methods = {"Saliency": ex.saliency, "SmoothGrad": ex.smoothgrad, "GradCAM": ex.gradcam,
               "Occlusion": ex.occlusion}
    drops = {f: {m: [] for m in list(methods) + ["losowa maska"]} for f in fracs}
    times = {m: 0.0 for m in methods}
    g = torch.Generator().manual_seed(0)
    for i in idxs:
        x = prep(X[i:i + 1], ex.res)
        p = int(pred[i])
        with torch.no_grad():
            p0 = F.softmax(ex.model(x), 1)[0, p].item()
        for m, fn in list(methods.items()) + [("losowa maska", None)]:
            if fn is None:
                cell = torch.rand(grid * grid, generator=g)
            else:
                t = time.time()
                amap = fn(x.clone().requires_grad_() if m != "Occlusion" else x, p).detach()
                times[m] += time.time() - t
                cell = F.adaptive_avg_pool2d(amap[None, None], grid).flatten()
            order = cell.argsort(descending=True)
            for f in fracs:
                mask = torch.ones(grid * grid)
                mask[order[:round(f * grid * grid)]] = 0
                mask = F.interpolate(mask.view(1, 1, grid, grid), size=(ex.res, ex.res), mode="nearest")
                with torch.no_grad():
                    p1 = F.softmax(ex.model(x * mask), 1)[0, p].item()
                drops[f][m].append(p0 - p1)
    return ({str(f): {m: float(np.mean(v)) for m, v in d.items()} for f, d in drops.items()},
            {m: t / len(idxs) for m, t in times.items()})


def confusion(y, pred):
    cm = np.zeros((10, 10), dtype=int)
    for a, b in zip(y.tolist(), pred.tolist()):
        cm[a, b] += 1
    return cm


def main():
    torch.set_num_threads(8)
    torch.manual_seed(0)
    os.makedirs(FIG, exist_ok=True)
    _, _, (Xte, yte) = load_subsets()
    out = {}
    for arch, res, wfile, lpath, win, stride in CONFIGS:
        model = TransferNet(arch, pretrained=False)
        model.load_state_dict(torch.load(os.path.join(MODELS_DIR, wfile), map_location="cpu"))
        model.eval()
        for mod in model.modules():
            if isinstance(mod, torch.nn.ReLU):
                mod.inplace = False
        with torch.no_grad():
            logits = torch.cat([model(prep(Xte[i:i + 200], res)) for i in range(0, len(yte), 200)])
        probs = F.softmax(logits, 1)
        prob, pred = probs.max(1)
        acc = (pred == yte).float().mean().item()
        print(f"{arch} {res}px: test acc {acc:.4f}", flush=True)
        ex = Explainer(model, get_module(model, lpath), res, win, stride)

        ok = [i for i in prob.argsort(descending=True).tolist() if pred[i] == yte[i]]
        bad = [i for i in prob.argsort(descending=True).tolist() if pred[i] != yte[i]]

        def distinct(lst, n, key):
            seen, res_ = set(), []
            for i in lst:
                if key(i) not in seen:
                    seen.add(key(i)); res_.append(i)
                if len(res_) == n:
                    break
            return res_
        ok_sel = distinct(ok, 5, lambda i: int(yte[i]))
        bad_sel = distinct(bad, 5, lambda i: int(yte[i]))
        explain_figure(ex, Xte, yte, pred, prob, ok_sel, f"E_{arch}_poprawne.png",
                       f"{NAME[arch]}, {res} px: mapy istotności dla poprawnych predykcji")
        explain_figure(ex, Xte, yte, pred, prob, bad_sel, f"E_{arch}_bledne.png",
                       f"{NAME[arch]}, {res} px: mapy istotności dla błędnych predykcji (najpewniejsze pomyłki)", wrong=True)

        g = torch.Generator().manual_seed(1)
        sample = torch.randperm(len(yte), generator=g)[:int(os.environ.get("N_DELETION", 100))].tolist()
        drops, times = deletion_test(ex, Xte, pred, sample)
        print("  spadek p(klasa) po zaslonieciu 5/10/20% kwadratow siatki 14x14:", drops, "\n  czas [s/obraz]:", times, flush=True)
        cm = confusion(yte, pred)
        out[arch] = {"res": res, "test_acc": acc, "gradcam_layer": lpath, "occlusion_window": win,
                     "occlusion_stride": stride, "deletion_drop": drops, "time_per_image_s": times,
                     "confusion": cm.tolist(),
                     "examples_ok": [{"idx": i, "true": PL[int(yte[i])], "pred": PL[int(pred[i])],
                                      "prob": float(prob[i])} for i in ok_sel],
                     "examples_bad": [{"idx": i, "true": PL[int(yte[i])], "pred": PL[int(pred[i])],
                                       "prob": float(prob[i])} for i in bad_sel]}
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    print("zapisano", OUT)


if __name__ == "__main__":
    main()
