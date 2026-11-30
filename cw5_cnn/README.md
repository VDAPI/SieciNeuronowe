# Ćwiczenie 5 – sieci konwolucyjne i transfer learning (CIFAR10)

Kod przygotowany z pomocą AI (Claude), zgodnie z pkt 11 regulaminu.

| plik | co robi |
|---|---|
| `cnn.py` | cz. 1: CNN – liczba kanałów, warstw, rozmiar filtra; regularyzacja (Dropout, AdamW, BatchNorm) → `results.json` |
| `transfer.py` | cz. 2: ResNet18 i VGG11-BN z wagami ImageNet, 5 strategii dotrenowania, rozdzielczość 32/64/128/224 px → `results_transfer.json`, `modele/*.pt` |
| `captum_maps.py` | cz. 2: Saliency, SmoothGrad, Layer GradCAM, Occlusion, test usuwania → `results_captum.json`, `figures/E_*.png` |
| `wykresy_raport.py` | wykresy do raportu z plików JSON → `figures/R*.png` |
| `pdf/` | HTML raportu i materiałów do nauki + `zbuduj_pdf.py` (Edge headless → PDF) |
| `raport_cw5_prezentacja.pdf` | raport do prezentacji |
| `NAUKA_cw5.pdf` | teoria od podstaw, pytania kontrolne, plan omówienia kodu |

Uruchomienie (z folderu `cw5_cnn`, wspólne `.venv` w katalogu repozytorium, dodatkowo `pip install captum`):

```
..\.venv\Scripts\python.exe cnn.py            # ok. 2 h na CPU
..\.venv\Scripts\python.exe transfer.py       # ok. 1,5 h na CPU, przerwany przebieg można wznowić
..\.venv\Scripts\python.exe captum_maps.py    # kilka minut
..\.venv\Scripts\python.exe wykresy_raport.py
..\.venv\Scripts\python.exe pdf\zbuduj_pdf.py
```

Cz. 2 uczona na zbalansowanym podzbiorze (5000 / 1000 / 2000 obrazków) ze względu na CPU.
