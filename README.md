# Medical Imaging Transfer Learning — X-ray Segmentation to Cancer Classification

Two-stage experiment testing whether a segmentation encoder trained on one medical imaging task transfers usefully to classification on a different one.

**Stage 1 — Chest X-ray segmentation.** A U-Net with a ResNet34 encoder (trained from scratch, single-channel input) segments chest X-rays into three classes: Non-Covid, Non-Covid Pneumonia, and Covid. 15 epochs, Adam @ 1e-4, 256x256 input.

**Stage 2 — Transfer to bone cancer classification.** That trained encoder is loaded into a ResNet34 classifier and fine-tuned for binary bone-cancer classification on a separate dataset.

## Results

### Stage 1 — segmentation

| Class | Precision | Recall | Dice / F1 |
|---|---|---|---|
| Non-Covid | 0.995 | 0.994 | 0.995 |
| Non-Covid Pneumonia | 0.000 | 0.000 | 0.000 |
| Covid | 0.972 | 0.981 | 0.976 |

Mean Dice **0.65**.

Pixel accuracy on this set is 98.75%, but the class distribution makes that figure uninformative: the pneumonia class accounts for 31,841 pixels against 19.8M for the background class, so a model that never predicts it still scores ~99% on pixels. Dice is the appropriate metric here. The pneumonia class is a failure case — class-weighted or focal loss is the likely fix.

### Stage 2 — transfer to bone cancer classification

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Cancer | 0.95 | 0.94 | 0.94 | 398 |
| Normal | 0.95 | 0.96 | 0.95 | 484 |
| **Accuracy** | | | **0.95** | 882 |

Validation accuracy 94.78% after 10 epochs.

## Motivation

Medical imaging data rarely leaves the institution that holds it, so pretraining on available data and transferring is often the only practical option. This tests whether that transfer buys anything across two unrelated imaging tasks.

## Running it

Open the notebook and run top to bottom. Dataset paths are hardcoded at the top of each stage and need changing. GPU required in practice — trained on an RTX 4060.

---

Coursework project — B.Tech CSE (AI & ML), Woxsen University.
