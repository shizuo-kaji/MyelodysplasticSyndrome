# AKIRA: Bone Marrow Dysplasia Assessment with CNN

PyTorch companion code for:

> **Assessment of dysplasia in bone marrow smear with convolutional neural network**  
> Jinichi Mori, Shizuo Kaji, Hiroki Kawai, Satoshi Kida, Masaharu Tsubokura, Masahiko Fukatsu, Kayo Harada, Hideyoshi Noji, Takayuki Ikezoe, Tomoya Maeda & Akira Matsuda  
> *Scientific Reports* **10**, 14734 (2020) — https://doi.org/10.1038/s41598-020-71752-x

*(For our follow-up study on whole-slide images and red blood cell morphology, see [`shizuo-kaji/MDS_WSI`](https://github.com/shizuo-kaji/MDS_WSI).)*

---

## Method Overview

![AKIRA Pipeline Scheme](assets/scheme.svg)

**AKIRA** scores single blood cells cropped from 100× May–Grünwald–Giemsa–stained bone marrow smears across **34 morphological and dysplasia labels** (0–3 severity scale), focusing on **decreased granules (`DG` / CSV column `L`)** in neutrophils:

- **Smear-Canvas Pasting (`00background.jpg`)**: Cropped cells are pasted onto a blank smear background before rotation (`±180°`), flipping, shifting, and scale jitter (`0.8–1.2×`) to avoid boundary artifacts.
- **Weighted Quartic Regression**: An ImageNet-pretrained `ResNet-152` regressor outputs 34 grade-scaled sigmoid scores and is trained with a **weighted mean quartic loss** ($\frac{1}{34}\sum_j w_j |y_j - \hat{y}_j|^4$, $w_{\text{DG}} = 10$) plus rare-grade oversampling (`DG1–3`).
- **16-Angle Ensemble & Lineage Gating**: Inference evaluates 16 rotations ($22.5^\circ \times k$) per cell; if any non-granulocytic lineage (`e`, `m`, `o`) exceeds the `DG` score, the final `DG` score is set to `0`.
- **Doctor-in-the-Loop**: High-discrepancy predictions are exported so morphologists can audit potential label errors and iteratively refine the dataset.

---

## Installation

```bash
pip install -e .
# Optional extras (timm backbones, iterative-stratification, Excel .xlsx reader):
pip install -e ".[extra]"
```

---

## Quickstart (Synthetic Data)

No clinical cell images are included in this repository (only the blank smear canvas `00background.jpg`). You can run an end-to-end demo using synthetic cell images:

```bash
# 1. Generate synthetic single-cell images, 34-label CSV, and 5-fold stratified split
mds-dysplasia generate-dummy --output-dir dummy_data --num-samples 80

# 2. Train and evaluate Fold 0 (use --arch resnet152 --epochs 120 for full paper settings)
mds-dysplasia train \
  --cv-dir dummy_data/cv --fold 0 \
  --image-root dummy_data/images \
  --arch resnet18 --epochs 5 \
  --output-dir outputs/demo

# 3. Compute DG1-3 / DG2-3 metrics, ROC curve, and Grad-CAM++ visualization
mds-dysplasia evaluate outputs/demo/predictions.csv --target DG --roc-plot outputs/demo/roc.png
mds-dysplasia gradcam -m outputs/demo/model_best.pt -i dummy_data/images/synth_cell_0000.jpg -o outputs/demo/gradcam.png
```

---

## Using Your Own Data

1. **Input format**: A folder of cropped single-cell images and a CSV with `Filename` followed by the 34 label columns defined in [`src/mds_dysplasia/labels.py`](src/mds_dysplasia/labels.py):
   ```csv
   Filename,0e,A,B,C,D,E,G,X,Y,giant,0g,J,K,L,P,Q,R,Z,0m,S,T,U,V,img,pla,lym,mei,eos,his,mon,bas,div,rbc,plt
   cell_0001.jpg,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
   ```
   *(Optional helpers: `mds-dysplasia crop-voc` crops cells from Pascal VOC detector XMLs; `mds-dysplasia excel-to-csv` converts morphologist Excel sheets into the 34-column CSV.)*

2. **5-fold cross-validation (paper settings)**:
   ```bash
   mds-dysplasia split-cv data/annotations.csv --output-dir data/cv --n-splits 5
   mds-dysplasia train --cv-dir data/cv --image-root data/cells --arch resnet152 --epochs 120 --output-dir outputs/cv5
   ```
   Results (`cv_oof_predictions.csv`, `cv_metrics.json`, `cv_roc_curve.png`, and `cv_doctor_in_the_loop_candidates.csv`) are saved to `outputs/cv5/`.

---

## Data Availability

Clinical bone marrow smear datasets are not publicly distributed due to patient privacy. As stated in the paper, the datasets used in the study are available from the corresponding author upon reasonable request.

## Citation

Mori, J., Kaji, S., Kawai, H., Kida, S., Tsubokura, M., Fukatsu, M., Harada, K., Noji, H., Ikezoe, T., Maeda, T., & Matsuda, A. Assessment of dysplasia in bone marrow smear with convolutional neural network. *Scientific Reports* **10**, 14734 (2020). https://doi.org/10.1038/s41598-020-71752-x

```bibtex
@article{mori2020assessment,
  title   = {Assessment of dysplasia in bone marrow smear with convolutional neural network},
  author  = {Mori, Jinichi and Kaji, Shizuo and Kawai, Hiroki and Kida, Satoshi and Tsubokura, Masaharu and Fukatsu, Masahiko and Harada, Kayo and Noji, Hideyoshi and Ikezoe, Takayuki and Maeda, Tomoya and Matsuda, Akira},
  journal = {Scientific Reports},
  volume  = {10},
  number  = {1},
  pages   = {14734},
  year    = {2020},
  doi     = {10.1038/s41598-020-71752-x}
}
```

## Acknowledgments & License

The refactoring and PyTorch modernization of this repository (originally implemented in Chainer) were assisted by Google Gemini. Released under the [MIT License](LICENSE).
