"""Synthetic single-cell dataset generator for reproducible testing without patient data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from .labels import CSV_COLUMNS
from .preprocessing import stratified_kfold_split


def _draw_synthetic_cell(rng: np.random.Generator, kind: str, dg_grade: int = 0, size: int = 160) -> Image.Image:
    """Synthesize a stylized single blood cell patch on a smear-colored background."""
    bg_rgb = rng.integers(212, 228, size=3)
    img = Image.new("RGB", (size, size), tuple(int(c) for c in bg_rgb))
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2

    if kind == "neutrophil":
        # Cytoplasm
        r_cyto = int(rng.integers(46, 56))
        cyto_color = (232, 206, 218) if dg_grade == 0 else (225, 218, 228)
        draw.ellipse((cx - r_cyto, cy - r_cyto, cx + r_cyto, cy + r_cyto), fill=cyto_color)

        # Granules decrease monotonically from DG0 -> DG3
        granule_counts = {0: 140, 1: 65, 2: 22, 3: 3}
        n_granules = granule_counts.get(dg_grade, 0)
        for _ in range(n_granules):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(12, r_cyto - 5)
            gx = int(cx + rad * np.cos(ang))
            gy = int(cy + rad * np.sin(ang))
            draw.ellipse((gx - 1, gy - 1, gx + 2, gy + 2), fill=(196, 112, 148))

        # Segmented dark-purple nucleus (2-4 lobes)
        n_lobes = int(rng.integers(2, 5))
        for k in range(n_lobes):
            ang = 2 * np.pi * k / n_lobes + rng.uniform(-0.3, 0.3)
            lx = int(cx + 15 * np.cos(ang))
            ly = int(cy + 15 * np.sin(ang))
            lr = int(rng.integers(12, 16))
            draw.ellipse((lx - lr, ly - lr, lx + lr, ly + lr), fill=(88, 42, 125))
    elif kind == "erythroid":
        r_cyto = int(rng.integers(36, 46))
        draw.ellipse((cx - r_cyto, cy - r_cyto, cx + r_cyto, cy + r_cyto), fill=(190, 175, 205))
        nr = int(r_cyto * 0.62)
        draw.ellipse((cx - nr, cy - nr, cx + nr, cy + nr), fill=(62, 28, 96))
    elif kind == "megakaryocyte":
        r_cyto = int(rng.integers(58, 68))
        draw.ellipse((cx - r_cyto, cy - r_cyto, cx + r_cyto, cy + r_cyto), fill=(222, 188, 212))
        nr = int(r_cyto * 0.52)
        draw.ellipse((cx - nr, cy - nr, cx + nr, cy + nr), fill=(95, 48, 132))
    else:  # lymphocyte / immature granulocyte / RBC
        r_cyto = int(rng.integers(32, 42))
        draw.ellipse((cx - r_cyto, cy - r_cyto, cx + r_cyto, cy + r_cyto), fill=(185, 198, 228))
        nr = int(r_cyto * 0.78)
        draw.ellipse((cx - nr, cy - nr, cx + nr, cy + nr), fill=(72, 45, 130))

    return img.filter(ImageFilter.GaussianBlur(radius=0.8))


def generate_synthetic_dataset(
    output_dir: str | Path,
    num_samples: int = 80,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Path]:
    """Create a synthetic 34-label single-cell dataset and 5-fold stratified split.

    All images and annotations are 100% computer-generated (zero real patient data).
    """
    out_root = Path(output_dir)
    img_dir = out_root / "images"
    cv_dir = out_root / "cv"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    col_to_idx = {c: i for i, c in enumerate(CSV_COLUMNS)}
    records: list[dict[str, str | int]] = []

    # Ensure every DG grade (0, 1, 2, 3) and every lineage has enough samples for 5-fold CV
    n_dg1 = max(n_splits, num_samples // 10)
    n_dg2 = max(n_splits, num_samples // 8)
    n_dg3 = max(n_splits, num_samples // 12)
    n_nn = max(n_splits, num_samples // 5)
    n_ery = max(n_splits, num_samples // 6)
    n_meg = max(n_splits, num_samples // 10)
    n_other = max(n_splits, num_samples - (n_dg1 + n_dg2 + n_dg3 + n_nn + n_ery + n_meg))

    specs: list[tuple[str, str, int]] = (
        [("neutrophil", "0g", 1)] * n_nn
        + [("neutrophil", "L", 1)] * n_dg1
        + [("neutrophil", "L", 2)] * n_dg2
        + [("neutrophil", "L", 3)] * n_dg3
        + [("erythroid", "0e", 1)] * n_ery
        + [("megakaryocyte", "0m", 1)] * n_meg
        + [("other", "img", 1)] * n_other
    )
    rng.shuffle(specs)

    for idx, (kind, label_code, val) in enumerate(specs):
        fname = f"synth_cell_{idx:04d}.jpg"
        dg_grade = val if label_code == "L" else 0
        img = _draw_synthetic_cell(rng, kind=kind, dg_grade=dg_grade)
        img.save(img_dir / fname, quality=95)

        vec = [0] * len(CSV_COLUMNS)
        vec[col_to_idx[label_code]] = val
        if label_code == "L" and dg_grade >= 2 and rng.random() < 0.3:
            vec[col_to_idx["J"]] = int(rng.integers(1, 3))  # Concomitant HS in some cells
        row: dict[str, str | int] = {"Filename": fname}
        row.update(zip(CSV_COLUMNS, vec, strict=True))
        records.append(row)

    csv_path = out_root / "annotations.csv"
    pd.DataFrame(records, columns=["Filename", *CSV_COLUMNS]).to_csv(csv_path, index=False, encoding="utf-8")
    stratified_kfold_split(csv_path, cv_dir, n_splits=n_splits, seed=seed)

    return {
        "root": out_root,
        "images": img_dir,
        "annotations": csv_path,
        "cv_dir": cv_dir,
    }
