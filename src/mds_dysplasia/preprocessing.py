"""Data preparation utilities: Excel conversion, Pascal VOC cell cropping, and stratified CV."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .labels import BINARY_FLAG_CODES, CSV_COLUMNS


def excel_to_csv(
    excel_path: str | Path,
    output_csv: str | Path | None = None,
    skip_rows: int = 1,
) -> pd.DataFrame:
    """Convert morphologist Excel annotation sheet to a 34-column CSV table.

    Each row in the Excel sheet starts with `Filename`, followed by variable-length
    tag entries: binary cell-type tags (e.g. `0g`, `img`, `Z`) set column=1, whereas
    graded dysplasia tags (e.g. `L`, `2`, `J`, `3`) are followed by their integer grade (1-3).
    """
    raw = pd.read_excel(excel_path, header=None, skiprows=skip_rows)
    col_to_idx = {code: idx for idx, code in enumerate(CSV_COLUMNS)}
    records: list[dict[str, str | int]] = []

    for _, row in raw.iterrows():
        first_cell = row.iat[0]
        if pd.isna(first_cell):
            continue
        filename = str(first_cell).strip()
        if not filename:
            continue

        vec = [0] * len(CSV_COLUMNS)
        i = 1
        n_cols = len(row)
        while i < n_cols:
            val = row.iat[i]
            if pd.isna(val):
                i += 1
                continue
            token = str(val).strip()
            if token in BINARY_FLAG_CODES:
                vec[col_to_idx[token]] = 1
                i += 1
            elif token in col_to_idx:
                grade = 1
                if i + 1 < n_cols and not pd.isna(row.iat[i + 1]):
                    try:
                        grade = int(float(row.iat[i + 1]))
                        i += 2
                    except ValueError:
                        i += 1
                else:
                    i += 1
                vec[col_to_idx[token]] = grade
            else:
                i += 1

        rec: dict[str, str | int] = {"Filename": filename}
        rec.update(zip(CSV_COLUMNS, vec, strict=True))
        records.append(rec)

    out_df = pd.DataFrame(records, columns=["Filename", *CSV_COLUMNS])
    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False, encoding="utf-8")
    return out_df


def crop_pascal_voc(
    data_dir: str | Path,
    output_dir: str | Path,
    margin: int = 20,
    labels_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Crop single-cell images from microscopic field images using Pascal VOC XML detections."""
    src_root = Path(data_dir)
    dst_root = Path(output_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int]] = []
    for xml_path in sorted(src_root.rglob("*.xml")):
        img_candidates = [
            xml_path.with_suffix(".jpg"),
            xml_path.with_suffix(".jpeg"),
            xml_path.with_suffix(".png"),
        ]
        img_path = next((p for p in img_candidates if p.is_file()), None)
        if img_path is None:
            continue

        tree = ET.parse(xml_path)
        root_el = tree.getroot()
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            for obj in root_el.findall("object"):
                name = (obj.findtext("name") or "cell").strip()
                bbox = obj.find("bndbox")
                if bbox is None:
                    continue
                xmin = int(float(bbox.findtext("xmin", "0")))
                ymin = int(float(bbox.findtext("ymin", "0")))
                xmax = int(float(bbox.findtext("xmax", "0")))
                ymax = int(float(bbox.findtext("ymax", "0")))

                left = max(0, xmin - margin)
                top = max(0, ymin - margin)
                right = min(w, xmax + margin)
                bottom = min(h, ymax + margin)
                if right <= left or bottom <= top:
                    continue

                crop_name = f"{xml_path.stem}_{name}_{ymin:04d}_{xmin:04d}.jpg"
                rgb.crop((left, top, right, bottom)).save(dst_root / crop_name, quality=95)
                rows.append({
                    "Filename": crop_name,
                    "source_image": img_path.name,
                    "detector_label": name,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                })

    summary_df = pd.DataFrame(rows)
    if labels_csv is not None:
        csv_path = Path(labels_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(csv_path, index=False, encoding="utf-8")
    return summary_df


def _builtin_iterative_stratification(
    y_binary: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sechidis et al. (2011) greedy iterative multi-label stratification in pure NumPy."""
    rng = np.random.default_rng(seed)
    n_samples, n_labels = y_binary.shape
    assigned_fold = np.full(n_samples, -1, dtype=np.int64)

    desired_per_fold = np.full(n_splits, n_samples / n_splits, dtype=np.float64)
    desired_label_per_fold = np.outer(
        np.ones(n_splits, dtype=np.float64) / n_splits,
        y_binary.sum(axis=0).astype(np.float64),
    )

    unassigned = np.ones(n_samples, dtype=bool)
    while np.any(unassigned):
        remaining_y = y_binary[unassigned]
        label_counts = remaining_y.sum(axis=0)
        positive_labels = np.where(label_counts > 0)[0]

        if len(positive_labels) == 0:
            # Assign samples that have no active binary indicators
            rem_indices = np.where(unassigned)[0]
            rng.shuffle(rem_indices)
            for idx in rem_indices:
                fold = int(np.argmax(desired_per_fold))
                assigned_fold[idx] = fold
                unassigned[idx] = False
                desired_per_fold[fold] -= 1.0
            break

        # Pick rarest remaining positive label
        min_count = label_counts[positive_labels].min()
        rarest_candidates = positive_labels[label_counts[positive_labels] == min_count]
        chosen_label = int(rng.choice(rarest_candidates))

        sample_candidates = np.where(unassigned & (y_binary[:, chosen_label] > 0))[0]
        rng.shuffle(sample_candidates)
        for idx in sample_candidates:
            best_folds = np.where(
                desired_label_per_fold[:, chosen_label]
                == desired_label_per_fold[:, chosen_label].max()
            )[0]
            if len(best_folds) > 1:
                sub_cap = desired_per_fold[best_folds]
                best_folds = best_folds[np.where(sub_cap == sub_cap.max())[0]]
            fold = int(rng.choice(best_folds))

            assigned_fold[idx] = fold
            unassigned[idx] = False
            desired_per_fold[fold] -= 1.0
            active_cols = y_binary[idx] > 0
            desired_label_per_fold[fold, active_cols] -= 1.0

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(n_samples)
    for fold in range(n_splits):
        test_idx = all_idx[assigned_fold == fold]
        train_idx = all_idx[assigned_fold != fold]
        splits.append((train_idx, test_idx))
    return splits


def stratified_kfold_split(
    csv_path: str | Path,
    output_dir: str | Path,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[Path, Path]]:
    """Split a 34-label CSV into `n_splits` stratified folds (`train_cv{k}.csv`, `test_cv{k}.csv`).

    Uses `iterative-stratification` (`iterstrat`) when installed, falling back to
    built-in Sechidis et al. (2011) iterative multi-label stratification.
    """
    df = pd.read_csv(csv_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Encode multi-grade columns as one-hot indicators per grade so rare DG1/DG2/DG3 strata balance evenly
    raw_vals = df.iloc[:, 1:].to_numpy(dtype=np.int64)
    indicator_cols: list[np.ndarray] = []
    for col_idx in range(raw_vals.shape[1]):
        col = raw_vals[:, col_idx]
        max_g = int(col.max())
        for g in range(1, max_g + 1):
            indicator_cols.append((col == g).astype(np.int64))
    y_indicators = (
        np.column_stack(indicator_cols)
        if indicator_cols
        else np.zeros((len(df), 1), dtype=np.int64)
    )

    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

        mskf = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_indices = list(mskf.split(df, y_indicators))
    except ImportError:
        split_indices = _builtin_iterative_stratification(y_indicators, n_splits=n_splits, seed=seed)

    written_paths: list[tuple[Path, Path]] = []
    for fold, (train_idx, test_idx) in enumerate(split_indices):
        train_path = out_dir / f"train_cv{fold}.csv"
        test_path = out_dir / f"test_cv{fold}.csv"
        df.iloc[train_idx].to_csv(train_path, index=False, encoding="utf-8")
        df.iloc[test_idx].to_csv(test_path, index=False, encoding="utf-8")
        written_paths.append((train_path, test_path))
    return written_paths
