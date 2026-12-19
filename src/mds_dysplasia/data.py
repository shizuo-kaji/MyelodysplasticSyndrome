"""Dataset, smear-background pasting, rare-grade oversampling, and 16-angle TTA."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .labels import CATEGORY_SLICES, CSV_COLUMNS, MAX_VALUES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_background_path() -> Path | None:
    """Locate the publicly released blank smear background `00background.jpg` if present."""
    candidates = [
        Path.cwd() / "00background.jpg",
        Path(__file__).resolve().parents[2] / "00background.jpg",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_background_image(bg_path: str | Path | None, canvas_size: int = 1024) -> Image.Image:
    """Load smear background canvas onto which cropped cells are centered before rotation."""
    resolved = Path(bg_path) if bg_path is not None else default_background_path()
    if resolved is not None and resolved.is_file():
        with Image.open(resolved) as im:
            return im.convert("RGB").copy()
    return Image.new("RGB", (canvas_size, canvas_size), color=(220, 215, 222))


def paste_on_background(
    cell_img: Image.Image,
    bg_img: Image.Image,
    scale_to: int = 232,
    jitter_factor: float = 1.0,
) -> Image.Image:
    """Scale a cropped single-cell image and paste it in the center of a field background."""
    canvas = bg_img.copy()
    bg_w, bg_h = canvas.size
    w0, h0 = cell_img.size
    target_long_side = max(8, int(round(scale_to * jitter_factor)))
    scale = target_long_side / max(w0, h0)
    new_w = max(1, min(bg_w, int(round(w0 * scale))))
    new_h = max(1, min(bg_h, int(round(h0 * scale))))
    resized = cell_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    left = (bg_w - new_w) // 2
    top = (bg_h - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


def _center_crop_pil(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    left = (w - size) // 2
    top = (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def _random_crop_pil(img: Image.Image, size: int, rng: random.Random) -> Image.Image:
    w, h = img.size
    if w <= size or h <= size:
        return _center_crop_pil(img, size)
    left = rng.randint(0, w - size)
    top = rng.randint(0, h - size)
    return img.crop((left, top, left + size, top + size))


def pil_to_normalized_tensor(img: Image.Image) -> torch.Tensor:
    tensor = TF.to_tensor(img)
    return TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)


def build_tta_batch(
    cell_img: Image.Image,
    bg_img: Image.Image,
    num_rotations: int = 16,
    scale_to: int = 232,
    crop_size: int = 224,
) -> torch.Tensor:
    """Create `num_rotations` (default 16, every 22.5 deg) rotated tensors for one cell image."""
    pasted = paste_on_background(cell_img, bg_img, scale_to=scale_to, jitter_factor=1.0)
    tensors: list[torch.Tensor] = []
    for k in range(num_rotations):
        angle = (360.0 / num_rotations) * k
        rotated = pasted.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
        cropped = _center_crop_pil(rotated, crop_size)
        tensors.append(pil_to_normalized_tensor(cropped))
    return torch.stack(tensors, dim=0)


class SingleCellDysplasiaDataset(Dataset):
    """Training dataset with rare-grade oversampling, background pasting, and geometric augmentation."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_root: str | Path,
        bg_image: str | Path | None = None,
        task: str = "regression",
        case: str = "all",
        target_idx: int = 13,
        augment: str = "equal",
        scale_to: int = 232,
        crop_size: int = 224,
        scaling_jitter: float = 0.2,
        random_translate: int = 8,
        is_training: bool = True,
        seed: int = 42,
    ) -> None:
        self.image_root = Path(image_root)
        self.bg_img = load_background_image(bg_image)
        self.task = task
        self.case = case
        self.target_idx = int(target_idx)
        self.scale_to = int(scale_to)
        self.crop_size = int(crop_size)
        self.scaling_jitter = float(scaling_jitter)
        self.random_translate = int(random_translate) if is_training else 0
        self.is_training = bool(is_training)
        self.rng = random.Random(seed)

        work_df = df.copy()
        expected_cols = len(CSV_COLUMNS)
        if work_df.shape[1] < expected_cols + 1:
            raise ValueError(
                f"Expected CSV with Filename + {expected_cols} label columns, got {work_df.shape[1]} columns."
            )

        if self.is_training and augment == "equal":
            max_grade = int(round(MAX_VALUES[self.target_idx]))
            grade_col = work_df.columns[self.target_idx + 1]
            buckets = [work_df[work_df[grade_col] == g] for g in range(max_grade + 1)]
            base_count = len(buckets[0])
            extra_frames = [work_df]
            for g in range(1, max_grade + 1):
                n_g = len(buckets[g])
                if n_g > 0 and base_count > n_g:
                    repeats = (base_count // n_g) - 1
                    if repeats > 0:
                        extra_frames.extend([buckets[g]] * repeats)
            work_df = pd.concat(extra_frames, ignore_index=True)
        elif self.is_training and augment.isdigit() and int(augment) > 1:
            work_df = pd.concat([work_df] * int(augment), ignore_index=True)

        self.filenames: list[str] = work_df.iloc[:, 0].astype(str).tolist()
        raw_labels = work_df.iloc[:, 1 : 1 + expected_cols].to_numpy(dtype=np.float32)

        if self.task == "lineage4":
            active_idx = np.argmax(raw_labels, axis=1)
            lineage = np.zeros(len(raw_labels), dtype=np.int64)
            lineage[active_idx > 9] = 1
            lineage[active_idx > 17] = 2
            lineage[active_idx > 22] = 3
            self.targets = torch.from_numpy(lineage)
            self.num_outputs = 4
            self.output_max_values: list[float] | None = None
        else:
            col_names = list(work_df.columns[1 : 1 + expected_cols])
            if self.case in col_names:
                c_idx = col_names.index(self.case)
                col_slice = slice(c_idx, c_idx + 1)
            elif self.case in CATEGORY_SLICES:
                col_slice = CATEGORY_SLICES[self.case]
            else:
                raise ValueError(f"Unknown case {self.case!r}.")

            selected = raw_labels[:, col_slice]
            if self.task == "multilabel":
                self.targets = torch.from_numpy((selected > 0).astype(np.float32))
                self.output_max_values = None
            else:
                self.targets = torch.from_numpy(selected.astype(np.float32))
                self.output_max_values = MAX_VALUES[col_slice]
            self.num_outputs = int(selected.shape[1])

    def __len__(self) -> int:
        return len(self.filenames)

    def image_path(self, idx: int) -> Path:
        return self.image_root / self.filenames[idx]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_path(idx)) as im:
            cell_img = im.convert("RGB")

        if self.is_training:
            jitter = self.rng.uniform(1.0 - self.scaling_jitter, 1.0 + self.scaling_jitter)
            canvas = paste_on_background(cell_img, self.bg_img, scale_to=self.scale_to, jitter_factor=jitter)
            if self.rng.random() < 0.5:
                canvas = TF.hflip(canvas)
            angle = self.rng.uniform(-180.0, 180.0)
            canvas = canvas.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
            pre_crop = _center_crop_pil(canvas, self.crop_size + self.random_translate)
            cropped = _random_crop_pil(pre_crop, self.crop_size, self.rng)
        else:
            canvas = paste_on_background(cell_img, self.bg_img, scale_to=self.scale_to, jitter_factor=1.0)
            cropped = _center_crop_pil(canvas, self.crop_size)

        return pil_to_normalized_tensor(cropped), self.targets[idx]
