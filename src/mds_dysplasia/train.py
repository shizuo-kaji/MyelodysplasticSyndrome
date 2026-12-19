"""Training, 16-rotation ensemble inference, 5-fold CV, and Doctor-in-the-loop export."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import SingleCellDysplasiaDataset, build_tta_batch, load_background_image
from .evaluate import discrepancy_penalty, evaluate_predictions
from .labels import CATEGORY_SLICES, CSV_COLUMNS, LABEL_SPECS, MAX_VALUES, non_lineage_slices, resolve_target_index
from .losses import build_loss
from .model import DysplasiaNet


@dataclass
class TrainConfig:
    """Configuration reproducing Mori et al. (Scientific Reports, 2020)."""

    arch: str = "resnet152"
    pretrained: bool = True
    task: str = "regression"        # 'regression', 'multilabel', 'lineage4'
    case: str = "all"
    target: str = "DG"              # 'DG' / 'L' (index 13) by default
    loss: str = "quartic"
    target_weight: float = 10.0
    loss_exponent: float = 4.0
    dropout: float = 0.5
    epochs: int = 120
    batch_size: int = 10
    lr: float = 1e-4
    tuning_rate: float = 0.1        # backbone lr = 1e-5, head lr = 1e-4
    weight_decay: float = 1e-6
    lr_drop: int = 0                # >1 enables step decay by 0.5 every (epochs / lr_drop)
    augment: str = "equal"
    scale_to: int = 232
    crop_size: int = 224
    scaling_jitter: float = 0.2
    random_translate: int = 8
    ensemble_rotations: int = 16
    eval_every: int = 5
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_dataframe(
    model: DysplasiaNet,
    df: pd.DataFrame | None,
    image_root: str | Path,
    image_files: list[str] | None = None,
    bg_image: str | Path | None = None,
    target: str | int = "DG",
    num_rotations: int = 16,
    scale_to: int = 232,
    crop_size: int = 224,
    device: torch.device | str = "cpu",
) -> pd.DataFrame:
    """Run 16-angle rotation TTA inference and apply non-lineage gating from Mori et al. (2020)."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    target_idx = resolve_target_index(target)
    spec = LABEL_SPECS[target_idx]
    other_slices = non_lineage_slices(target_idx)
    bg = load_background_image(bg_image)
    img_root = Path(image_root)

    has_ground_truth = df is not None and df.shape[1] >= len(CSV_COLUMNS) + 1
    if df is not None:
        filenames = df.iloc[:, 0].astype(str).tolist()
        gt_matrix = (
            df.iloc[:, 1 : 1 + len(CSV_COLUMNS)].to_numpy(dtype=np.float32)
            if has_ground_truth
            else None
        )
    elif image_files is not None:
        filenames = list(image_files)
        gt_matrix = None
    else:
        filenames = sorted(
            p.name for p in img_root.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        gt_matrix = None

    rows: list[dict[str, Any]] = []
    for idx, fname in enumerate(filenames):
        with Image.open(img_root / fname) as im:
            cell = im.convert("RGB")
        batch = build_tta_batch(
            cell,
            bg_img=bg,
            num_rotations=num_rotations,
            scale_to=scale_to,
            crop_size=crop_size,
        ).to(dev)

        raw_out = model(batch)
        if model.max_values is None and model.num_outputs == len(CSV_COLUMNS):
            preds = torch.sigmoid(raw_out).cpu().numpy()
        elif model.max_values is None and model.num_outputs == 4:
            probs = torch.softmax(raw_out, dim=-1).mean(dim=0).cpu().numpy()
            pred_cls = int(np.argmax(probs))
            rec: dict[str, Any] = {"Filename": fname, "pred_lineage": pred_cls}
            for c_idx, p_val in enumerate(probs):
                rec[f"prob_lineage_{c_idx}"] = float(p_val)
            rows.append(rec)
            continue
        else:
            preds = raw_out.cpu().numpy()  # (num_rotations, 34)

        max_per_label = np.max(preds, axis=0)
        target_rot_scores = preds[:, target_idx]
        raw_max_target = float(np.max(target_rot_scores))
        max_other = max(float(np.max(max_per_label[s])) for s in other_slices)
        gated_score = 0.0 if max_other > raw_max_target else raw_max_target
        pred_grade = int(np.clip(np.rint(gated_score), 0, int(round(spec.output_scale))))

        rec = {
            "Filename": fname,
            f"pred_grade_{spec.code}": pred_grade,
            f"pred_score_{spec.code}": gated_score,
            f"raw_max_{spec.code}": raw_max_target,
            f"mean_{spec.code}": float(np.mean(target_rot_scores)),
            f"min_{spec.code}": float(np.min(target_rot_scores)),
            "max_erythroid": float(np.max(max_per_label[CATEGORY_SLICES["e"]])),
            "max_granulocyte": float(np.max(max_per_label[CATEGORY_SLICES["g"]])),
            "max_megakaryocyte": float(np.max(max_per_label[CATEGORY_SLICES["m"]])),
            "max_other": float(np.max(max_per_label[CATEGORY_SLICES["o"]])),
        }
        if gt_matrix is not None:
            true_grade = int(round(float(gt_matrix[idx, target_idx])))
            rec[f"true_{spec.code}"] = true_grade
            rec["grade_diff"] = abs(true_grade - pred_grade)
            rec["penalty"] = discrepancy_penalty(np.array([true_grade]), np.array([gated_score]))

        for col_i, code in enumerate(CSV_COLUMNS):
            if gt_matrix is not None:
                rec[f"true_all_{code}"] = int(round(float(gt_matrix[idx, col_i])))
            rec[f"score_all_{code}"] = float(max_per_label[col_i])
        rows.append(rec)

    return pd.DataFrame(rows)


def export_doctor_in_the_loop_candidates(
    pred_df: pd.DataFrame,
    output_csv: str | Path,
    target: str | int = "DG",
    min_grade_diff: int = 1,
) -> pd.DataFrame:
    """Export cells with human-vs-AI label discrepancy for Doctor-in-the-loop re-evaluation."""
    spec = LABEL_SPECS[resolve_target_index(target)]
    true_col = f"true_{spec.code}"
    if true_col not in pred_df.columns or "grade_diff" not in pred_df.columns:
        return pd.DataFrame()

    candidates = (
        pred_df[pred_df["grade_diff"] >= min_grade_diff]
        .sort_values(["grade_diff", "penalty"], ascending=[False, False])
        .reset_index(drop=True)
    )
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out_path, index=False, encoding="utf-8")
    return candidates


def save_checkpoint(path: str | Path, model: DysplasiaNet, config: TrainConfig, epoch: int) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": model.arch,
            "num_outputs": model.num_outputs,
            "max_values": model.max_values.detach().cpu().tolist() if model.max_values is not None else None,
            "dropout": config.dropout,
            "config": asdict(config),
            "epoch": epoch,
            "state_dict": model.state_dict(),
        },
        out,
    )


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[DysplasiaNet, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = DysplasiaNet(
        arch=ckpt["arch"],
        num_outputs=ckpt["num_outputs"],
        pretrained=False,
        dropout=ckpt.get("dropout", 0.5),
        max_values=ckpt.get("max_values"),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def _save_training_plot(history: list[dict[str, float]], output_png: Path) -> None:
    if not history:
        return
    hdf = pd.DataFrame(history)
    fig, ax1 = plt.subplots(figsize=(6, 4), dpi=150)
    ax1.plot(hdf["epoch"], hdf["train_loss"], label="Train loss", lw=1.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)

    if "val_accuracy" in hdf.columns and hdf["val_accuracy"].notna().any():
        val_rows = hdf.dropna(subset=["val_accuracy"])
        ax2 = ax1.twinx()
        ax2.plot(val_rows["epoch"], val_rows["val_accuracy"], color="tab:orange", marker="o", label="Val accuracy")
        ax2.set_ylabel("Validation binary accuracy")
        ax2.set_ylim(0.0, 1.05)

    fig.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)


def train_single_fold(
    train_csv: str | Path,
    val_csv: str | Path,
    image_root: str | Path,
    output_dir: str | Path,
    config: TrainConfig,
    bg_image: str | Path | None = None,
) -> dict[str, Any]:
    """Train AKIRA on one train/validation split and save checkpoints, predictions, and metrics."""
    seed_everything(config.seed)
    device = resolve_device(config.device)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_idx = resolve_target_index(config.target)
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    train_ds = SingleCellDysplasiaDataset(
        df=train_df,
        image_root=image_root,
        bg_image=bg_image,
        task=config.task,
        case=config.case,
        target_idx=target_idx,
        augment=config.augment,
        scale_to=config.scale_to,
        crop_size=config.crop_size,
        scaling_jitter=config.scaling_jitter,
        random_translate=config.random_translate,
        is_training=True,
        seed=config.seed,
    )

    model = DysplasiaNet(
        arch=config.arch,
        num_outputs=train_ds.num_outputs,
        pretrained=config.pretrained,
        dropout=config.dropout,
        max_values=train_ds.output_max_values,
    ).to(device)

    loss_target_idx = target_idx if train_ds.num_outputs == len(CSV_COLUMNS) else None
    criterion = build_loss(
        loss_name=config.loss,
        task=config.task,
        num_outputs=train_ds.num_outputs,
        target_idx=loss_target_idx,
        target_weight=config.target_weight,
        exponent=config.loss_exponent,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameter_groups(lr=config.lr, tuning_rate=config.tuning_rate),
        weight_decay=config.weight_decay,
    )
    scheduler = None
    if config.lr_drop > 1:
        step_size = max(1, config.epochs // config.lr_drop)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)

    loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    history: list[dict[str, float]] = []
    best_penalty = float("inf")
    best_ckpt = out_dir / "model_best.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        if scheduler is not None:
            scheduler.step()

        rec: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": running_loss / max(1, seen),
        }

        if config.task == "regression" and train_ds.num_outputs == len(CSV_COLUMNS) and (
            epoch % config.eval_every == 0 or epoch == config.epochs
        ):
            val_preds = predict_dataframe(
                model=model,
                df=val_df,
                image_root=image_root,
                bg_image=bg_image,
                target=target_idx,
                num_rotations=config.ensemble_rotations,
                scale_to=config.scale_to,
                crop_size=config.crop_size,
                device=device,
            )
            metrics = evaluate_predictions(val_preds, target=target_idx)
            rec["val_accuracy"] = metrics["dg1_3_positive"]["accuracy"]
            rec["val_penalty"] = metrics["penalty_score"]
            if metrics["penalty_score"] <= best_penalty:
                best_penalty = metrics["penalty_score"]
                save_checkpoint(best_ckpt, model, config, epoch=epoch)

        history.append(rec)

    final_ckpt = out_dir / "model_final.pt"
    save_checkpoint(final_ckpt, model, config, epoch=config.epochs)
    if not best_ckpt.is_file():
        save_checkpoint(best_ckpt, model, config, epoch=config.epochs)

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8")
    _save_training_plot(history, out_dir / "training_curve.png")
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    final_pred_df = predict_dataframe(
        model=model,
        df=val_df,
        image_root=image_root,
        bg_image=bg_image,
        target=target_idx,
        num_rotations=config.ensemble_rotations,
        scale_to=config.scale_to,
        crop_size=config.crop_size,
        device=device,
    )
    pred_csv = out_dir / "predictions.csv"
    final_pred_df.to_csv(pred_csv, index=False, encoding="utf-8")

    eval_summary: dict[str, Any] = {}
    if config.task == "regression" and train_ds.num_outputs == len(CSV_COLUMNS):
        export_doctor_in_the_loop_candidates(
            final_pred_df,
            output_csv=out_dir / "doctor_in_the_loop_candidates.csv",
            target=target_idx,
        )
        eval_summary = evaluate_predictions(
            final_pred_df,
            target=target_idx,
            roc_plot_path=out_dir / "roc_curve.png",
        )
        (out_dir / "metrics.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "best_checkpoint": str(best_ckpt),
        "final_checkpoint": str(final_ckpt),
        "predictions_csv": str(pred_csv),
        "metrics": eval_summary,
    }


def train_cross_validation(
    cv_dir: str | Path,
    image_root: str | Path,
    output_dir: str | Path,
    config: TrainConfig,
    bg_image: str | Path | None = None,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run full k-fold cross-validation and evaluate concatenated out-of-fold predictions."""
    cv_root = Path(cv_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    fold_preds: list[pd.DataFrame] = []
    fold_results: list[dict[str, Any]] = []
    for fold in range(n_splits):
        train_csv = cv_root / f"train_cv{fold}.csv"
        val_csv = cv_root / f"test_cv{fold}.csv"
        if not train_csv.is_file() or not val_csv.is_file():
            raise FileNotFoundError(f"Missing fold CSVs: {train_csv} or {val_csv}")

        res = train_single_fold(
            train_csv=train_csv,
            val_csv=val_csv,
            image_root=image_root,
            output_dir=out_root / f"fold_{fold}",
            config=config,
            bg_image=bg_image,
        )
        fold_results.append(res)
        df_fold = pd.read_csv(res["predictions_csv"])
        df_fold["fold"] = fold
        fold_preds.append(df_fold)

    oof_df = pd.concat(fold_preds, ignore_index=True)
    oof_csv = out_root / "cv_oof_predictions.csv"
    oof_df.to_csv(oof_csv, index=False, encoding="utf-8")

    summary: dict[str, Any] = {"folds": fold_results, "oof_predictions_csv": str(oof_csv)}
    if config.task == "regression" and config.case == "all":
        export_doctor_in_the_loop_candidates(
            oof_df,
            output_csv=out_root / "cv_doctor_in_the_loop_candidates.csv",
            target=config.target,
        )
        oof_metrics = evaluate_predictions(
            oof_df,
            target=config.target,
            roc_plot_path=out_root / "cv_roc_curve.png",
        )
        (out_root / "cv_metrics.json").write_text(json.dumps(oof_metrics, indent=2), encoding="utf-8")
        summary["oof_metrics"] = oof_metrics
    return summary
