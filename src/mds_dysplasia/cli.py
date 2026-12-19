"""Command-line interface for single-cell bone marrow dysplasia assessment (AKIRA)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import evaluate_predictions
from .gradcam import save_single_cell_gradcam
from .labels import resolve_target_index
from .preprocessing import crop_pascal_voc, excel_to_csv, stratified_kfold_split
from .synthetic import generate_synthetic_dataset
from .train import (
    TrainConfig,
    export_doctor_in_the_loop_candidates,
    load_checkpoint,
    predict_dataframe,
    resolve_device,
    train_cross_validation,
    train_single_fold,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mds-dysplasia",
        description=(
            "AKIRA: Assessment of dysplasia in bone marrow smear with convolutional neural network "
            "(Mori, Kaji, Kawai et al., Scientific Reports 2020)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. generate-dummy
    p_dummy = sub.add_parser("generate-dummy", help="Generate synthetic single-cell dataset & 5-fold CV split")
    p_dummy.add_argument("--output-dir", "-o", default="dummy_data", help="Output directory")
    p_dummy.add_argument("--num-samples", "-n", type=int, default=80, help="Number of synthetic cell images")
    p_dummy.add_argument("--n-splits", type=int, default=5, help="Number of stratified CV folds")
    p_dummy.add_argument("--seed", type=int, default=42, help="Random seed")

    # 2. excel-to-csv
    p_xls = sub.add_parser("excel-to-csv", help="Convert morphologist annotation Excel file to 34-label CSV")
    p_xls.add_argument("excel", help="Input .xlsx file")
    p_xls.add_argument("--output", "-o", required=True, help="Output .csv path")
    p_xls.add_argument("--skip-rows", type=int, default=1, help="Header rows to skip")

    # 3. crop-voc
    p_voc = sub.add_parser("crop-voc", help="Crop single-cell images from field images + Pascal VOC XMLs")
    p_voc.add_argument("data_dir", help="Directory containing field images and .xml detections")
    p_voc.add_argument("--output-dir", "-o", required=True, help="Output directory for cropped cell images")
    p_voc.add_argument("--margin", type=int, default=20, help="Padding margin around bounding boxes in pixels")
    p_voc.add_argument("--labels-csv", default=None, help="Optional output CSV listing cropped cells")

    # 4. split-cv
    p_cv = sub.add_parser("split-cv", help="Create multi-label stratified k-fold CV splits")
    p_cv.add_argument("csv", help="34-column annotations CSV")
    p_cv.add_argument("--output-dir", "-o", default="cv", help="Directory for train_cv*.csv and test_cv*.csv")
    p_cv.add_argument("--n-splits", type=int, default=5, help="Number of folds (default: 5)")
    p_cv.add_argument("--seed", type=int, default=0, help="Random seed")

    # 5. train
    p_tr = sub.add_parser("train", help="Train dysplasia regressor/classifier (single fold or k-fold CV)")
    p_tr.add_argument("--train-csv", help="Training CSV (omit when using --cv-dir)")
    p_tr.add_argument("--val-csv", help="Validation CSV (omit when using --cv-dir)")
    p_tr.add_argument("--cv-dir", help="Directory containing train_cv{k}.csv and test_cv{k}.csv")
    p_tr.add_argument("--fold", type=int, default=None, help="Specific fold index in --cv-dir (omit to run all folds)")
    p_tr.add_argument("--n-splits", type=int, default=5, help="Total folds when running all folds from --cv-dir")
    p_tr.add_argument("--image-root", "-R", required=True, help="Directory containing cropped cell images")
    p_tr.add_argument("--bg-image", "-bg", default=None, help="Background smear image (defaults to 00background.jpg)")
    p_tr.add_argument("--output-dir", "-o", default="outputs/run", help="Output directory")
    p_tr.add_argument("--arch", "-a", default="resnet152", help="Backbone architecture (default: resnet152)")
    p_tr.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use ImageNet pretrained weights (--no-pretrained to train from scratch)",
    )
    p_tr.add_argument("--task", choices=["regression", "multilabel", "lineage4"], default="regression")
    p_tr.add_argument("--target", default="DG", help="Focused dysplasia code or abbreviation (default: DG / L)")
    p_tr.add_argument("--loss", choices=["quartic", "mse", "bce", "focal"], default="quartic")
    p_tr.add_argument("--target-weight", type=float, default=10.0, help="Loss weight on focused target label")
    p_tr.add_argument("--loss-exponent", type=float, default=4.0, help="Power exponent for weighted power loss")
    p_tr.add_argument("--epochs", "-e", type=int, default=120, help="Training epochs (paper default: 120)")
    p_tr.add_argument("--batch-size", "-b", type=int, default=10, help="Mini-batch size (paper default: 10)")
    p_tr.add_argument("--lr", type=float, default=1e-4, help="Head learning rate (paper default: 1e-4)")
    p_tr.add_argument("--tuning-rate", type=float, default=0.1, help="Backbone LR multiplier (paper default: 0.1)")
    p_tr.add_argument("--weight-decay", type=float, default=1e-6, help="L2 weight decay (paper default: 1e-6)")
    p_tr.add_argument("--dropout", type=float, default=0.5, help="Dropout ratio (paper default: 0.5)")
    p_tr.add_argument("--augment", default="equal", help="Oversampling mode ('equal', 'none', or integer repeat)")
    p_tr.add_argument("--ensemble-rotations", type=int, default=16, help="Number of TTA rotations (default: 16)")
    p_tr.add_argument("--eval-every", type=int, default=5, help="Validation interval in epochs")
    p_tr.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    p_tr.add_argument("--seed", type=int, default=42, help="Random seed")
    p_tr.add_argument("--device", default="auto", help="Device ('auto', 'cuda', 'cpu')")

    # 6. predict
    p_pr = sub.add_parser("predict", help="Run 16-rotation TTA inference with a trained checkpoint")
    p_pr.add_argument("--checkpoint", "-m", required=True, help="Trained .pt checkpoint")
    p_pr.add_argument("--image-root", "-R", required=True, help="Directory of cropped cell images")
    p_pr.add_argument("--csv", default=None, help="Optional CSV (with or without ground-truth 34 columns)")
    p_pr.add_argument("--bg-image", "-bg", default=None, help="Background smear image (defaults to 00background.jpg)")
    p_pr.add_argument("--target", default="DG", help="Focused dysplasia code or abbreviation")
    p_pr.add_argument("--rotations", type=int, default=16, help="Number of TTA rotation angles")
    p_pr.add_argument("--output", "-o", required=True, help="Output predictions CSV")
    p_pr.add_argument("--discrepancy-csv", default=None, help="Optional Doctor-in-the-loop discrepancy CSV")
    p_pr.add_argument("--device", default="auto", help="Device ('auto', 'cuda', 'cpu')")

    # 7. evaluate
    p_ev = sub.add_parser("evaluate", help="Compute DG1-3 and DG2-3 metrics & ROC curve from predictions CSV")
    p_ev.add_argument("predictions_csv", help="Predictions CSV generated by train or predict")
    p_ev.add_argument("--target", default="DG", help="Target code or abbreviation (default: DG)")
    p_ev.add_argument("--roc-plot", default=None, help="Optional output PNG path for ROC curve")
    p_ev.add_argument("--output-json", default=None, help="Optional JSON file to save metrics")

    # 8. gradcam
    p_gc = sub.add_parser("gradcam", help="Generate Grad-CAM++ saliency visualization for a single cell")
    p_gc.add_argument("--checkpoint", "-m", required=True, help="Trained .pt checkpoint")
    p_gc.add_argument("--image", "-i", required=True, help="Single-cell image path")
    p_gc.add_argument("--output", "-o", required=True, help="Output visualization PNG/JPG path")
    p_gc.add_argument("--bg-image", "-bg", default=None, help="Background smear image")
    p_gc.add_argument("--target", default="DG", help="Target code or abbreviation (default: DG)")
    p_gc.add_argument("--device", default="auto", help="Device ('auto', 'cuda', 'cpu')")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-dummy":
        paths = generate_synthetic_dataset(
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            n_splits=args.n_splits,
            seed=args.seed,
        )
        print(f"Generated synthetic dataset at: {paths['root']}")
        return 0

    if args.command == "excel-to-csv":
        df = excel_to_csv(args.excel, output_csv=args.output, skip_rows=args.skip_rows)
        print(f"Wrote {len(df)} annotated cells to {args.output}")
        return 0

    if args.command == "crop-voc":
        df = crop_pascal_voc(
            args.data_dir,
            output_dir=args.output_dir,
            margin=args.margin,
            labels_csv=args.labels_csv,
        )
        print(f"Cropped {len(df)} cells into {args.output_dir}")
        return 0

    if args.command == "split-cv":
        splits = stratified_kfold_split(
            args.csv,
            output_dir=args.output_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )
        print(f"Created {len(splits)} stratified folds in {args.output_dir}")
        return 0

    if args.command == "train":
        cfg = TrainConfig(
            arch=args.arch,
            pretrained=args.pretrained,
            task=args.task,
            target=args.target,
            loss=args.loss,
            target_weight=args.target_weight,
            loss_exponent=args.loss_exponent,
            dropout=args.dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            tuning_rate=args.tuning_rate,
            weight_decay=args.weight_decay,
            augment=args.augment,
            ensemble_rotations=args.ensemble_rotations,
            eval_every=args.eval_every,
            num_workers=args.num_workers,
            seed=args.seed,
            device=args.device,
        )
        if args.cv_dir:
            cv_root = Path(args.cv_dir)
            if args.fold is not None:
                summary = train_single_fold(
                    train_csv=cv_root / f"train_cv{args.fold}.csv",
                    val_csv=cv_root / f"test_cv{args.fold}.csv",
                    image_root=args.image_root,
                    output_dir=args.output_dir,
                    config=cfg,
                    bg_image=args.bg_image,
                )
            else:
                summary = train_cross_validation(
                    cv_dir=cv_root,
                    image_root=args.image_root,
                    output_dir=args.output_dir,
                    config=cfg,
                    bg_image=args.bg_image,
                    n_splits=args.n_splits,
                )
        else:
            if not args.train_csv or not args.val_csv:
                parser.error("Provide either --cv-dir or both --train-csv and --val-csv.")
            summary = train_single_fold(
                train_csv=args.train_csv,
                val_csv=args.val_csv,
                image_root=args.image_root,
                output_dir=args.output_dir,
                config=cfg,
                bg_image=args.bg_image,
            )
        print(json.dumps(summary.get("oof_metrics") or summary.get("metrics") or summary, indent=2))
        return 0

    if args.command == "predict":
        dev = resolve_device(args.device)
        model, _ = load_checkpoint(args.checkpoint, device=dev)
        in_df = pd.read_csv(args.csv) if args.csv else None
        pred_df = predict_dataframe(
            model=model,
            df=in_df,
            image_root=args.image_root,
            bg_image=args.bg_image,
            target=args.target,
            num_rotations=args.rotations,
            device=dev,
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(out_path, index=False, encoding="utf-8")
        if args.discrepancy_csv:
            export_doctor_in_the_loop_candidates(pred_df, args.discrepancy_csv, target=args.target)
        print(f"Saved {len(pred_df)} predictions to {out_path}")
        return 0

    if args.command == "evaluate":
        pred_df = pd.read_csv(args.predictions_csv)
        summary = evaluate_predictions(pred_df, target=args.target, roc_plot_path=args.roc_plot)
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "gradcam":
        dev = resolve_device(args.device)
        model, _ = load_checkpoint(args.checkpoint, device=dev)
        target_idx = resolve_target_index(args.target)
        out = save_single_cell_gradcam(
            model=model,
            image_path=args.image,
            output_path=args.output,
            bg_image=args.bg_image,
            target_index=target_idx,
            device=dev,
        )
        print(f"Saved Grad-CAM++ overlay to {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
