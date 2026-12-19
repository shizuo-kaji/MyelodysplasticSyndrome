"""Automated unit and integration tests for `mds_dysplasia`."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image
import torch

from mds_dysplasia.cli import main as cli_main
from mds_dysplasia.data import SingleCellDysplasiaDataset, build_tta_batch, load_background_image
from mds_dysplasia.evaluate import discrepancy_penalty, evaluate_predictions
from mds_dysplasia.gradcam import save_single_cell_gradcam
from mds_dysplasia.labels import CSV_COLUMNS, MAX_VALUES, resolve_target_index
from mds_dysplasia.losses import WeightedPowerLoss
from mds_dysplasia.model import DysplasiaNet
from mds_dysplasia.preprocessing import crop_pascal_voc, stratified_kfold_split
from mds_dysplasia.synthetic import generate_synthetic_dataset


def test_label_resolution() -> None:
    assert len(CSV_COLUMNS) == 34
    assert len(MAX_VALUES) == 34
    assert resolve_target_index("L") == 13
    assert resolve_target_index("DG") == 13
    assert resolve_target_index("dg") == 13
    assert resolve_target_index(13) == 13


def test_weighted_quartic_loss() -> None:
    loss_fn = WeightedPowerLoss(num_outputs=34, target_idx=13, target_weight=10.0, exponent=4.0)
    preds = torch.zeros(2, 34)
    targets = torch.zeros(2, 34)
    targets[0, 13] = 2.0  # diff = 2 -> 2^4 * 10 = 160 across 68 elements
    val = loss_fn(preds, targets)
    assert torch.isclose(val, torch.tensor(160.0 / 68.0))


def test_model_and_tta_shapes() -> None:
    model = DysplasiaNet(arch="resnet18", num_outputs=34, pretrained=False, max_values=MAX_VALUES)
    bg = load_background_image(None, canvas_size=512)
    cell = Image.new("RGB", (120, 140), color=(200, 150, 180))
    batch = build_tta_batch(cell, bg_img=bg, num_rotations=16, scale_to=232, crop_size=224)
    assert batch.shape == (16, 3, 224, 224)
    out = model(batch).detach()
    assert out.shape == (16, 34)
    assert float(out[:, 0].max()) <= 1.0 + 1e-5
    assert float(out[:, 13].max()) <= 3.0 + 1e-5


def test_pascal_voc_cropping(tmp_path: Path) -> None:
    Image.new("RGB", (200, 200), color=(210, 200, 210)).save(tmp_path / "field1.jpg")
    ann = ET.Element("annotation")
    obj = ET.SubElement(ann, "object")
    ET.SubElement(obj, "name").text = "C"
    bb = ET.SubElement(obj, "bndbox")
    for tag, val in [("xmin", "50"), ("ymin", "60"), ("xmax", "110"), ("ymax", "130")]:
        ET.SubElement(bb, tag).text = val
    ET.ElementTree(ann).write(tmp_path / "field1.xml", encoding="utf-8")

    out_dir = tmp_path / "crops"
    df = crop_pascal_voc(tmp_path, out_dir, margin=10, labels_csv=tmp_path / "crops.csv")
    assert len(df) == 1
    assert (out_dir / df.iloc[0]["Filename"]).is_file()


def test_evaluate_predictions_metrics(tmp_path: Path) -> None:
    df = pd.DataFrame({
        "Filename": [f"c{i}.jpg" for i in range(8)],
        "true_L": [0, 0, 0, 0, 1, 2, 2, 3],
        "pred_score_L": [0.05, 0.1, 0.2, 0.8, 1.1, 2.1, 1.9, 2.8],
    })
    roc_png = tmp_path / "roc.png"
    summary = evaluate_predictions(df, target="DG", roc_plot_path=roc_png)
    assert summary["dg1_3_positive"]["tp"] == 4
    assert summary["dg1_3_positive"]["fp"] == 1
    assert summary["dg2_3_excluding_dg1"] is not None
    assert roc_png.is_file()
    assert discrepancy_penalty(np.array([0, 3]), np.array([3.0, 3.0])) == 5.0


def test_end_to_end_cli_pipeline(tmp_path: Path) -> None:
    dummy_dir = tmp_path / "dummy"
    out_dir = tmp_path / "run"

    paths = generate_synthetic_dataset(dummy_dir, num_samples=30, n_splits=3, seed=7)
    ds = SingleCellDysplasiaDataset(
        pd.read_csv(paths["annotations"]),
        image_root=paths["images"],
        is_training=True,
    )
    assert len(ds) >= 30

    splits = stratified_kfold_split(paths["annotations"], dummy_dir / "cv3", n_splits=3, seed=7)
    assert len(splits) == 3

    rc = cli_main([
        "train",
        "--cv-dir", str(dummy_dir / "cv3"),
        "--fold", "0",
        "--image-root", str(paths["images"]),
        "--arch", "resnet18",
        "--no-pretrained",
        "--epochs", "2",
        "--batch-size", "8",
        "--ensemble-rotations", "4",
        "--eval-every", "2",
        "--device", "cpu",
        "--output-dir", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "model_best.pt").is_file()
    assert (out_dir / "predictions.csv").is_file()
    assert (out_dir / "metrics.json").is_file()

    # Test Grad-CAM++
    first_img = next(paths["images"].glob("*.jpg"))
    cam_path = out_dir / "cam.png"
    save_single_cell_gradcam(
        model=DysplasiaNet(arch="resnet18", num_outputs=34, pretrained=False, max_values=MAX_VALUES),
        image_path=first_img,
        output_path=cam_path,
    )
    assert cam_path.is_file()
