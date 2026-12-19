"""AKIRA: PyTorch companion package for single-cell bone marrow dysplasia assessment.

Reference:
    Mori, J., Kaji, S., Kawai, H., et al. Assessment of dysplasia in bone marrow
    smear with convolutional neural network. Scientific Reports 10, 14734 (2020).
    https://doi.org/10.1038/s41598-020-71752-x
"""

from .evaluate import evaluate_predictions
from .labels import (
    CATEGORY_SLICES,
    CSV_COLUMNS,
    DEFAULT_TARGET_CODE,
    LABEL_SPECS,
    MAX_VALUES,
    resolve_target_index,
)
from .losses import WeightedPowerLoss
from .model import DysplasiaNet

__version__ = "2.0.0"

__all__ = [
    "CATEGORY_SLICES",
    "CSV_COLUMNS",
    "DEFAULT_TARGET_CODE",
    "DysplasiaNet",
    "LABEL_SPECS",
    "MAX_VALUES",
    "WeightedPowerLoss",
    "__version__",
    "evaluate_predictions",
    "resolve_target_index",
]
