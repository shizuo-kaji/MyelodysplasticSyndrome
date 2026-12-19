"""34-class cell morphology and dysplasia taxonomy (Table 1 of Mori et al., 2020)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LabelSpec:
    """Metadata for one of the 34 morphological output channels."""

    index: int
    code: str          # Column name in annotation CSVs (e.g., 'L')
    abbrev: str        # Abbreviation in Table 1 of the paper (e.g., 'DG')
    name: str          # Full clinical description
    category: str      # 'e' (erythroid), 'g' (granulocyte), 'm' (megakaryocyte), 'o' (other/not applicable)
    is_binary: bool    # True for cell-type presence flags (0/1), False for 0-3 dysplasia grades
    output_scale: float  # Upper bound applied after sigmoid in the regressor


LABEL_SPECS: tuple[LabelSpec, ...] = (
    # Erythroid lineage ('e': indices 0..9)
    LabelSpec(0, "0e", "NE", "Normal erythroid cells", "e", True, 1.0),
    LabelSpec(1, "A", "NB", "Nuclear budding", "e", False, 3.0),
    LabelSpec(2, "B", "INB", "Internuclear bridging", "e", False, 3.0),
    LabelSpec(3, "C", "KR", "Karyorrhexis", "e", False, 3.0),
    LabelSpec(4, "D", "MN_E", "Multinuclearity (erythroid)", "e", False, 3.0),
    LabelSpec(5, "E", "MC", "Megaloblastoid change", "e", False, 3.0),
    LabelSpec(6, "G", "VAC", "Vacuolization", "e", False, 3.0),
    LabelSpec(7, "X", "RCACC", "Red cell abnormal chromatin clumping", "e", False, 3.0),
    LabelSpec(8, "Y", "HJB", "Howell-Jolly bodies", "e", False, 3.0),
    LabelSpec(9, "giant", "GRC", "Giant red cell", "e", False, 3.0),
    # Granulocytic lineage ('g': indices 10..17)
    LabelSpec(10, "0g", "NN", "Normal neutrophils", "g", True, 1.0),
    LabelSpec(11, "J", "HS", "Nuclear hyposegmentation (Pseudo-Pelger-Huet)", "g", False, 3.0),
    LabelSpec(12, "K", "HYPES", "Nuclear hypersegmentation", "g", False, 3.0),
    LabelSpec(13, "L", "DG", "Decreased granules / agranularity", "g", False, 3.0),
    LabelSpec(14, "P", "DNP", "Dysplastic non-Pseudo-Pelger-Huet", "g", False, 3.0),
    LabelSpec(15, "Q", "NP", "Nuclear projections", "g", False, 3.0),
    LabelSpec(16, "R", "ACC", "Abnormal chromatin clumping", "g", False, 3.0),
    LabelSpec(17, "Z", "MB", "Myeloblasts", "g", True, 3.0),
    # Megakaryocytic lineage ('m': indices 18..22)
    LabelSpec(18, "0m", "NM", "Normal megakaryocytes", "m", True, 1.0),
    LabelSpec(19, "S", "MM", "Micromegakaryocytes", "m", False, 3.0),
    LabelSpec(20, "T", "NH", "Nuclear hypolobation", "m", False, 3.0),
    LabelSpec(21, "U", "MN_M", "Multinucleation (megakaryocyte)", "m", False, 3.0),
    LabelSpec(22, "V", "LM", "Large megakaryocyte with hyperlobulated nucleus", "m", False, 3.0),
    # Not applicable / other cell types ('o': indices 23..33)
    LabelSpec(23, "img", "IG", "Immature granulocytes", "o", True, 1.0),
    LabelSpec(24, "pla", "PC", "Plasma cells", "o", True, 1.0),
    LabelSpec(25, "lym", "LYM", "Lymphocytes", "o", True, 1.0),
    LabelSpec(26, "mei", "MIT", "Mitotic cells", "o", True, 1.0),
    LabelSpec(27, "eos", "EOS", "Eosinophils", "o", True, 1.0),
    LabelSpec(28, "his", "HIS", "Histiocytes", "o", True, 1.0),
    LabelSpec(29, "mon", "MON", "Monocytes", "o", True, 1.0),
    LabelSpec(30, "bas", "BAS", "Basophils", "o", True, 1.0),
    LabelSpec(31, "div", "DE", "Dividing erythrocytes", "o", True, 1.0),
    LabelSpec(32, "rbc", "RBC", "Red blood cells", "o", True, 1.0),
    LabelSpec(33, "plt", "PLT", "Platelets", "o", True, 1.0),
)

CSV_COLUMNS: list[str] = [spec.code for spec in LABEL_SPECS]
BINARY_FLAG_CODES: set[str] = {spec.code for spec in LABEL_SPECS if spec.is_binary}
MAX_VALUES: list[float] = [spec.output_scale for spec in LABEL_SPECS]
DEFAULT_TARGET_CODE: str = "L"  # Decreased granules (DG) in neutrophils

CATEGORY_SLICES: dict[str, slice] = {
    "e": slice(0, 10),
    "g": slice(10, 18),
    "m": slice(18, 23),
    "o": slice(23, 34),
    "all": slice(0, 34),
}

CATEGORY_NAMES: tuple[str, ...] = ("e", "g", "m", "o")


def resolve_target_index(target: str | int) -> int:
    """Resolve a 0-based index, CSV column code (e.g. 'L'), or paper abbreviation (e.g. 'DG')."""
    if isinstance(target, int):
        if 0 <= target < len(LABEL_SPECS):
            return target
        raise ValueError(f"Target index {target} out of range [0, {len(LABEL_SPECS) - 1}].")

    token = target.strip()
    if token.isdigit():
        idx = int(token)
        if 0 <= idx < len(LABEL_SPECS):
            return idx

    for spec in LABEL_SPECS:
        if token == spec.code or token.upper() == spec.abbrev.upper():
            return spec.index

    valid = ", ".join(f"{s.code} ({s.abbrev})" for s in LABEL_SPECS)
    raise ValueError(f"Unknown target label {target!r}. Valid codes/abbreviations: {valid}")


def non_lineage_slices(target_idx: int) -> list[slice]:
    """Return slices of categories outside the target label's lineage for gating inference."""
    target_cat = LABEL_SPECS[target_idx].category
    return [CATEGORY_SLICES[cat] for cat in CATEGORY_NAMES if cat != target_cat]
