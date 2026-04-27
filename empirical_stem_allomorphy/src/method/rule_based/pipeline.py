"""Rule-based segmentation pipeline producing normalized segmented datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from dataset_io.segmented import write_segmented_forms
from utils import ensure_directory

from .languages import LanguageConfig
from .stem_models import normalize_phon


@dataclass
class SegmentationResult:
    slots: List[str]
    table: pd.DataFrame


def _load_forms(config: LanguageConfig) -> pd.DataFrame:
    if config.forms_csv is None:
        raise ValueError(f"No forms CSV configured for language '{config.name}'")
    df = pd.read_csv(config.forms_csv, low_memory=False)
    df.rename(columns={config.lexeme_field: "lexeme_id", config.cell_field: "cell"}, inplace=True)
    df["surface_value"] = df[config.phon_field].apply(normalize_phon)
    df = df[df["surface_value"].astype(bool) & (df["surface_value"] != "#DEF#")]
    df = df[df["lexeme_id"].astype(bool) & df["cell"].astype(bool)]
    if config.orth_field and config.orth_field in df.columns:
        df.rename(columns={config.orth_field: "orth_form"}, inplace=True)
    else:
        df["orth_form"] = ""
    return df


def _load_lexemes(config: LanguageConfig) -> pd.DataFrame:
    if config.lexemes_csv is None:
        raise ValueError(f"No lexemes CSV configured for language '{config.name}'")
    df = pd.read_csv(config.lexemes_csv)
    if "lexeme_id" not in df.columns:
        raise ValueError(f"Lexemes table for {config.name} missing lexeme_id column")
    return df.set_index("lexeme_id", drop=False)


def _apply_pos_filter(
    forms: pd.DataFrame,
    lexemes: pd.DataFrame,
    config: LanguageConfig,
    requested_pos: Optional[str],
) -> pd.DataFrame:
    target_pos = requested_pos or config.default_pos
    if target_pos is None:
        return forms
    if config.forms_pos_field and config.forms_pos_field in forms.columns:
        return forms[forms[config.forms_pos_field] == target_pos]
    if config.lexeme_pos_field and config.lexeme_pos_field in lexemes.columns:
        forms = forms.copy()
        forms["lexeme_pos"] = forms["lexeme_id"].map(lexemes[config.lexeme_pos_field].to_dict())
        return forms[forms["lexeme_pos"] == target_pos]
    return forms


def _select_slots(forms: pd.DataFrame, config: LanguageConfig, slot_limit: int) -> List[str]:
    if config.fixed_slots:
        return list(config.fixed_slots)[:slot_limit]
    supported = list(config.stem_model.supported_slots())
    filtered = forms[forms["cell"].isin(supported)] if supported else forms
    slot_counts = filtered.groupby("cell").size().sort_values(ascending=False)
    if slot_counts.empty:
        return []
    return slot_counts.head(slot_limit).index.tolist()


def _prepare_forms_for_slots(forms: pd.DataFrame, slots: Sequence[str]) -> pd.DataFrame:
    subset = forms[forms["cell"].isin(slots)].copy()
    if subset.empty:
        return subset
    subset = subset.sort_values(["lexeme_id", "cell"], ascending=[True, True])
    return subset.drop_duplicates(subset=["lexeme_id", "cell"], keep="first")


def build_segmented_forms(
    config: LanguageConfig,
    output_forms_path: Path,
    *,
    slot_limit: Optional[int] = None,
    pos: Optional[str] = None,
    max_lexemes: Optional[int] = None,
) -> SegmentationResult:
    forms = _load_forms(config)
    lexemes = _load_lexemes(config)
    forms = _apply_pos_filter(forms, lexemes, config, pos)

    effective_slot_limit = slot_limit
    if effective_slot_limit is None:
        effective_slot_limit = len(config.fixed_slots) if config.fixed_slots else 12
    slots = _select_slots(forms, config, effective_slot_limit)
    if not slots:
        raise RuntimeError("No slots available after filtering; check input data or configuration")

    filtered_forms = _prepare_forms_for_slots(forms, slots)
    lexeme_groups = filtered_forms.groupby("lexeme_id")
    forms_grouped = forms.groupby("lexeme_id")

    rows: List[Dict[str, str]] = []
    lexemes_written = 0
    lexemes_skipped_unanalysable = 0
    lexemes_skipped_by_model = 0

    for lexeme_id, group in lexeme_groups:
        slot_map = {row["cell"]: row for _, row in group.iterrows()}
        if any(slot not in slot_map for slot in slots):
            continue

        lexeme_row: Optional[pd.Series]
        try:
            lexeme_row = lexemes.loc[lexeme_id]
        except KeyError:
            lexeme_row = None

        try:
            lexeme_full = forms_grouped.get_group(lexeme_id)
        except KeyError:
            lexeme_full = group

        if not config.stem_model.include_lexeme(lexeme_full):
            lexemes_skipped_by_model += 1
            continue

        # Buffer the lexeme's rows so we can drop the whole paradigm if any
        # slot was unanalysable under the configured suffix table, matching the
        # LLM pipeline which drops lexemes on validation failure.
        lexeme_rows: List[Dict[str, str]] = []
        lexeme_ok = True
        for slot in slots:
            row = slot_map[slot]
            result = config.stem_model.extract(slot, lexeme_id, lexeme_row, row, lexeme_full)
            if not result.ok:
                lexeme_ok = False
                break
            surface = row.get("surface_value", "")
            lexeme_rows.append(
                {
                    "lexeme": str(lexeme_id),
                    "cell": slot,
                    "surface_form": str(surface or ""),
                    "stem": result.stem or "",
                    "suffix": result.exponent or "",
                }
            )

        if not lexeme_ok:
            lexemes_skipped_unanalysable += 1
            continue

        rows.extend(lexeme_rows)
        lexemes_written += 1
        if max_lexemes is not None and lexemes_written >= max_lexemes:
            break

    if lexemes_skipped_unanalysable:
        print(
            f"Info: dropped {lexemes_skipped_unanalysable} lexemes with at least "
            "one slot whose suffix table could not match the surface form."
        )
    if lexemes_skipped_by_model:
        print(f"Info: dropped {lexemes_skipped_by_model} lexemes excluded by the stem model.")

    ensure_directory(output_forms_path.parent)
    write_segmented_forms(output_forms_path, rows)
    return SegmentationResult(slots=list(slots), table=pd.DataFrame(rows))
