from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Sequence

from dataset_io.paralex import discover_paralex_dataset_files
from paradigms import ParadigmProfile, default_profile_for_language, get_profile
from paths import RAW_DATA_ROOT

from .rules import finnish as finnish_rules
from .rules import french as french_rules
from .rules import hungarian as hungarian_rules
from .rules import italian as italian_rules
from .rules import latin as latin_rules
from .stem_models import (
    SegmentedStemModel,
    StemModel,
    SuffixStemModel,
)


def _resolve_forms_lexemes(data_dir: Path) -> tuple[Path, Path]:
    files = discover_paralex_dataset_files(data_dir)
    return files.forms_path, files.lexemes_path


def _default_profile(language: str) -> ParadigmProfile:
    return get_profile(default_profile_for_language(language))


def _default_pos(language: str) -> str:
    return _default_profile(language).part_of_speech


def _default_slots(language: str) -> Sequence[str]:
    return _default_profile(language).default_cells


@dataclass
class LanguageConfig:
    name: str
    data_dir: Path
    stem_model: StemModel
    forms_csv: Optional[Path] = None
    lexemes_csv: Optional[Path] = None
    lexeme_field: str = "lexeme"
    cell_field: str = "cell"
    phon_field: str = "phon_form"
    orth_field: Optional[str] = None
    forms_pos_field: Optional[str] = None
    lexeme_pos_field: Optional[str] = None
    default_pos: Optional[str] = None
    fixed_slots: Optional[Sequence[str]] = None


italian_config = LanguageConfig(
    name="italian",
    data_dir=RAW_DATA_ROOT / "italian",
    stem_model=SuffixStemModel(italian_rules.SUFFIXES, italian_rules.resolve_class),
    default_pos=_default_pos("italian"),
    fixed_slots=_default_slots("italian"),
)


estonian_config = LanguageConfig(
    name="estonian",
    data_dir=RAW_DATA_ROOT / "estonian",
    stem_model=SegmentedStemModel("analysed_phon_form"),
    orth_field="orth_form",
    lexeme_pos_field="POS",
    default_pos=_default_pos("estonian"),
    fixed_slots=_default_slots("estonian"),
)


finnish_config = LanguageConfig(
    name="finnish",
    data_dir=RAW_DATA_ROOT / "finnish",
    stem_model=finnish_rules.FinnishRuleBasedStemModel("analysed_phon_form"),
    orth_field="orth_form",
    lexeme_pos_field="POS",
    default_pos=_default_pos("finnish"),
    fixed_slots=_default_slots("finnish"),
)


hungarian_config = LanguageConfig(
    name="hungarian",
    data_dir=RAW_DATA_ROOT / "hungarian",
    stem_model=SuffixStemModel(hungarian_rules.SUFFIXES, hungarian_rules.resolve_class),
    lexeme_pos_field="post",
    default_pos=_default_pos("hungarian"),
    fixed_slots=_default_slots("hungarian"),
)


latin_config = LanguageConfig(
    name="latin",
    data_dir=RAW_DATA_ROOT / "latin",
    stem_model=SuffixStemModel(latin_rules.SUFFIXES, latin_rules.resolve_class),
    orth_field="orth_form",
    default_pos=_default_pos("latin"),
    fixed_slots=_default_slots("latin"),
)


french_config = LanguageConfig(
    name="french",
    data_dir=RAW_DATA_ROOT / "french",
    stem_model=SuffixStemModel(french_rules.SUFFIXES, french_rules.resolve_class),
    orth_field="orth_form",
    default_pos=_default_pos("french"),
    fixed_slots=_default_slots("french"),
)


LANGUAGES: Dict[str, LanguageConfig] = {
    cfg.name: cfg
    for cfg in (
        estonian_config,
        finnish_config,
        hungarian_config,
        italian_config,
        latin_config,
        french_config,
    )
}


def get_language_config(name: str) -> LanguageConfig:
    if name not in LANGUAGES:
        raise KeyError(f"Unsupported language: {name}")
    config = LANGUAGES[name]
    forms_csv, lexemes_csv = _resolve_forms_lexemes(config.data_dir)
    return replace(
        config,
        forms_csv=forms_csv,
        lexemes_csv=lexemes_csv,
    )


def with_data_dir(config: LanguageConfig, data_dir: Path) -> LanguageConfig:
    forms_csv, lexemes_csv = _resolve_forms_lexemes(data_dir)
    return replace(
        config,
        data_dir=data_dir,
        forms_csv=forms_csv,
        lexemes_csv=lexemes_csv,
    )
