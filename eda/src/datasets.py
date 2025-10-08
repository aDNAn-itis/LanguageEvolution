"""Dataset builders and slotset definitions (LeFFI, UniMorph+WikiPron).

Provides:
- `SlotSpec`, `SLOTSETS` presets and `make_slotset` for custom bundles
- `build_leffi_paradigms(leffi_dir, slotset)`
- `build_unimorph_paradigms(unimorph_path, slotset, wikipron_path, use_ipa=True)`
- `write_paradigms(df, out_path)`
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import pandas as pd

from .common import write_table


# Canonical slot set for the present12 configuration.
@dataclass(frozen=True)
class SlotSpec:
    mood: str
    tense: str
    person: str
    number: str
    label: str


PRESENT12: Tuple[SlotSpec, ...] = (
    SlotSpec("IND", "PRS", "1", "SG", "IND.PRS.1SG"),
    SlotSpec("IND", "PRS", "2", "SG", "IND.PRS.2SG"),
    SlotSpec("IND", "PRS", "3", "SG", "IND.PRS.3SG"),
    SlotSpec("IND", "PRS", "1", "PL", "IND.PRS.1PL"),
    SlotSpec("IND", "PRS", "2", "PL", "IND.PRS.2PL"),
    SlotSpec("IND", "PRS", "3", "PL", "IND.PRS.3PL"),
    SlotSpec("SBJV", "PRS", "1", "SG", "SBJV.PRS.1SG"),
    SlotSpec("SBJV", "PRS", "2", "SG", "SBJV.PRS.2SG"),
    SlotSpec("SBJV", "PRS", "3", "SG", "SBJV.PRS.3SG"),
    SlotSpec("SBJV", "PRS", "1", "PL", "SBJV.PRS.1PL"),
    SlotSpec("SBJV", "PRS", "2", "PL", "SBJV.PRS.2PL"),
    SlotSpec("SBJV", "PRS", "3", "PL", "SBJV.PRS.3PL"),
)

# Indicative-only present (six slots)
PRESENT6_IND: Tuple[SlotSpec, ...] = (
    SlotSpec("IND", "PRS", "1", "SG", "IND.PRS.1SG"),
    SlotSpec("IND", "PRS", "2", "SG", "IND.PRS.2SG"),
    SlotSpec("IND", "PRS", "3", "SG", "IND.PRS.3SG"),
    SlotSpec("IND", "PRS", "1", "PL", "IND.PRS.1PL"),
    SlotSpec("IND", "PRS", "2", "PL", "IND.PRS.2PL"),
    SlotSpec("IND", "PRS", "3", "PL", "IND.PRS.3PL"),
)

SLOTSETS: Mapping[str, Tuple[SlotSpec, ...]] = {
    "present12": PRESENT12,
    "present6_ind": PRESENT6_IND,
}


def make_slotset(
    moods: Sequence[str],
    tenses: Sequence[str],
    persons: Sequence[str],
    numbers: Sequence[str],
) -> Tuple[SlotSpec, ...]:
    """Construct a slotset from feature filters.

    All values are case-insensitive; labels follow the pattern MOOD.TENSE.PERSONNUMBER,
    e.g., IND.PRS.1SG.
    """
    moods_norm = [m.strip().upper() for m in moods]
    tenses_norm = [t.strip().upper() for t in tenses]
    persons_norm = [p.strip() for p in persons]
    numbers_norm = [n.strip().upper() for n in numbers]
    # Canonical ordering to match built-in presets: for each mood,tense, iterate
    # numbers first (SG, then PL) and within each, persons (1,2,3).
    person_order = {"1": 0, "2": 1, "3": 2}
    number_order = {"SG": 0, "PL": 1}
    persons_norm = sorted(persons_norm, key=lambda x: person_order.get(x, 99))
    numbers_norm = sorted(numbers_norm, key=lambda x: number_order.get(x, 99))
    specs: List[SlotSpec] = []
    for mood in moods_norm:
        for tense in tenses_norm:
            for number in numbers_norm:
                for person in persons_norm:
                    label = f"{mood}.{tense}.{person}{number}"
                    specs.append(SlotSpec(mood, tense, person, number, label))
    return tuple(specs)


# ---- LeFFI helpers ----

class DataIOError(RuntimeError):
    """Raised when an expected LeFFI resource is missing or malformed."""


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataIOError(f"Expected file {path} was not found. Did you clone the LeFFI repo?")
    logging.debug("Reading CSV %s", path)
    try:
        return pd.read_csv(path)
    except Exception as exc:  # pragma: no cover
        raise DataIOError(f"Failed to read {path}: {exc}") from exc


def _find_column(df: pd.DataFrame, *candidates: Iterable[str]) -> Optional[str]:
    lowered = {col.lower(): col for col in df.columns}
    for group in candidates:
        for cand in group:
            if cand in lowered:
                return lowered[cand]
    for group in candidates:
        for cand in group:
            for col in df.columns:
                if cand in col.lower():
                    return col
    return None


def _canonicalize_feature(token: str, feature: str) -> Optional[str]:
    token_norm = token.strip().upper()
    if not token_norm:
        return None
    mapping = {
        "mood": {"IND": "IND", "INDICATIVE": "IND", "INDICATIVO": "IND", "MOODIND": "IND", "SUBJUNCTIVE": "SBJV", "SUBJ": "SBJV", "SUBJUNCTIVEPRS": "SBJV", "SBJV": "SBJV", "CONGIUNTIVO": "SBJV"},
        "tense": {"PRES": "PRS", "PRESENT": "PRS", "PR": "PRS", "PRESENTE": "PRS"},
        "number": {"SG": "SG", "SING": "SG", "SINGULAR": "SG", "PL": "PL", "PLUR": "PL", "PLURAL": "PL"},
        "person": {"1": "1", "01": "1", "FIRST": "1", "PRIMA": "1", "2": "2", "02": "2", "SECOND": "2", "SECONDA": "2", "3": "3", "03": "3", "THIRD": "3", "TERZA": "3"},
    }
    if token_norm in mapping.get(feature, {}):
        return mapping[feature][token_norm]
    if feature in {"person", "number"} and len(token_norm) >= 2:
        match = re.match(r"([123])(SG|PL)", token_norm)
        if match:
            if feature == "person":
                return match.group(1)
            return match.group(2)
    return None


def _parse_cell_features(cell_id: str) -> Dict[str, Optional[str]]:
    tokens = [tok.strip().upper() for tok in cell_id.split(".") if tok]
    features: Dict[str, Optional[str]] = {"mood": None, "tense": None, "person": None, "number": None}
    for token in tokens:
        if token in {"IND", "SBJV", "SUBJ", "CONG"}:
            features["mood"] = "SBJV" if token.startswith("SBJ") or token.startswith("SUB") or token.startswith("CONG") else "IND"
        elif token in {"PRS", "PR", "PRES", "PRESENT"}:
            features["tense"] = "PRS"
        elif token in {"1", "2", "3"}:
            features["person"] = token
        elif token in {"SG", "S", "PL", "P"}:
            features["number"] = "SG" if token.startswith("S") else "PL"
    return features


def _parse_unimorph_cell(unimorph: str) -> Dict[str, Optional[str]]:
    features = {"mood": None, "tense": None, "person": None, "number": None}
    tokens = [tok.strip().upper() for tok in unimorph.split(";") if tok]
    for token in tokens:
        if token in {"IND", "SBJV"}:
            features["mood"] = token
        elif token == "PRS":
            features["tense"] = "PRS"
        elif token in {"1", "2", "3"}:
            features["person"] = token
        elif token in {"SG", "PL"}:
            features["number"] = token
    return features


def _clean_phon_form(value: Optional[str]) -> Optional[str]:
    """Normalise phonetic forms by removing spacing artefacts and stress markers."""
    if value is None or not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or stripped == "#DEF#":
        return None

    tokens = stripped.split()
    cleaned: List[str] = []
    carry_stress = False
    for token in tokens:
        if token == "'":
            carry_stress = True
            continue
        if token.startswith("'"):
            token = token[1:]
            cleaned.append(f"ˈ{token}" if token else "ˈ")
            carry_stress = False
            continue
        if carry_stress:
            cleaned.append(f"ˈ{token}")
            carry_stress = False
            continue
        cleaned.append(token)
    return "".join(cleaned)


def _infer_orth_from_form_id(form_id: str) -> Optional[str]:
    if not isinstance(form_id, str):
        return None
    parts = form_id.split("_")
    if not parts:
        return None
    return parts[-1]


def _slot_lookup(slotset: Tuple[SlotSpec, ...]) -> Dict[Tuple[str, str, str, str], Tuple[int, SlotSpec]]:
    return {
        (slot.mood, slot.tense, slot.person, slot.number): (idx, slot)
        for idx, slot in enumerate(slotset)
    }


def _load_leffi_tables(leffi_dir: Path) -> Dict[str, pd.DataFrame]:
    leffi_dir = leffi_dir.expanduser().resolve()
    tables = {}
    for name in ("forms", "lexemes", "cells", "sounds"):
        tables[name] = _read_csv(leffi_dir / f"LeFFI_{name}.csv")
    return tables


def build_leffi_paradigms(leffi_dir: Path, slotset: Tuple[SlotSpec, ...]) -> pd.DataFrame:
    tables = _load_leffi_tables(leffi_dir)
    cells = tables["cells"].copy()
    forms = tables["forms"].copy()
    lexemes = tables["lexemes"].copy()

    # Normalize cells → features
    cell_id_col = _find_column(cells, {"cell_id"}, {"id_cell"})
    if cell_id_col is None:
        raise DataIOError("Could not identify the cell identifier column in LeFFI cells table.")
    unimorph_col = _find_column(cells, {"unimorph"})
    rows: List[Dict[str, Optional[str]]] = []
    for _, row in cells.iterrows():
        cell_id = str(row[cell_id_col])
        entry: Dict[str, Optional[str]] = {"cell_id": cell_id}
        from_cell = _parse_cell_features(cell_id)
        entry.update(from_cell)
        if unimorph_col:
            from_uni = _parse_unimorph_cell(str(row[unimorph_col]))
            for feature, value in from_uni.items():
                if entry.get(feature) is None and value is not None:
                    entry[feature] = value
        rows.append(entry)
    norm_cells = pd.DataFrame(rows)

    # Normalize forms
    form_id_col = _find_column(forms, {"form_id"}, {"id_form"})
    lexeme_col = _find_column(forms, {"lexeme"}, {"lexeme_id"}, {"lemma"})
    cell_col = _find_column(forms, {"cell"}, {"cell_id"})
    phon_col = _find_column(forms, {"phon_form"}, {"ipa"}, {"phon"})
    missing: List[str] = []
    for name, col in [("form_id", form_id_col), ("lexeme", lexeme_col), ("cell", cell_col), ("phon_form", phon_col)]:
        if col is None:
            missing.append(name)
    if missing:
        raise DataIOError(f"Could not identify required columns in LeFFI forms table: {missing}")
    norm_forms = pd.DataFrame({
        "form_id": forms[form_id_col],
        "lexeme_id": forms[lexeme_col],
        "cell_id": forms[cell_col],
        "ipa": forms[phon_col].apply(_clean_phon_form),
    })
    norm_forms["orth_form"] = forms[form_id_col].apply(_infer_orth_from_form_id)

    # Normalize lexemes
    lexeme_id_col = _find_column(lexemes, {"lexeme_id"}, {"lemma_id"}, {"id_lexeme"}, {"lexeme"})
    if not lexeme_id_col:
        raise DataIOError("Could not identify lexeme identifier column in LeFFI lexemes table.")
    lemma_col = _find_column(lexemes, {"lemma"}, {"headword"}, {"orth"})
    freq_col = _find_column(lexemes, {"freq"}, {"frequency"})
    norm_lexemes = pd.DataFrame({"lexeme_id": lexemes[lexeme_id_col]})
    norm_lexemes["lemma"] = lexemes[lemma_col] if lemma_col else lexemes[lexeme_id_col]
    if freq_col:
        norm_lexemes["lemma_freq"] = lexemes[freq_col]

    # Merge
    merged = norm_forms.merge(norm_cells, on="cell_id", how="left", validate="many_to_one")
    merged = merged.merge(norm_lexemes, on="lexeme_id", how="left", validate="many_to_one")

    lookup = _slot_lookup(slotset)
    slot_indices: List[Optional[int]] = []
    slot_labels: List[Optional[str]] = []
    for key in merged[["mood", "tense", "person", "number"]].itertuples(index=False, name=None):
        info = lookup.get(key)
        if info is None:
            slot_indices.append(None)
            slot_labels.append(None)
        else:
            index, spec = info
            slot_indices.append(index)
            slot_labels.append(spec.label)
    merged = merged.assign(slot_index=slot_indices, slot_label=slot_labels)
    merged = merged[merged["slot_index"].notna()]

    merged["ipa"] = merged["ipa"].astype(object)
    merged["orth_form"] = merged["orth_form"].astype(object)
    merged.replace({"ipa": {None: pd.NA, "None": pd.NA, "nan": pd.NA, "NaN": pd.NA}}, inplace=True)
    merged.replace({"orth_form": {None: pd.NA, "None": pd.NA, "nan": pd.NA, "NaN": pd.NA}}, inplace=True)
    merged = merged.dropna(subset=["ipa", "orth_form", "lemma", "slot_index"])
    merged["slot_index"] = merged["slot_index"].astype(int)

    if merged.duplicated(subset=["lexeme_id", "slot_index"]).any():
        sort_keys = ["lexeme_id", "slot_index"]
        if "form_freq" in merged.columns:
            sort_keys.append("form_freq")
        merged = merged.sort_values(sort_keys, na_position="last")
        merged = merged.drop_duplicates(subset=["lexeme_id", "slot_index"], keep="first")

    grouped = merged.groupby("lexeme_id")
    required_slots = set(range(len(slotset)))
    complete_ids = grouped["slot_index"].apply(lambda idxs: set(idxs.dropna().astype(int)) == required_slots)
    complete_lexemes = set(complete_ids[complete_ids].index)
    filtered = merged[merged["lexeme_id"].isin(complete_lexemes)].sort_values(["lexeme_id", "slot_index"]).reset_index(drop=True)

    expected_columns = [
        "lexeme_id",
        "lemma",
        "slot_label",
        "slot_index",
        "orth_form",
        "ipa",
        "conjugation",
        "lemma_freq",
        "form_freq",
    ]
    for col in expected_columns:
        if col not in filtered.columns:
            filtered[col] = pd.NA
    filtered = filtered[[
        "lexeme_id",
        "lemma",
        "slot_label",
        "slot_index",
        "orth_form",
        "ipa",
        "conjugation",
        "lemma_freq",
        "form_freq",
    ]]
    return filtered


# ---- UniMorph + WikiPron helpers ----

def _normalise_orth_key(text: str) -> str:
    """Return a lenient normalised key for matching WikiPron orthography."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    stripped = []
    for char in text:
        if unicodedata.category(char) == "Mn":
            continue
        if char in {"'", "’"}:
            continue
        if char.isalpha():
            stripped.append(char.lower())
            continue
        if char.isdigit():
            stripped.append(char)
            continue
        if char in {"-", "_", " "}:
            continue
    return "".join(stripped)


def _load_wikipron(path: Optional[Path]) -> Mapping[str, str]:
    if path is None:
        return {}
    lookup: Dict[str, str] = {}
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"WikiPron file {resolved} does not exist")
    with resolved.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "\t" in line:
                orth, ipa = line.split("\t", 1)
            else:
                parts = line.split()
                if len(parts) < 2:
                    continue
                orth, ipa = parts[0], " ".join(parts[1:])
            orth_stripped = orth.strip()
            orth_norm = orth_stripped.lower()
            # Collapse internal spaces in IPA so suffix matching works (e.g., "j a m o" → "jamo").
            ipa_norm = "".join(ipa.strip().split())
            if orth_norm and ipa_norm and orth_norm not in lookup:
                lookup[orth_norm] = ipa_norm
            loose_key = _normalise_orth_key(orth_stripped)
            if loose_key and loose_key not in lookup:
                lookup[loose_key] = ipa_norm
    return lookup


def _lookup_ipa(form: str, lemma: str, wikipron: Mapping[str, str]) -> Optional[str]:
    """Return IPA for a surface form using exact or lenient WikiPron matches."""
    form_key = (form or "").strip().lower()
    if form_key in wikipron:
        return wikipron[form_key]
    loose_key = _normalise_orth_key(form or "")
    if loose_key in wikipron:
        return wikipron[loose_key]
    return None


def _parse_um_tags(tag_str: str) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    tokens = [tok.strip().upper() for tok in tag_str.split(";") if tok.strip()]
    if not tokens:
        return None, None, None, None
    if all(not tok.startswith("V") for tok in tokens):
        return None, None, None, None
    mood = next((tok for tok in tokens if tok in {"IND", "SBJV", "SUBJ"}), None)
    mood = {"IND": "IND", "SBJV": "SBJV", "SUBJ": "SBJV"}.get(mood or "", None)
    if mood is None:
        return None, None, None, None
    tense = next((tok for tok in tokens if tok in {"PRS", "PR", "PRES", "PRESENT"}), None)
    tense = {"PRS": "PRS", "PR": "PRS", "PRES": "PRS", "PRESENT": "PRS"}.get(tense or "", None)
    if tense is None:
        return None, None, None, None
    person = next((tok for tok in tokens if tok in {"1", "2", "3"}), None)
    number = next((tok for tok in tokens if tok in {"SG", "S", "PL", "P"}), None)
    if number in {"S", "P"}:
        number = "SG" if number == "S" else "PL"
    if not (person and number):
        return None, None, None, None
    return mood, tense, person, number


def build_unimorph_paradigms(
    unimorph_path: Path,
    slotset: Tuple[SlotSpec, ...],
    wikipron_path: Optional[Path],
    use_ipa: bool = True,
) -> pd.DataFrame:
    slot_lookup: Dict[Tuple[str, str, str, str], SlotSpec] = {
        (spec.mood, spec.tense, spec.person, spec.number): spec for spec in slotset
    }
    paradigms: MutableMapping[str, Dict[str, Tuple[str, str]]] = defaultdict(dict)
    processed = 0
    drop_reasons: Counter[str] = Counter()
    if use_ipa:
        wikipron = _load_wikipron(wikipron_path)
        if wikipron:
            logging.info("Loaded %d WikiPron entries", len(wikipron))
    else:
        wikipron = {}
        if wikipron_path is not None:
            logging.warning("Ignoring WikiPron path for orthographic-only mode")

    path = unimorph_path.expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 3:
                continue
            lemma = fields[0].strip()
            form = fields[1].strip()
            tags = fields[2].strip()
            if not lemma or not form or not tags:
                drop_reasons["missing_fields"] += 1
                continue
            mood, tense, person, number = _parse_um_tags(tags)
            if not (mood and tense and person and number):
                drop_reasons["unsupported_tags"] += 1
                continue
            processed += 1
            key = (mood, tense, person, number)
            slot_spec = slot_lookup.get(key)
            if slot_spec is None:
                drop_reasons["slot_not_in_slotset"] += 1
                continue
            lemma_store = paradigms[lemma]
            if slot_spec.label in lemma_store:
                drop_reasons["duplicate_slot"] += 1
                continue
            if use_ipa:
                ipa_form = _lookup_ipa(form, lemma, wikipron)
                if ipa_form is None:
                    drop_reasons["missing_wikipron"] += 1
                    continue  # require IPA coverage for this slot
            else:
                ipa_form = (form or "").strip()
            lemma_store[slot_spec.label] = (form, ipa_form)

    logging.info("Processed %d UniMorph rows", processed)
    if drop_reasons:
        logging.debug("UniMorph drops by reason: %s", dict(drop_reasons.most_common()))

    rows: List[Dict[str, object]] = []
    kept, dropped = 0, 0
    for lemma, slot_map in paradigms.items():
        if len(slot_map) < len(slotset):
            dropped += 1
            continue

        pending_rows: List[Dict[str, object]] = []
        complete = True
        for slot_index, slot_spec in enumerate(slotset):
            data = slot_map.get(slot_spec.label)
            if data is None:
                complete = False
                break
            orth_form, ipa_form = data
            pending_rows.append({
                "lexeme_id": lemma,
                "lemma": lemma,
                "slot_label": slot_spec.label,
                "slot_index": slot_index,
                "orth_form": orth_form,
                "ipa": ipa_form,
                "conjugation": None,
                "source": "UniMorph" if use_ipa else "UniMorph-Orth",
            })

        if complete and len(pending_rows) == len(slotset):
            rows.extend(pending_rows)
            kept += 1
        else:
            dropped += 1

    mode_label = "IPA+WikiPron" if use_ipa else "orthography-only"
    logging.info("Kept %d lemmas (%d dropped) [%s]", kept, dropped, mode_label)
    df = pd.DataFrame(rows)
    if df.empty:
        logging.warning("No paradigms constructed; check filters or input coverage")
        return df
    return df.sort_values(["lemma", "slot_index"]).reset_index(drop=True)


def write_paradigms(df: pd.DataFrame, out_path: Path) -> None:
    write_table(df, out_path)
