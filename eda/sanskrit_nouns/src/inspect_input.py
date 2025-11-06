import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Set, Tuple

from .signature import compute_lexeme_signature, ordered_slots_24

def _parse_slot_gender(tag: str) -> Optional[Tuple[str, str]]:
    """
    Expected tag format: N;CASE;NUM;GENDER -> returns ("CASE;NUM", GENDER)
    Returns None if not a noun tag or malformed.
    """
    parts = tag.split(";")
    if len(parts) < 4:
        return None
    if parts[0] != "N":
        return None
    return f"{parts[1]};{parts[2]}", parts[3]


def analyze_san2(tsv_path: Path) -> Mapping[str, object]:
    total_rows = 0

    lemma_to_genders: Dict[str, Set[str]] = defaultdict(set)
    lemma_to_slots_union: Dict[str, Set[str]] = defaultdict(set)
    lg_to_slots: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    lg_to_tag: Dict[Tuple[str, str], str] = {}

    # Duplicate accounting
    unique_row_keys: Set[Tuple[str, str, str, str]] = set()  # (lemma, gender, slot, form)
    lg_slot_to_forms: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
    # Counts for normalized duplicates
    normalized_dup_counter: Dict[Tuple[str, str, str, str], int] = defaultdict(int)
    # Counts for raw triple duplicates (lemma, form, tag) without parsing
    raw_triple_counter: Dict[Tuple[str, str, str], int] = defaultdict(int)

    with Path(tsv_path).expanduser().open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            lemma, form, tag = row[0], row[1], row[2]
            # Raw triple counting (exact equality on core TSV columns)
            raw_triple_counter[(lemma, form, tag)] += 1

            parsed = _parse_slot_gender(tag)
            if parsed is None:
                continue
            slot, gender = parsed
            total_rows += 1

            lemma_to_genders[lemma].add(gender)
            lemma_to_slots_union[lemma].add(slot)
            lg_to_slots[(lemma, gender)].add(slot)
            if (lemma, gender) not in lg_to_tag:
                lg_to_tag[(lemma, gender)] = tag

            key4 = (lemma, gender, slot, form)
            unique_row_keys.add(key4)
            normalized_dup_counter[key4] += 1
            lg_slot_to_forms[(lemma, gender, slot)].add(form)

    # Compute metrics
    unique_lemmas = len(lemma_to_genders)
    unique_lemma_gender = len(lg_to_slots)

    # Complete paradigms = has all 24 slots for that lemma+gender
    COMPLETE_SLOTS = 24
    num_complete_lg = sum(1 for slots in lg_to_slots.values() if len(slots) >= COMPLETE_SLOTS)

    # Lemma-level: how many lemmas have multiple genders
    lemmas_multi_gender = sum(1 for genders in lemma_to_genders.values() if len(genders) > 1)

    # Distribution of gender counts per lemma
    gender_count_hist: Dict[int, int] = defaultdict(int)
    for genders in lemma_to_genders.values():
        gender_count_hist[len(genders)] += 1

    # Duplicates by exact normalized row (same lemma, gender, slot, form) for nouns
    exact_unique_rows = len(unique_row_keys)
    normalized_total = sum(normalized_dup_counter.values())
    exact_duplicate_rows = max(0, normalized_total - exact_unique_rows)

    # Raw triple duplicates across all lines (may include non-nouns)
    raw_total = sum(raw_triple_counter.values())
    raw_unique = sum(1 for c in raw_triple_counter.values() if c >= 1)
    raw_duplicates = max(0, raw_total - raw_unique)

    # Top duplicate examples
    top_normalized = sorted(((k, c) for k, c in normalized_dup_counter.items() if c > 1), key=lambda kv: kv[1], reverse=True)[:10]
    top_raw = sorted(((k, c) for k, c in raw_triple_counter.items() if c > 1), key=lambda kv: kv[1], reverse=True)[:10]

    # Duplicates at slot-level (more than one form per lemma+gender+slot)
    lg_slot_with_multi_forms = sum(1 for forms in lg_slot_to_forms.values() if len(forms) > 1)
    total_extra_forms_over_slots = sum(max(0, len(forms) - 1) for forms in lg_slot_to_forms.values())

    # Slot-count distribution across lemma+gender
    slot_count_hist: Dict[int, int] = defaultdict(int)
    for slots in lg_to_slots.values():
        slot_count_hist[len(slots)] += 1

    # Simulate pipeline acceptance exactly (deterministic)
    slots_order = ordered_slots_24()
    pipeline_pass = 0
    pipeline_skipped_by_reason: Dict[str, int] = defaultdict(int)
    for (lemma, gender), slots in lg_to_slots.items():
        # build slot->form mapping for compute_lexeme_signature
        slot_map: Dict[Tuple[str, str], str] = {}
        for slot in slots:
            case, num = slot.split(";")
            forms_set = lg_slot_to_forms.get((lemma, gender, slot), set())
            if not forms_set:
                continue
            form_choice = next(iter(forms_set))
            slot_map[(case, num)] = form_choice

        tag = lg_to_tag.get((lemma, gender), "")
        rec, reason = compute_lexeme_signature(lemma, tag, slot_map, slots_order)
        if rec is not None:
            pipeline_pass += 1
        else:
            pipeline_skipped_by_reason[reason or "unknown"] += 1


    return {
        "total_rows": total_rows,
        "unique_lemmas": unique_lemmas,
        "unique_lemma_gender": unique_lemma_gender,
        "num_complete_paradigms_lemma_gender": num_complete_lg,
        "lemmas_with_multiple_genders": lemmas_multi_gender,
        "gender_count_hist": dict(sorted(gender_count_hist.items())),
        "slot_count_hist_lemma_gender": dict(sorted(slot_count_hist.items())),
        "exact_unique_rows": exact_unique_rows,
        "exact_duplicate_rows": exact_duplicate_rows,
        "lemma_gender_slot_with_multiple_forms": lg_slot_with_multi_forms,
        "extra_forms_over_slots": total_extra_forms_over_slots,
        "normalized_duplicates_total": exact_duplicate_rows,
        "raw_triple_duplicates_total": raw_duplicates,
        "examples_top_normalized_duplicates": [
            {"lemma": k[0], "gender": k[1], "slot": k[2], "form": k[3], "count": c}
            for k, c in top_normalized
        ],
        "examples_top_raw_triple_duplicates": [
            {"lemma": k[0], "form": k[1], "tag": k[2], "count": c}
            for k, c in top_raw
        ],
        "would_enter_pipeline_total": pipeline_pass,
        "would_skip_pipeline_by_reason": dict(sorted(pipeline_skipped_by_reason.items(), key=lambda kv: kv[1], reverse=True)),
    }


def _build_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inspect SAN2 TSV: counts of lexemes, completeness, and duplicates")
    p.add_argument("--in", dest="in_path", default="data/san2_nouns.tsv", help="Path to SAN2 TSV (lemma\tform\ttag)")
    p.add_argument("--out", dest="out_path", default="results/tables/san2/inspect_summary.json", help="Where to write JSON summary")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_args().parse_args(argv)
    summary = analyze_san2(Path(args.in_path))
    out_path = Path(args.out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "unique_lemmas": summary["unique_lemmas"],
        "unique_lemma_gender": summary["unique_lemma_gender"],
        "num_complete_paradigms_lemma_gender": summary["num_complete_paradigms_lemma_gender"],
        "lemmas_with_multiple_genders": summary["lemmas_with_multiple_genders"],
        "normalized_duplicates_total": summary["normalized_duplicates_total"],
        "raw_triple_duplicates_total": summary["raw_triple_duplicates_total"],
        "lemma_gender_slot_with_multiple_forms": summary["lemma_gender_slot_with_multiple_forms"],
        "would_enter_pipeline_total": summary["would_enter_pipeline_total"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()


