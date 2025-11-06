import argparse
import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .parser import REVERSE_RULES, get_declension_class, parse_slot_from_tag


_CASES = ["NOM", "VOC", "ACC", "INS", "DAT", "ABL", "GEN", "LOC"]
_NUMBERS = ["SG", "DU", "PL"]


Case = str
Number = str
Slot = Tuple[Case, Number]


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def ordered_slots_24() -> List[Slot]:
    return [(c, n) for c in _CASES for n in _NUMBERS]


def encode_signature(stems: Sequence[Optional[str]]) -> List[int]:
    mapping: Dict[str, int] = {}
    signature: List[int] = []
    next_id = 0
    for stem in stems:
        key = stem if stem is not None else ""
        if key not in mapping:
            mapping[key] = next_id
            next_id += 1
        signature.append(mapping[key])
    return signature


@dataclass
class LexemeRecord:
    lemma: str
    gender: str
    decl_class: str
    slots: List[str]
    forms_orth: List[str]
    stems_orth: List[Optional[str]]
    signature: List[int]


def _iter_san2_rows(path: Path) -> Iterator[Tuple[str, str, str, str]]:
    with Path(path).expanduser().open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            lemma, form, tag = row[0], row[1], row[2]
            parts = tag.split(";")
            if not parts or parts[0] != "N":
                continue
            slot = parse_slot_from_tag(tag)
            if not slot:
                continue
            yield lemma, form, tag, slot


def build_lemma_slot_forms(tsv_path: Path) -> Tuple[Dict[Tuple[str, str], Dict[Slot, str]], Dict[Tuple[str, str], str]]:
    """
    Build maps keyed by (lemma, gender) so homographic lemmas with
    different genders are treated as distinct lexemes.
    Returns:
      - slots map: (lemma, gender) -> { (CASE, NUM) -> form }
      - tag map:   (lemma, gender) -> a representative tag string
    """
    lg_to_slots: Dict[Tuple[str, str], Dict[Slot, str]] = defaultdict(dict)
    lg_to_tag: Dict[Tuple[str, str], str] = {}
    for lemma, form, tag, slot_label in _iter_san2_rows(tsv_path):
        parts = tag.split(";")
        gender = parts[-1] if len(parts) >= 2 else ""
        case, number = slot_label.split(";")
        slot: Slot = (case, number)
        key = (lemma, gender)
        if slot not in lg_to_slots[key]:
            lg_to_slots[key][slot] = form
        if key not in lg_to_tag:
            lg_to_tag[key] = tag
    return lg_to_slots, lg_to_tag


def compute_lexeme_signature(
    lemma: str,
    tag: str,
    slot_to_form: Mapping[Slot, str],
    slots_order: Sequence[Slot],
) -> Tuple[Optional[LexemeRecord], Optional[str]]:
    decl_class = get_declension_class(lemma, tag)
    if decl_class is None:
        return None, "no_declension_class"

    # Require full paradigms: all slots must have an attested form
    if not all(slot in slot_to_form for slot in slots_order):
        return None, "incomplete_paradigm"

    forms: List[str] = []
    stems: List[Optional[str]] = []
    removed: List[Optional[str]] = []
    slot_labels: List[str] = []

    for slot in slots_order:
        slot_labels.append(f"{slot[0]};{slot[1]}")
        form = slot_to_form.get(slot)
        if form is None:
            forms.append("")
            stems.append(None)
            removed.append(None)
            continue
        forms.append(form)
        slot_label = f"{slot[0]};{slot[1]}"
        rule = REVERSE_RULES.get(decl_class, {}).get(slot_label)
        if rule is None:
            stems.append(None)
            removed.append(None)
        else:
            recovered = rule(form)
            stems.append(recovered)
            removed.append(None)

    canonical = lemma or ""
    if canonical:
        for i, form in enumerate(forms):
            if not form:
                continue
            if form.startswith(canonical):
                stems[i] = canonical

    non_null = [s for s in stems if s is not None]
    if non_null:
        equal_canon = sum(1 for s in non_null if s == canonical)
        if equal_canon >= max(1, (len(non_null) // 2) + 1):
            for i, form in enumerate(forms):
                if form and stems[i] is None:
                    stems[i] = canonical

    extracted = sum(1 for s in stems if s is not None)
    if extracted < 8:
        return None, "insufficient_stems"

    signature = encode_signature(stems)
    gender = ""
    parts = tag.split(";")
    if len(parts) >= 2:
        gender = parts[-1]
    return LexemeRecord(
        lemma=lemma,
        gender=gender,
        decl_class=decl_class,
        slots=list(slot_labels),
        forms_orth=forms,
        stems_orth=stems,
        signature=signature,
    ), None


def write_signatures(records: Sequence[LexemeRecord], out_path: Path) -> None:
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "lexeme_id",
            "lemma",
            "gender",
            "decl_class",
            "signature",
            "slots",
            "forms_orth",
            "stems_orth",
        ])
        for rec in records:
            writer.writerow([
                f"{rec.lemma}#{rec.gender}" if rec.gender else rec.lemma,
                rec.lemma,
                rec.gender,
                rec.decl_class,
                json.dumps(rec.signature, ensure_ascii=False),
                json.dumps(rec.slots, ensure_ascii=False),
                json.dumps(rec.forms_orth, ensure_ascii=False),
                json.dumps(rec.stems_orth, ensure_ascii=False),
            ])


def signature_distribution(records: Sequence[LexemeRecord]) -> List[Dict[str, object]]:
    counts: Dict[str, int] = {}
    representative: Dict[str, str] = {}
    total = 0
    for rec in records:
        label = "-".join(str(i) for i in rec.signature)
        counts[label] = counts.get(label, 0) + 1
        total += 1
        if label not in representative:
            representative[label] = rec.lemma
    dist: List[Dict[str, object]] = []
    for label, mass in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
        prob = (mass / total) if total else 0.0
        dist.append({
            "signature_label": label,
            "mass": mass,
            "probability": prob,
            "representative": representative.get(label),
        })
    return dist


def write_distribution(dist: Sequence[Mapping[str, object]], out_path: Path) -> None:
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["signature_label", "mass", "probability", "representative"])
        writer.writeheader()
        for row in dist:
            writer.writerow(row)


def write_summary(
    dist: Sequence[Mapping[str, object]],
    out_path: Path,
    topk: int = 10,
    meta: Optional[Mapping[str, object]] = None,
) -> None:
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_mass = sum(int(d["mass"]) for d in dist)
    probs = [float(d["probability"]) for d in dist]
    probs_sorted = sorted(probs, reverse=True)
    topk_mass = sum(probs_sorted[: min(topk, len(probs_sorted))]) if probs_sorted else 0.0
    summary = {
        "N_lemmas": total_mass,
        "N_signatures": len(dist),
        "topk": topk,
        "topk_mass": topk_mass,
        "entropy": -sum(p * (0.0 if p <= 0.0 else __import__("math").log2(p)) for p in probs if p > 0.0),
    }
    if meta:
        # Shallow merge of extra metadata like skipped counts
        summary.update(dict(meta))
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run(tsv_path: Path, out_tables_dir: Path, verbose: bool = False) -> Tuple[Path, Path, Path, List[LexemeRecord]]:
    _configure_logging(verbose)
    logging.info("Reading SAN2 nouns: %s", tsv_path)
    lemma_slots, lemma_tags = build_lemma_slot_forms(tsv_path)
    slots = ordered_slots_24()

    logging.info("Computing signatures")
    records: List[LexemeRecord] = []
    skipped_by_reason: Dict[str, int] = {}
    for (lemma, gender), slot_map in lemma_slots.items():
        tag = lemma_tags.get((lemma, gender), "")
        rec, reason = compute_lexeme_signature(lemma, tag, slot_map, slots)
        if rec is not None:
            records.append(rec)
        else:
            key = reason or "unknown"
            skipped_by_reason[key] = skipped_by_reason.get(key, 0) + 1

    tables_dir = Path(out_tables_dir).expanduser().resolve()
    tables_dir.mkdir(parents=True, exist_ok=True)
    sigs_path = tables_dir / "signatures_san2.csv"
    dist_path = tables_dir / "signature_distribution_san2.csv"
    summary_path = tables_dir / "summary_san2.json"

    logging.info("Writing tables to %s", tables_dir)
    write_signatures(records, sigs_path)
    dist = signature_distribution(records)
    write_distribution(dist, dist_path)
    total_lexemes = len(lemma_slots)
    distinct_lemmas = len({lemma for (lemma, _gender) in lemma_slots.keys()})
    skipped_total = total_lexemes - len(records)
    if skipped_total > 0:
        logging.info(
            "Skipped lexemes: total=%d | reasons=%s",
            skipped_total,
            ", ".join(f"{k}={v}" for k, v in sorted(skipped_by_reason.items(), key=lambda kv: kv[1], reverse=True)),
        )
    write_summary(
        dist,
        summary_path,
        meta={
            "N_input_lemmas": distinct_lemmas,
            "N_input_lexemes": total_lexemes,
            "N_processed": len(records),
            "N_skipped": skipped_total,
            "skipped_by_reason": skipped_by_reason,
        },
    )

    logging.info("Done: %d lexemes, %d signatures", len(records), len(dist))
    return sigs_path, dist_path, summary_path, records


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute stem alternation signatures for SAN2 nouns (src_4)")
    p.add_argument("--in", dest="in_path", default="data/san2_nouns.tsv", help="Path to SAN2 nouns TSV (lemma\tform\ttags)")
    p.add_argument(
        "--outdir",
        dest="outdir",
        default="results/tables/san2",
        help="Directory to write CSV/JSON outputs",
    )
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    run(Path(args.in_path), Path(args.outdir), verbose=args.verbose)


if __name__ == "__main__": 
    main()
