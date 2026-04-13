"""Post-hoc signature conditional entropy from saved lexicon snapshots.

Computes the mean ordered-pair conditional entropy on stem-signature coordinates
for each agent at each saved tick, then averages across agents and writes a
time-series TSV.

Examples:
  python -m analysis.posthoc_signature_conditional_entropy --run-dir data/default

  python -m analysis.posthoc_signature_conditional_entropy \
    --run-dir data/default \
    --out-name signature_conditional_entropy_from_lexicons.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

_LEXICON_FILENAME_RE = re.compile(r"agent_(?P<agent>\d+)_(?P<tick>\d+)_lexicon\.txt$")
_HEX_SIGNATURE_RE = re.compile(r"^[0-9a-f]+$")
_ACCENT_MARKS = "'\""
_GAP_MARKER = "_"
_MORPH_BOUNDARY = "+"


def _safe_mean(values: Sequence[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    if not finite:
        return float("nan")
    return sum(finite) / float(len(finite))


def _group_lexicon_files_by_tick(agent_lex_dir: Path) -> Dict[int, List[Path]]:
    files_by_tick: DefaultDict[int, List[Path]] = defaultdict(list)
    for path in sorted(agent_lex_dir.glob("agent_*_*_lexicon.txt")):
        match = _LEXICON_FILENAME_RE.search(path.name)
        if not match:
            continue
        files_by_tick[int(match.group("tick"))].append(path)
    return dict(files_by_tick)


def _strings_to_signature(strings: Sequence[str]) -> Tuple[int, ...]:
    mapping: Dict[str, int] = {}
    signature: List[int] = []
    next_id = 0
    for value in strings:
        if value not in mapping:
            mapping[value] = next_id
            next_id += 1
        signature.append(mapping[value])
    return tuple(signature)


def _remove_accents(form: str) -> str:
    return "".join(ch for ch in form if ch not in _ACCENT_MARKS)


def _extract_stem(form: str) -> str:
    if _GAP_MARKER in form:
        _, rest = form.split(_GAP_MARKER, 1)
    else:
        rest = form
    if _MORPH_BOUNDARY in rest:
        stem, _ = rest.split(_MORPH_BOUNDARY, 1)
    else:
        stem = rest
    return _remove_accents(stem)


def _signature_from_forms(forms: Sequence[str]) -> Tuple[int, ...]:
    stems = [_extract_stem(form) for form in forms]
    return _strings_to_signature(stems)


def _parse_signature_field(raw: str, num_slots: int) -> Optional[Tuple[int, ...]]:
    value = (raw or "").strip().lower()
    if not value:
        return None
    if _HEX_SIGNATURE_RE.fullmatch(value) and len(value) == num_slots:
        return tuple(int(ch, 16) for ch in value)
    if value.startswith("(") and value.endswith(")"):
        inner = value[1:-1].strip()
        if not inner:
            return tuple()
        try:
            parsed = tuple(int(part.strip()) for part in inner.split(",") if part.strip())
        except ValueError:
            return None
        return parsed if len(parsed) == num_slots else None
    return None


def load_signatures_from_lexicon(path: Path) -> List[Tuple[int, ...]]:
    signatures: List[Tuple[int, ...]] = []
    with Path(path).open("r") as stm:
        for line in stm:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            signature_field = parts[2]
            forms = parts[6].split(" ") if parts[6] else []
            if not forms:
                continue
            signature = _parse_signature_field(signature_field, len(forms))
            if signature is None:
                signature = _signature_from_forms(forms)
            signatures.append(signature)
    if signatures:
        slot_count = len(signatures[0])
        if any(len(signature) != slot_count for signature in signatures):
            raise ValueError(f"Inconsistent signature lengths in {path}")
    return signatures


def mean_signature_conditional_entropy(
    signatures: Sequence[Tuple[int, ...]],
    *,
    exclude_first_slot: bool = False,
) -> float:
    if not signatures:
        return float("nan")
    nslots = len(signatures[0])
    if nslots < 2:
        return float("nan")
    if any(len(signature) != nslots for signature in signatures):
        raise ValueError("All signatures must have the same number of slots")

    slot_indices = list(range(1 if exclude_first_slot else 0, nslots))
    if len(slot_indices) < 2:
        return float("nan")

    total_lexemes = float(len(signatures))
    pair_entropies: List[float] = []
    for predictor in slot_indices:
        for target in slot_indices:
            if predictor == target:
                continue
            predictor_counts: DefaultDict[int, int] = defaultdict(int)
            pair_counts: DefaultDict[Tuple[int, int], int] = defaultdict(int)
            for signature in signatures:
                src = int(signature[predictor])
                dst = int(signature[target])
                predictor_counts[src] += 1
                pair_counts[(src, dst)] += 1
            entropy = 0.0
            for (src, _dst), count in pair_counts.items():
                p_joint = count / total_lexemes
                p_cond = count / float(predictor_counts[src])
                entropy -= p_joint * math.log(p_cond, 2)
            pair_entropies.append(entropy)

    return _safe_mean(pair_entropies)


def mean_signature_conditional_entropy_for_lexicon(
    path: Path,
    *,
    exclude_first_slot: bool = False,
) -> float:
    return mean_signature_conditional_entropy(
        load_signatures_from_lexicon(path),
        exclude_first_slot=exclude_first_slot,
    )


def mean_signature_conditional_entropy_for_lexicon_paths(
    paths: Iterable[Path],
    *,
    exclude_first_slot: bool = False,
) -> float:
    per_agent = [
        mean_signature_conditional_entropy_for_lexicon(
            path,
            exclude_first_slot=exclude_first_slot,
        )
        for path in paths
    ]
    return _safe_mean(per_agent)


def compute_signature_conditional_entropy_from_lexicons(
    agent_lex_dir: Path,
    pop_stats_dir: Path,
    *,
    out_name: str = "signature_conditional_entropy_from_lexicons.tsv",
    exclude_first_slot: bool = False,
) -> Path:
    agent_lex_dir = Path(agent_lex_dir)
    pop_stats_dir = Path(pop_stats_dir)
    pop_stats_dir.mkdir(parents=True, exist_ok=True)

    files_by_tick = _group_lexicon_files_by_tick(agent_lex_dir)
    if not files_by_tick:
        raise FileNotFoundError(f"No lexicon snapshots under {agent_lex_dir}")

    out_path = pop_stats_dir / out_name
    with out_path.open("w", newline="") as stm:
        writer = csv.DictWriter(
            stm,
            fieldnames=[
                "tick",
                "mean_signature_conditional_entropy",
                "num_agents_with_data",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for tick in sorted(files_by_tick.keys()):
            files = files_by_tick[tick]
            values = [
                mean_signature_conditional_entropy_for_lexicon(
                    path,
                    exclude_first_slot=exclude_first_slot,
                )
                for path in files
            ]
            finite = [value for value in values if not math.isnan(value)]
            writer.writerow(
                {
                    "tick": tick,
                    "mean_signature_conditional_entropy": (
                        f"{_safe_mean(finite):.6f}" if finite else "nan"
                    ),
                    "num_agents_with_data": len(finite),
                }
            )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute a post-hoc time series of signature conditional entropy from saved lexicons."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to a data/<run> directory with agent_stats/lexicons and pop_stats.",
    )
    parser.add_argument(
        "--out-name",
        default="signature_conditional_entropy_from_lexicons.tsv",
        help="Output TSV name under pop_stats/.",
    )
    parser.add_argument(
        "--exclude-first-slot",
        action="store_true",
        help="Exclude slot 0 from the ordered-pair average.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_path = compute_signature_conditional_entropy_from_lexicons(
        agent_lex_dir=run_dir / "agent_stats" / "lexicons",
        pop_stats_dir=run_dir / "pop_stats",
        out_name=args.out_name,
        exclude_first_slot=args.exclude_first_slot,
    )
    print(str(out_path.resolve()))


if __name__ == "__main__":
    main()
