"""Statistical summaries for stem signatures.

Computes descriptive statistics (e.g., entropy, top-K mass) and optionally
writes the signature distribution table. Lean API; no null model.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .common import configure_logging
# Removed dependency on encode_signature


def signature_distribution(
    signatures: Iterable[Sequence[int]],
    weights: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    """Public helper to compute signature distribution from sequences.

    Returns a DataFrame sorted by mass with columns: signature (key string),
    mass, probability.
    """
    dist_df, _ = _distribution(signatures, weights)
    return dist_df


def load_signatures_table(path: Path, stems_column: str = "stems_ipa") -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Signature file {path} does not exist")
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix in {".csv", ".tsv"}:
        sep = "," if path.suffix == ".csv" else "\t"
        try:
            df = pd.read_csv(path, sep=sep)
        except pd.errors.EmptyDataError:
            # Create an empty table with expected schema to avoid downstream crashes
            df = pd.DataFrame(
                columns=[
                    "lexeme_id",
                    "lemma",
                    "conjugation",
                    "lemma_freq",
                    "signature",
                    "stems_ipa",
                    "forms_ipa",
                    "slots",
                    "removed_suffixes_ipa",
                ]
            )
    else:
        raise ValueError("Unsupported input format; use parquet, csv, or tsv")
    return _coerce_list_columns(df, stems_column)


def _coerce_list_columns(df: pd.DataFrame, stems_column: str) -> pd.DataFrame:
    list_columns = {"signature", "slots", stems_column}
    for optional in ("stems_ipa", "stems_orth", "forms_ipa"):
        if optional in df.columns:
            list_columns.add(optional)
    coerced = df.copy()
    for col in list_columns:
        if col in coerced.columns:
            coerced[col] = coerced[col].apply(_ensure_list)
    if "fallback_used" in coerced.columns:
        coerced["fallback_used"] = coerced["fallback_used"].astype(bool)
    return coerced


def _ensure_list(value) -> List[str]:
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, np.ndarray)):
        return list(value)
    if pd.isna(value):  # type: ignore[arg-type]
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            import ast

            try:
                parsed = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                return [value]
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, (tuple, np.ndarray)):
            return list(parsed)
        return [parsed]
    return [value]


def _ensure_ints(values: Sequence[object]) -> List[int]:
    ints: List[int] = []
    for item in values:
        if isinstance(item, bool):
            raise ValueError("Boolean value cannot be coerced to int signature component")
        try:
            ints.append(int(item))
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive branch
            raise ValueError(f"Signature values must be integers; received {item!r}") from exc
    return ints


def _signature_key(signature: Sequence[int]) -> str:
    return "-".join(str(int(x)) for x in signature)


def _distribution(
    signatures: Iterable[Sequence[int]],
    weights: Optional[Iterable[float]] = None,
) -> Tuple[pd.DataFrame, float]:
    counter: MutableMapping[str, float] = Counter()
    total_weight = 0.0
    if weights is None:
        for sig in signatures:
            key = _signature_key(sig)
            counter[key] += 1.0
            total_weight += 1.0
    else:
        for sig, weight in zip(signatures, weights):
            key = _signature_key(sig)
            counter[key] += float(weight)
            total_weight += float(weight)
    dist_df = (
        pd.DataFrame({"signature": list(counter.keys()), "mass": list(counter.values())})
        .sort_values("mass", ascending=False)
        .reset_index(drop=True)
    )
    if total_weight > 0:
        dist_df["probability"] = dist_df["mass"] / total_weight
    else:
        dist_df["probability"] = 0.0
    return dist_df, total_weight


def _entropy(probabilities: np.ndarray) -> float:
    probs = probabilities[probabilities > 0]
    if probs.size == 0:
        return 0.0
    return float(-np.sum(probs * np.log(probs)))


def _topk_mass(probabilities: np.ndarray, k: int) -> float:
    if probabilities.size == 0:
        return 0.0
    probs_sorted = np.sort(probabilities)[::-1]
    return float(np.sum(probs_sorted[: min(k, probs_sorted.size)]))




def compute_statistics(
    df: pd.DataFrame,
    topk: int,
    weight_column: Optional[str],
) -> Tuple[Dict[str, object], pd.DataFrame]:
    if df.empty:
        raise ValueError("Signature table is empty; nothing to analyse")

    signatures = [_ensure_ints(sig) for sig in df["signature"].tolist()]

    weights: Optional[np.ndarray] = None
    if weight_column and weight_column in df.columns:
        weights = df[weight_column].to_numpy(dtype=float)
    elif weight_column:
        logging.warning("Weight column '%s' not found; falling back to uniform weights", weight_column)

    dist_df, total_weight = _distribution(signatures, weights)
    probabilities = dist_df["probability"].to_numpy(dtype=float)
    entropy_value = _entropy(probabilities)
    topk_value = _topk_mass(probabilities, topk)

    summary: Dict[str, object] = {
        "N_lemmas": int(len(df)),
        "N_signatures": int(len(dist_df)),
        "total_weight": float(total_weight),
        "topk": topk,
        "topk_mass": float(topk_value),
        "entropy": float(entropy_value),
    }

    top_signatures = dist_df.head(min(10, len(dist_df))).copy()
    top_signatures["rank"] = np.arange(1, len(top_signatures) + 1)
    summary["dominant_signatures"] = top_signatures.to_dict(orient="records")

    return summary, dist_df


def _write_summary(summary: Mapping[str, object], out_path: Path) -> None:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)


def _write_distribution(dist_df: pd.DataFrame, out_path: Optional[Path]) -> None:
    if out_path is None:
        return
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        dist_df.to_parquet(out_path, index=False)
    elif out_path.suffix in {".csv", ".tsv"}:
        sep = "," if out_path.suffix == ".csv" else "\t"
        dist_df.to_csv(out_path, index=False, sep=sep)
    else:
        raise ValueError("Unsupported distribution output format")


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Signature distribution statistics")
    parser.add_argument("--sigs", required=True, type=Path, help="Input signatures table")
    parser.add_argument("--out", required=True, type=Path, help="Summary JSON output path")
    parser.add_argument("--distribution-out", type=Path, default=None, help="Optional CSV/Parquet of signature distribution")
    parser.add_argument("--topk", type=int, default=10, help="Top-K mass to report (default: 10)")
    parser.add_argument("--weight-column", type=str, default=None, help="Optional weight column (e.g., lemma frequency)")
    parser.add_argument("--stems-column", type=str, default="stems_ipa", help="Column containing stem sequences")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    configure_logging(args.verbose)

    logging.info("Loading signatures from %s", args.sigs)
    df = load_signatures_table(args.sigs, stems_column=args.stems_column)

    summary, dist_df = compute_statistics(
        df,
        topk=args.topk,
        weight_column=args.weight_column,
    )

    logging.info("Entropy = %.4f, Top-%d mass = %.3f", summary["entropy"], args.topk, summary["topk_mass"])

    _write_summary(summary, args.out)
    _write_distribution(dist_df, args.distribution_out)
    logging.info("Wrote summary to %s", args.out)
    if args.distribution_out:
        logging.info("Wrote distribution table to %s", args.distribution_out)


if __name__ == "__main__":  # pragma: no cover
    main()
