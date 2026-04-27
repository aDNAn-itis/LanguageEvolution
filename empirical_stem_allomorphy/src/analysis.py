"""Cross-method signature analysis helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from dataset_io.output import STEM_LEXEMES_FILENAME
from utils import parse_signature


def signature_distribution(
    signatures: Iterable[Sequence[int]],
) -> pd.DataFrame:
    """Return a sorted distribution table over signatures."""
    mass_by_key: dict[str, float] = {}
    total = 0.0

    for signature in signatures:
        key = "-".join(str(int(x)) for x in signature)
        mass_by_key[key] = mass_by_key.get(key, 0.0) + 1.0
        total += 1.0

    table = (
        pd.DataFrame(
            {
                "signature": list(mass_by_key.keys()),
                "mass": list(mass_by_key.values()),
            }
        )
        .sort_values(["mass", "signature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    if table.empty:
        table["probability"] = pd.Series(dtype=float)
        table["signature_list"] = pd.Series(dtype=object)
        return table
    table["probability"] = table["mass"] / max(total, 1.0)
    table["signature_list"] = table["signature"].map(parse_signature)
    return table


def compute_signature_statistics(
    table: pd.DataFrame,
    *,
    signature_column: str = "signature",
    topk: int = 10,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Compute JSON-friendly summary stats and full signature distribution."""
    if signature_column not in table.columns:
        raise KeyError(f"Missing signature column: {signature_column}")

    signatures = [parse_signature(value) for value in table[signature_column].tolist()]
    dist = signature_distribution(signatures)
    probs = dist.get("probability", pd.Series(dtype=float)).to_numpy(dtype=float)

    positive = probs[probs > 0]
    entropy = float(-np.sum(positive * np.log(positive))) if len(positive) else 0.0
    probs_sorted = np.sort(probs)[::-1] if len(probs) else np.array([], dtype=float)
    topk_mass = float(probs_sorted[: max(topk, 0)].sum()) if len(probs_sorted) else 0.0

    dominant = dist.head(min(10, len(dist))).copy()
    dominant["rank"] = np.arange(1, len(dominant) + 1)
    summary: dict[str, object] = {
        "N_lemmas": int(len(table)),
        "N_signatures": int(len(dist)),
        "total_mass": float(dist.get("mass", pd.Series(dtype=float)).sum()),
        "topk": int(topk),
        "topk_mass": float(topk_mass),
        "entropy": float(entropy),
        "top1_mass": float(probs_sorted[:1].sum()) if len(probs_sorted) else 0.0,
        "top5_mass": float(probs_sorted[:5].sum()) if len(probs_sorted) else 0.0,
        "dominant_signatures": dominant.to_dict(orient="records"),
    }
    return summary, dist


def resolve_signature_table_path(path: Path) -> Path:
    """Resolve a stem-signature table from either a CSV path or run directory."""
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        candidate = resolved / STEM_LEXEMES_FILENAME
        if not candidate.exists():
            raise FileNotFoundError(f"No {STEM_LEXEMES_FILENAME} found under {resolved}")
        return candidate
    if not resolved.exists():
        raise FileNotFoundError(f"Signature table not found: {resolved}")
    return resolved


def sample_signature_examples(
    table: pd.DataFrame,
    *,
    signature: str,
    n: int,
    signature_column: str = "signature",
    random_state: int | None = None,
) -> pd.DataFrame:
    """Return up to *n* random lexeme rows matching one canonical signature."""
    if signature_column not in table.columns:
        raise KeyError(f"Missing signature column: {signature_column}")
    target = "-".join(str(part) for part in parse_signature(signature))
    if not target:
        raise ValueError(f"Invalid signature: {signature!r}")

    normalized = table.copy()
    normalized[signature_column] = normalized[signature_column].map(
        lambda value: "-".join(str(part) for part in parse_signature(value))
    )
    matches = normalized[normalized[signature_column] == target].copy()
    if matches.empty or n <= 0:
        return matches.head(0).reset_index(drop=True)
    sample_size = min(int(n), len(matches))
    return (
        matches.sample(n=sample_size, random_state=random_state)
        .sort_values("lexeme" if "lexeme" in matches.columns else signature_column)
        .reset_index(drop=True)
    )


def lexeme_signature_mismatches(
    merged: pd.DataFrame,
    *,
    left_label: str = "left",
    right_label: str = "right",
    lexeme_column: str = "lexeme",
) -> pd.DataFrame:
    """Filter a merged comparison table to shared lexemes with different signatures."""
    required = {
        lexeme_column,
        f"{left_label}_signature",
        f"{right_label}_signature",
        "signature_match",
        "_merge",
    }
    missing = sorted(required.difference(merged.columns))
    if missing:
        listed = ", ".join(missing)
        raise KeyError(f"Merged comparison table missing required columns: {listed}")

    mismatches = merged[
        (merged["_merge"] == "both")
        & (~merged["signature_match"].fillna(False).astype(bool))
    ].copy()
    sort_columns = [
        f"{left_label}_signature",
        f"{right_label}_signature",
        lexeme_column,
    ]
    return mismatches.sort_values(sort_columns).reset_index(drop=True)


def compare_segmented_form_tables(
    left_table: pd.DataFrame,
    right_table: pd.DataFrame,
    *,
    left_label: str = "left",
    right_label: str = "right",
    include_unshared: bool = False,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Compare normalized segmented-form rows across two methods."""
    key_columns = ["lexeme", "cell"]
    value_columns = ["surface_form", "stem", "suffix"]
    required = set(key_columns + value_columns)
    for name, table in ((left_label, left_table), (right_label, right_table)):
        missing = sorted(required.difference(table.columns))
        if missing:
            listed = ", ".join(missing)
            raise KeyError(f"{name} segmented table missing required columns: {listed}")

    left = left_table[key_columns + value_columns].rename(
        columns={column: f"{left_label}_{column}" for column in value_columns}
    )
    right = right_table[key_columns + value_columns].rename(
        columns={column: f"{right_label}_{column}" for column in value_columns}
    )
    merged = left.merge(right, on=key_columns, how="outer", indicator=True)

    for column in value_columns:
        merged[f"{column}_match"] = (
            merged.get(f"{left_label}_{column}", pd.Series(dtype=str)).fillna("")
            == merged.get(f"{right_label}_{column}", pd.Series(dtype=str)).fillna("")
        ) & (merged["_merge"] == "both")

    merged["segmentation_match"] = merged["stem_match"] & merged["suffix_match"]
    shared = merged[merged["_merge"] == "both"].copy()
    differences = shared[~shared["segmentation_match"]].copy()
    if include_unshared:
        unshared = merged[merged["_merge"] != "both"].copy()
        differences = pd.concat([differences, unshared], ignore_index=True)

    differences = differences.sort_values(["lexeme", "cell"]).reset_index(drop=True)
    summary = {
        "left_rows": int(len(left)),
        "right_rows": int(len(right)),
        "shared_rows": int(len(shared)),
        "left_only_rows": int((merged["_merge"] == "left_only").sum()),
        "right_only_rows": int((merged["_merge"] == "right_only").sum()),
        "segmentation_difference_rows": int(len(shared) - shared["segmentation_match"].sum()),
        "segmentation_agreement_rate": (
            float(shared["segmentation_match"].mean()) if len(shared) else 0.0
        ),
        "stem_agreement_rate": float(shared["stem_match"].mean()) if len(shared) else 0.0,
        "suffix_agreement_rate": float(shared["suffix_match"].mean()) if len(shared) else 0.0,
        "surface_agreement_rate": (
            float(shared["surface_form_match"].mean()) if len(shared) else 0.0
        ),
    }
    return summary, differences


def sample_segmentation_differences_by_signature(
    differences: pd.DataFrame,
    signature_table: pd.DataFrame,
    *,
    examples_per_signature: int,
    seed: int | None = None,
    lexeme_column: str = "lexeme",
) -> pd.DataFrame:
    """Sample differing lexemes uniformly within each source signature."""
    required = {lexeme_column, "signature"}
    missing = sorted(required.difference(signature_table.columns))
    if missing:
        listed = ", ".join(missing)
        raise KeyError(f"Signature table missing required columns: {listed}")
    if lexeme_column not in differences.columns:
        raise KeyError(f"Differences table missing required column: {lexeme_column}")

    if differences.empty or examples_per_signature <= 0:
        return differences.head(0).copy()

    signatures = signature_table[[lexeme_column, "signature"]].copy()
    signatures["selected_signature"] = signatures["signature"].map(
        lambda value: "-".join(str(part) for part in parse_signature(value))
    )
    signatures = signatures[signatures["selected_signature"] != ""].drop_duplicates(
        subset=[lexeme_column],
    )
    signature_counts = (
        signatures.groupby("selected_signature")
        .size()
        .reset_index(name="source_signature_mass")
        .sort_values(["source_signature_mass", "selected_signature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    signature_counts["source_signature_rank"] = signature_counts.index + 1

    lexeme_signatures = signatures.merge(
        signature_counts,
        on="selected_signature",
        how="left",
    )
    differing_lexemes = differences[[lexeme_column]].drop_duplicates()
    candidates = differing_lexemes.merge(lexeme_signatures, on=lexeme_column, how="inner")
    if candidates.empty:
        return differences.head(0).copy()

    selected_frames = []
    for idx, (_, group) in enumerate(
        candidates.sort_values(
            ["source_signature_rank", "selected_signature", lexeme_column],
        ).groupby("selected_signature", sort=False)
    ):
        n = min(int(examples_per_signature), len(group))
        random_state = None if seed is None else seed + idx
        selected_frames.append(group.sample(n=n, random_state=random_state))
    selected = pd.concat(selected_frames, ignore_index=True)
    selected["selected_lexeme_sample_order"] = (
        selected.sort_values(["source_signature_rank", lexeme_column])
        .groupby("selected_signature")
        .cumcount()
        + 1
    )

    annotated = differences.merge(
        selected[
            [
                lexeme_column,
                "selected_signature",
                "source_signature_mass",
                "source_signature_rank",
                "selected_lexeme_sample_order",
            ]
        ],
        on=lexeme_column,
        how="inner",
    )
    return annotated.sort_values(
        [
            "source_signature_rank",
            "selected_signature",
            "selected_lexeme_sample_order",
            lexeme_column,
            "cell",
        ],
    ).reset_index(drop=True)


def _jensen_shannon_divergence(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 and right.size == 0:
        return 0.0
    midpoint = 0.5 * (left + right)

    def _kl(p: np.ndarray, q: np.ndarray) -> float:
        mask = (p > 0) & (q > 0)
        if not np.any(mask):
            return 0.0
        return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))

    return 0.5 * _kl(left, midpoint) + 0.5 * _kl(right, midpoint)


def compare_signature_tables(
    left_table: pd.DataFrame,
    right_table: pd.DataFrame,
    *,
    left_label: str = "left",
    right_label: str = "right",
    lexeme_column: str = "lexeme",
    signature_column: str = "signature",
    num_stems_column: str = "num_stems",
    topk: int = 10,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare two signature tables at lexeme and distribution levels."""
    required = {lexeme_column, signature_column}
    for name, table in ((left_label, left_table), (right_label, right_table)):
        missing = sorted(required.difference(table.columns))
        if missing:
            listed = ", ".join(missing)
            raise KeyError(f"{name} table missing required columns: {listed}")

    left_columns = [
        column
        for column in (lexeme_column, signature_column, num_stems_column)
        if column in left_table.columns
    ]
    left = (
        left_table[left_columns]
        .rename(
            columns={
                signature_column: f"{left_label}_signature",
                num_stems_column: f"{left_label}_num_stems",
            }
        )
        .copy()
    )
    right_columns = [
        column
        for column in (lexeme_column, signature_column, num_stems_column)
        if column in right_table.columns
    ]
    right = (
        right_table[right_columns]
        .rename(
            columns={
                signature_column: f"{right_label}_signature",
                num_stems_column: f"{right_label}_num_stems",
            }
        )
        .copy()
    )

    merged = left.merge(right, on=lexeme_column, how="outer", indicator=True)
    merged["signature_match"] = (
        merged.get(f"{left_label}_signature", pd.Series(dtype=str)).fillna("")
        == merged.get(f"{right_label}_signature", pd.Series(dtype=str)).fillna("")
    ) & (merged["_merge"] == "both")
    if f"{left_label}_num_stems" in merged.columns and f"{right_label}_num_stems" in merged.columns:
        merged["num_stems_match"] = (
            merged[f"{left_label}_num_stems"].fillna("")
            == merged[f"{right_label}_num_stems"].fillna("")
        ) & (merged["_merge"] == "both")
    else:
        merged["num_stems_match"] = False

    shared = merged[merged["_merge"] == "both"].copy()
    left_only = merged[merged["_merge"] == "left_only"].copy()
    right_only = merged[merged["_merge"] == "right_only"].copy()

    pair_counts = (
        shared.groupby(
            [f"{left_label}_signature", f"{right_label}_signature"],
            dropna=False,
        )
        .size()
        .reset_index(name="mass")
        .sort_values(
            ["mass", f"{left_label}_signature", f"{right_label}_signature"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )
    pair_counts["probability_shared"] = (
        pair_counts["mass"] / max(len(shared), 1)
    )
    pair_counts["signature_match"] = (
        pair_counts[f"{left_label}_signature"] == pair_counts[f"{right_label}_signature"]
    )

    left_dist = signature_distribution(
        parse_signature(value) for value in left_table[signature_column].tolist()
    ).rename(
        columns={
            "mass": f"{left_label}_mass",
            "probability": f"{left_label}_probability",
        }
    )
    right_dist = signature_distribution(
        parse_signature(value) for value in right_table[signature_column].tolist()
    ).rename(
        columns={
            "mass": f"{right_label}_mass",
            "probability": f"{right_label}_probability",
        }
    )
    distribution = (
        left_dist[["signature", f"{left_label}_mass", f"{left_label}_probability"]]
        .merge(
            right_dist[["signature", f"{right_label}_mass", f"{right_label}_probability"]],
            on="signature",
            how="outer",
        )
        .fillna(0.0)
    )
    distribution["probability_min"] = np.minimum(
        distribution[f"{left_label}_probability"],
        distribution[f"{right_label}_probability"],
    )
    distribution["probability_abs_diff"] = np.abs(
        distribution[f"{left_label}_probability"] - distribution[f"{right_label}_probability"]
    )
    distribution = distribution.sort_values(
        [
            "probability_abs_diff",
            f"{left_label}_probability",
            f"{right_label}_probability",
            "signature",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    left_probs = distribution[f"{left_label}_probability"].to_numpy(dtype=float)
    right_probs = distribution[f"{right_label}_probability"].to_numpy(dtype=float)
    overlap_mass = float(np.minimum(left_probs, right_probs).sum())
    total_variation = 0.5 * float(np.abs(left_probs - right_probs).sum())
    js_divergence = _jensen_shannon_divergence(left_probs, right_probs)

    left_top = left_dist.head(1)
    right_top = right_dist.head(1)
    mismatch_pairs = pair_counts[~pair_counts["signature_match"]].head(max(topk, 0))

    summary = {
        "left_label": left_label,
        "right_label": right_label,
        "left_lexemes": int(len(left)),
        "right_lexemes": int(len(right)),
        "shared_lexemes": int(len(shared)),
        "left_only_lexemes": int(len(left_only)),
        "right_only_lexemes": int(len(right_only)),
        "signature_agreement_count": int(shared["signature_match"].sum()),
        "signature_agreement_rate": float(shared["signature_match"].mean()) if len(shared) else 0.0,
        "num_stems_agreement_rate": float(shared["num_stems_match"].mean()) if len(shared) else 0.0,
        "left_signature_types": int(len(left_dist)),
        "right_signature_types": int(len(right_dist)),
        "shared_signature_types": int(
            (
                (distribution[f"{left_label}_probability"] > 0)
                & (distribution[f"{right_label}_probability"] > 0)
            ).sum()
        ),
        "distribution_overlap_mass": overlap_mass,
        "total_variation_distance": total_variation,
        "jensen_shannon_divergence": js_divergence,
        "left_top1_signature": str(left_top.iloc[0]["signature"]) if not left_top.empty else "",
        "left_top1_mass": (
            float(left_top.iloc[0][f"{left_label}_probability"])
            if not left_top.empty
            else 0.0
        ),
        "right_top1_signature": str(right_top.iloc[0]["signature"]) if not right_top.empty else "",
        "right_top1_mass": (
            float(right_top.iloc[0][f"{right_label}_probability"])
            if not right_top.empty
            else 0.0
        ),
        "top_mismatch_pairs": mismatch_pairs.to_dict(orient="records"),
    }
    return summary, merged, pair_counts, distribution
