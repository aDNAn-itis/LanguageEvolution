"""Plotting utilities for stem signature analysis (IPA-focused)."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Rectangle

from .common import configure_logging
from .stats import load_signatures_table, signature_distribution


def _configure_logging(verbose: bool) -> None:
    configure_logging(verbose)


def _coerce_signature_lists(df: pd.DataFrame) -> pd.DataFrame:
    # ``load_signatures_table`` already handles list coercion, but ensure types.
    coerced = df.copy()
    coerced["signature"] = coerced["signature"].apply(lambda sig: [int(x) for x in sig])
    return coerced


def _signature_distribution(df: pd.DataFrame, weights: Optional[str] = None) -> pd.DataFrame:
    """Aggregate signature counts/mass while keeping a representative lemma."""

    df_local = df.copy()
    df_local["signature_tuple"] = df_local["signature"].apply(lambda sig: tuple(int(x) for x in sig))

    weight_values: Optional[Sequence[float]] = None
    if weights:
        if weights not in df_local.columns:
            logging.warning("Weight column '%s' not found; using uniform weights", weights)
        else:
            weight_values = df_local[weights].astype(float).to_numpy()

    dist = signature_distribution(df_local["signature_tuple"].tolist(), weight_values)
    dist["signature_tuple"] = dist["signature"].apply(
        lambda key: tuple(int(piece) for piece in key.split("-")) if key else tuple()
    )

    if "lemma" in df_local.columns:
        representatives = (
            df_local.groupby("signature_tuple", as_index=False)["lemma"].first().rename(columns={"lemma": "representative"})
        )
        dist = dist.merge(representatives, on="signature_tuple", how="left")
    else:
        dist["representative"] = None

    dist["signature"] = dist["signature_tuple"].apply(list)
    dist["signature_label"] = dist["signature_tuple"].apply(lambda sig: "-".join(str(i) for i in sig))
    dist = dist.sort_values("mass", ascending=False).reset_index(drop=True)
    total_mass = dist["mass"].sum()
    dist["probability"] = dist["mass"] / total_mass if total_mass else 0.0
    return dist


def _plot_signature_frequency(
    dist_df: pd.DataFrame,
    out_path: Path,
    top_n: int,
    fmt: str,
    dpi: int,
    label_style: str = "text",
    label_box_size_pt: int = 6,
    representation: str = "ipa",
) -> None:
    top = dist_df.head(top_n)
    if top.empty:
        logging.warning("No signatures available for frequency plot")
        return
    # Helper palette for integer -> color mapping
    def _int_color(i: int) -> str:
        palette = {
            0: "#ffffff",  # white
            1: "#f4cccc",  # light red
            2: "#cfe2f3",  # light blue
            3: "#d9ead3",  # light green
            4: "#fff2cc",  # light yellow
            5: "#ead1dc",  # light purple/pink
            6: "#d0e0e3",  # light teal/grey
            7: "#fce5cd",  # light orange
            8: "#d9d2e9",  # lavender
            9: "#cfe7e3",  # mint
        }
        return palette.get(int(i), "#e0e0e0")

    def _signature_boxes_da(signature: List[int], box_size: int, spacing: int) -> DrawingArea:
        # Height in points for vertical stack
        n = len(signature)
        height = n * box_size + max(0, n - 1) * spacing
        width = box_size
        da = DrawingArea(width, height, clip=False)
        y = height - box_size
        for val in signature:
            rect = Rectangle((0, y), box_size, box_size, facecolor=_int_color(val), edgecolor="black", linewidth=0.8)
            da.add_artist(rect)
            y -= (box_size + spacing)
        return da

    if label_style == "boxes":
        # Numeric x positions for bars so we can render custom tick labels as box stacks
        x = np.arange(len(top))
        fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(top)), 4))
        masses = top["mass"].to_numpy(dtype=float)
        ax.bar(x, masses, color="#2c7fb8")
        # Reserve a small bottom margin within the axes for box labels (in data units)
        max_mass = float(np.max(masses)) if masses.size else 1.0
        y_pad = 0.05 * max_mass if max_mass > 0 else 0.5
        ax.set_ylim(-y_pad, max_mass * 1.05)
        ax.set_xlim(-0.5, len(top) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["" for _ in x])

        # Draw vertical stacks of small boxes centered at each tick
        # Contiguous stacking (no vertical spacing)
        spacing_pt = 0
        for idx, (_, row) in enumerate(top.iterrows()):
            sig_list: List[int] = list(row["signature"])  # already ints
            da = _signature_boxes_da(sig_list, label_box_size_pt, spacing_pt)
            ab = AnnotationBbox(
                da,
                (x[idx], -0.5 * y_pad),
                xycoords=("data", "data"),
                box_alignment=(0.5, 1.0),
                frameon=False,
                pad=0.0,
                annotation_clip=False,
            )
            ax.add_artist(ab)

        ax.set_xlabel("Signature")
        ax.set_ylabel("Mass")
        ax.set_title(f"Top {len(top)} Signatures [{representation}]")
        fig.tight_layout()
        _save_figure(fig, out_path / f"signature_frequencies.{fmt}", dpi)
        return

    # Fallback: original textual labels
    labels: List[str] = []
    for _, row in top.iterrows():
        rep = row.get("representative")
        if isinstance(rep, str) and rep:
            labels.append(f"{row['signature_label']}\n({rep})")
        else:
            labels.append(row["signature_label"])
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(top)), 4))
    ax.bar(labels, top["mass"], color="#2c7fb8")
    ax.set_xlabel("Signature (representative lemma)")
    ax.set_ylabel("Mass")
    ax.set_title(f"Top {len(top)} Signatures [{representation}]")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    _save_figure(fig, out_path / f"signature_frequencies.{fmt}", dpi)


def _plot_cumulative_topk(
    dist_df: pd.DataFrame,
    out_path: Path,
    max_k: int,
    fmt: str,
    dpi: int,
    representation: str = "ipa",
) -> None:
    probabilities = dist_df["probability"].to_numpy(dtype=float)
    probs_sorted = np.sort(probabilities)[::-1]
    k_values = np.arange(1, min(max_k, len(probs_sorted)) + 1)
    if k_values.size == 0:
        logging.warning("No signatures available for cumulative plot")
        return
    cumsum = np.cumsum(probs_sorted[: k_values.size])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_values, cumsum, marker="o", color="#f03b20")
    ax.set_xlabel("Top-K")
    ax.set_ylabel("Cumulative Mass")
    ax.set_title(f"Cumulative Mass of Top Signatures [{representation}]")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    fig.tight_layout()
    _save_figure(fig, out_path / f"cumulative_topk.{fmt}", dpi)


"""Minimal plotting for signatures: frequency bar and cumulative top-K."""


def _save_figure(fig, path: Path, dpi: int) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved figure to %s", path)


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate plots for stem signature analysis")
    parser.add_argument("--sigs", required=True, type=Path, help="Signature table (CSV/Parquet)")
    parser.add_argument("--outdir", required=True, type=Path, help="Directory for figure outputs")
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png", help="Figure format")
    parser.add_argument("--top-n", type=int, default=15, help="Number of signatures in the frequency bar chart")
    parser.add_argument("--max-k", type=int, default=50, help="Maximum K for cumulative plot")
    parser.add_argument("--weight-column", type=str, default=None, help="Optional weight column to reuse")
    parser.add_argument("--dpi", type=int, default=150, help="Figure DPI for raster outputs")
    parser.add_argument("--signature-label-style", choices=("text", "boxes"), default="text", help="Label style for signature frequency plot")
    parser.add_argument("--label-box-size", type=int, default=6, help="Box size in points for 'boxes' label style")
    parser.add_argument("--stems-column", type=str, default="stems_ipa", help="Column containing stem sequences")
    parser.add_argument(
        "--representation",
        choices=("ipa", "ipa-nostress", "orth"),
        default="ipa",
        help="Surface representation for labelling outputs",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    logging.info("Loading data tables")
    df = load_signatures_table(args.sigs, stems_column=args.stems_column)
    df = _coerce_signature_lists(df)

    outdir = args.outdir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    dist_df = _signature_distribution(df, args.weight_column)
    if dist_df.empty:
        logging.warning("Distribution is empty; skipping plots")
        return

    _plot_signature_frequency(
        dist_df,
        outdir,
        args.top_n,
        args.format,
        args.dpi,
        label_style=args.signature_label_style,
        label_box_size_pt=int(getattr(args, "label_box_size", 6)),
        representation=args.representation,
    )
    _plot_cumulative_topk(dist_df, outdir, args.max_k, args.format, args.dpi, representation=args.representation)


if __name__ == "__main__":  # pragma: no cover
    main()
