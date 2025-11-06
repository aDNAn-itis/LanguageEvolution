import argparse
import ast
import logging
from pathlib import Path
from typing import Optional, Sequence, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Rectangle


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def load_signatures_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(path).expanduser(), dtype=str)
    # Ensure list/array-like columns are parsed
    def _maybe_list(x: str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return x

    if "signature" in df.columns:
        df["signature"] = df["signature"].apply(_maybe_list)
    return df


def signature_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["signature_label", "mass", "probability", "representative", "signature"])  # type: ignore
    # Build a string label for grouping and keep a representative lemma and signature list per label
    labels = df["signature"].apply(lambda sig: "-".join(str(int(i)) for i in sig))
    reps = pd.Series(df["lemma"]).groupby(labels).first()
    sig_lists = df.groupby(labels)["signature"].first()
    counts = labels.value_counts().sort_values(ascending=False)
    total = counts.sum()
    dist = pd.DataFrame({"signature_label": counts.index, "mass": counts.values})
    dist["probability"] = dist["mass"] / float(total) if total else 0.0
    dist["representative"] = dist["signature_label"].map(reps.to_dict())
    # Ensure signature values are lists of ints for downstream box rendering
    def _to_int_list(sig: Optional[Sequence]) -> List[int]:
        if sig is None:
            return []
        try:
            return [int(x) for x in sig]
        except Exception:
            return []
    dist["signature"] = dist["signature_label"].map(sig_lists.to_dict()).apply(_to_int_list)
    return dist


def plot_signature_frequency(
    dist_df: pd.DataFrame,
    outdir: Path,
    top_n: int = 25,
    fmt: str = "png",
    dpi: int = 150,
    label_style: str = "boxes",
    label_box_size_pt: int = 6,
) -> Path:
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    top = dist_df.head(top_n)
    if top.empty:
        logging.warning("No signatures to plot")
        return outdir / f"signature_frequencies.{fmt}"

    # Color palette for integer boxes
    def _int_color(i: int) -> str:
        palette = {
            0: "#ffffff",
            1: "#f4cccc",
            2: "#cfe2f3",
            3: "#d9ead3",
            4: "#fff2cc",
            5: "#ead1dc",
            6: "#d0e0e3",
            7: "#fce5cd",
            8: "#d9d2e9",
            9: "#cfe7e3",
        }
        return palette.get(int(i), "#e0e0e0")

    def _signature_boxes_da(signature: List[int], box_size: int, spacing: int) -> DrawingArea:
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

    out_path = outdir / f"signature_frequencies.{fmt}"

    if label_style == "boxes":
        x = np.arange(len(top))
        fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(top)), 4))
        masses = top["mass"].to_numpy(dtype=float)
        ax.bar(x, masses, color="#2c7fb8")
        max_mass = float(np.max(masses)) if masses.size else 1.0
        y_pad = 0.05 * max_mass if max_mass > 0 else 0.5
        ax.set_ylim(-y_pad, max_mass * 1.05)
        ax.set_xlim(-0.5, len(top) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["" for _ in x])

        spacing_pt = 0
        for idx, (_, row) in enumerate(top.iterrows()):
            sig_list: List[int] = list(row.get("signature", []))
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
        ax.set_ylabel("Count")
        ax.set_title("Top signature frequencies (SAN2)")
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        logging.info("Saved signature frequency plot to: %s", out_path)
        return out_path

    # Fallback: textual labels with representative example
    labels: List[str] = []
    for _, row in top.iterrows():
        rep = row.get("representative")
        if isinstance(rep, str) and rep:
            labels.append(f"{row['signature_label']}\n({rep})")
        else:
            labels.append(row["signature_label"])
    fig, ax = plt.subplots(figsize=(max(6, min(16, 0.45 * len(top))), 6))
    ax.bar(range(len(top)), top["mass"].astype(int))
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels, rotation=65, ha="right", fontsize=8)
    ax.set_ylabel("Count")
    ax.set_title("Top signature frequencies (SAN2)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    logging.info("Saved signature frequency plot to: %s", out_path)
    return out_path


def _build_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot signature distributions (SAN2 new pipeline)")
    p.add_argument("--sigs", dest="sigs", default="results/tables/san2/signatures_san2.csv", help="Signatures CSV path")
    p.add_argument("--outdir", dest="outdir", default="results/figs/san2", help="Output directory for plots")
    p.add_argument("--top_n", type=int, default=25)
    p.add_argument("--format", dest="fmt", default="png")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--max_k", type=int, default=50)
    p.add_argument("--signature_label_style", choices=("text", "boxes"), default="boxes", help="Label style for signature frequency plot")
    p.add_argument("--label_box_size", type=int, default=6, help="Box size (pt) when using 'boxes' label style")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_args().parse_args(argv)
    _configure_logging(args.verbose)
    logging.info("Loading signatures table: %s", args.sigs)
    df = load_signatures_table(Path(args.sigs))
    dist = signature_distribution(df)
    outdir = Path(args.outdir)
    plot_signature_frequency(
        dist,
        outdir,
        top_n=args.top_n,
        fmt=args.fmt,
        dpi=args.dpi,
        label_style=getattr(args, "signature_label_style", "boxes"),
        label_box_size_pt=int(getattr(args, "label_box_size", 6)),
    )


if __name__ == "__main__":  
    main()
