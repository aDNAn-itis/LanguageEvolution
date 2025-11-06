import argparse
import ast
import logging
from pathlib import Path
from typing import Optional, Sequence, List
import pandas as pd

from .signature import run as run_signatures
from .plots import plot_signature_frequency


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def _parse_sig(x: str) -> List[int]:
        return [int(i) for i in ast.literal_eval(x)]


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="SAN2 nouns → signatures → plots (new pipeline)")
    p.add_argument("--in", dest="in_path", default="data/san2_nouns.tsv", help="SAN2 nouns TSV: lemma\tform\ttags")
    p.add_argument("--tables", dest="tables", default="results/tables/san2", help="Directory for tables")
    p.add_argument("--figs", dest="figs", default="results/figs/san2", help="Directory for plots")
    p.add_argument("--top_n", type=int, default=10)
    p.add_argument("--format", dest="fmt", default="png")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--signature_label_style", choices=("text", "boxes"), default="boxes", help="Label style for signature frequency plot")
    p.add_argument("--label_box_size", type=int, default=6, help="Box size (pt) when using 'boxes' label style")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    _configure_logging(args.verbose)

    sigs_path, dist_path, _summary_path, _records = run_signatures(Path(args.in_path), Path(args.tables), verbose=args.verbose)

    dist_df = pd.read_csv(dist_path)
    sigs_df = pd.read_csv(sigs_path, dtype=str)
    if "signature" in sigs_df.columns:
        sigs_df["signature"] = sigs_df["signature"].apply(_parse_sig)
        labels = sigs_df["signature"].apply(lambda sig: "-".join(str(int(i)) for i in sig))
        label_to_sig = sigs_df.assign(signature_label=labels).groupby("signature_label")["signature"].first().to_dict()
        dist_df["signature"] = dist_df["signature_label"].map(label_to_sig).apply(lambda s: s if isinstance(s, list) else [])
    figs_dir = Path(args.figs).expanduser().resolve()
    figs_dir.mkdir(parents=True, exist_ok=True)
    freq_path = plot_signature_frequency(
        dist_df,
        figs_dir,
        top_n=args.top_n,
        fmt=args.fmt,
        dpi=args.dpi,
        label_style=getattr(args, "signature_label_style", "boxes"),
        label_box_size_pt=int(getattr(args, "label_box_size", 6)),
    )
    logging.info("Plots saved: frequency=%s", freq_path)


if __name__ == "__main__":
    main()
