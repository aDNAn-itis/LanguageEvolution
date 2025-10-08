"""CLI to build paradigms, compute signatures, and plot results."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Optional, Sequence, Set

from . import signatures, stats
from .common import configure_logging, ensure_parent, parse_list
from .datasets import SLOTSETS, build_leffi_paradigms, build_unimorph_paradigms, write_paradigms, make_slotset
from .plots import main as plots_main

DATASETS = {"leffi", "unimorph"}


def _append_suffix(path: Path, suffix: str) -> Path:
    """Insert ``_<suffix>`` before the file extension."""
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def _configure_logging(verbose: bool) -> None:
    configure_logging(verbose)


def _build_paradigms(dataset: str, args: argparse.Namespace) -> Path:
    if getattr(args, "moods", None) and getattr(args, "tenses", None) and getattr(args, "persons", None) and getattr(args, "numbers", None):
        slotset = make_slotset(args.moods, args.tenses, args.persons, args.numbers)
    else:
        slotset = SLOTSETS[args.slotset]
    if dataset == "leffi":
        output = Path(args.leffi_out)
        ensure_parent(output)
        df = build_leffi_paradigms(Path(args.leffi_root), slotset)
        write_paradigms(df, output)
        return output
    if dataset == "unimorph":
        orth_only = getattr(args, "unimorph_orth_only", False)
        output = Path(args.unimorph_out)
        if orth_only:
            output = _append_suffix(output, "orth")
        ensure_parent(output)
        df = build_unimorph_paradigms(
            Path(args.unimorph_path),
            slotset,
            Path(args.wikipron_path) if (args.wikipron_path and not orth_only) else None,
            use_ipa=not orth_only,
        )
        write_paradigms(df, output)
        return output
    raise ValueError(f"Unknown dataset {dataset}")


def _run_rulebased(dataset: str, paradigms: Path, args: argparse.Namespace) -> Path:
    orth_only = dataset == "unimorph" and getattr(args, "unimorph_orth_only", False)
    strip_stress = dataset == "leffi" and getattr(args, "leffi_strip_stress", False)
    tables_dir = Path(args.results_root) / "tables" / dataset
    bundle_label = _bundle_label(args)
    analysis_parts = ["rulebased"]
    if orth_only:
        analysis_parts.append("orth")
    if strip_stress:
        analysis_parts.append("nostress")
    analysis_dir = "_".join(analysis_parts)
    figs_dir = Path(args.results_root) / "figs" / dataset / analysis_dir / bundle_label
    sigs_path = tables_dir / f"signatures_{analysis_dir}.csv"
    summary_path = tables_dir / f"summary_{analysis_dir}.json"
    dist_path = tables_dir / f"signature_distribution_{analysis_dir}.csv"
    ensure_parent(sigs_path)
    sig_args = [
        "--in",
        str(paradigms),
        "--slotset",
        args.slotset,
    ]
    if getattr(args, "moods", None) and getattr(args, "tenses", None) and getattr(args, "persons", None) and getattr(args, "numbers", None):
        sig_args += ["--moods", *args.moods, "--tenses", *args.tenses, "--persons", *args.persons, "--numbers", *args.numbers]
    sig_args += [
        "--out",
        str(sigs_path),
    ]
    if orth_only:
        sig_args.append("--orthographic")
    if strip_stress:
        sig_args.append("--strip-stress")
    signatures.main(sig_args)

    stats_args = [
        "--sigs",
        str(sigs_path),
        "--out",
        str(summary_path),
        "--distribution-out",
        str(dist_path),
        "--topk",
        str(args.topk),
    ]
    if orth_only:
        stats_args += ["--stems-column", "stems_orth"]
    stats.main(stats_args)

    ensure_parent(figs_dir / "dummy")

    label_style = args.plot_signature_label_style
    if getattr(args, "plot_labels_as_boxes", False):
        label_style = "boxes"

    representation_label = "orth" if orth_only else ("ipa-nostress" if strip_stress else "ipa")

    plot_args = [
        "--sigs",
        str(sigs_path),
        "--outdir",
        str(figs_dir),
        "--format",
        args.plot_format,
        "--dpi",
        str(args.plot_dpi),
    ]
    if orth_only:
        plot_args += ["--stems-column", "stems_orth"]
    if label_style:
        plot_args += [
            "--signature-label-style",
            label_style,
        ]
    if hasattr(args, "plot_label_box_size") and args.plot_label_box_size is not None:
        plot_args += [
            "--label-box-size",
            str(args.plot_label_box_size),
        ]
    plot_args += ["--representation", representation_label]
    plots_main(plot_args)

    return summary_path



def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run signature pipeline (LeFFI, UniMorph)")
    parser.add_argument("--datasets", nargs="*", default=["all"], help="Datasets to process (leffi, unimorph, all)")
    parser.add_argument("--slotset", default="present12", choices=sorted(SLOTSETS.keys()))
    parser.add_argument("--moods", nargs="*", default=None, help="Override slotset moods (e.g., IND SBJV)")
    parser.add_argument("--tenses", nargs="*", default=None, help="Override slotset tenses (e.g., PRS)")
    parser.add_argument("--persons", nargs="*", default=None, help="Override slotset persons (e.g., 1 2 3)")
    parser.add_argument("--numbers", nargs="*", default=None, help="Override slotset numbers (e.g., SG PL)")
    parser.add_argument("--leffi-root", default="data/LeFFI", help="Path to LeFFI repository")
    parser.add_argument("--unimorph-path", default="data/unimorph/ita.txt")
    parser.add_argument("--wikipron-path", default=None)
    parser.add_argument("--leffi-out", default="data/leffi_paradigms.csv")
    parser.add_argument("--unimorph-out", default="data/unimorph_paradigms.csv")
    parser.add_argument(
        "--unimorph-orth-only",
        action="store_true",
        help="Build UniMorph paradigms without WikiPron (orthography-only analysis)",
    )
    parser.add_argument(
        "--leffi-strip-stress",
        action="store_true",
        help="Strip primary stress markers when computing LeFFI signatures",
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--plot-format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--plot-dpi", type=int, default=150)
    parser.add_argument(
        "--plot-signature-label-style",
        choices=("text", "boxes"),
        default="text",
        help="Label style for signature frequency plot",
    )
    parser.add_argument(
        "--plot-label-box-size",
        type=int,
        default=6,
        help="Box size in points for 'boxes' label style",
    )
    parser.add_argument(
        "--plot-labels-as-boxes",
        action="store_true",
        help="Render signature frequency labels as stacked boxes (equivalent to --plot-signature-label-style boxes)",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        datasets = parse_list(args.datasets, DATASETS, "dataset")
        # Only rule-based method is supported in the simplified pipeline
    except ValueError as exc:
        parser.error(str(exc))
        return

    paradigms_paths: Dict[str, Path] = {}
    for dataset in datasets:
        paradigms_paths[dataset] = _build_paradigms(dataset, args)

    for dataset in datasets:
        paradigms = paradigms_paths.get(dataset)
        if paradigms is None:
            logging.warning("No paradigms path registered for %s; skipping", dataset)
            continue
        _run_rulebased(dataset, paradigms, args)


def _bundle_label(args: argparse.Namespace) -> str:
    if getattr(args, "moods", None) and getattr(args, "tenses", None) and getattr(args, "persons", None) and getattr(args, "numbers", None):
        moods = "+".join(sorted({m.strip().upper() for m in args.moods}))
        tenses = "+".join(sorted({t.strip().upper() for t in args.tenses}))
        # Preserve 1,2,3 order if present
        persons_set = sorted({p.strip() for p in args.persons}, key=lambda x: ("123".find(x) if x in "123" else 99, x))
        persons = "".join(persons_set)
        numbers = "".join(sorted({n.strip().upper() for n in args.numbers}))
        return f"{moods}-{tenses}-{persons}-{numbers}"
    return args.slotset


if __name__ == "__main__":  # pragma: no cover
    main()
