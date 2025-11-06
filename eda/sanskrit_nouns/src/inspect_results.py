import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


def _to_signature_label(signature_cell: str) -> str:
    sig_list = json.loads(signature_cell)
    return "-".join(str(int(i)) for i in sig_list)


def _normalize_include_signature(arg: Optional[str]) -> Optional[str]:
    if not arg:
        return None
    s = arg.strip()
    if s.startswith("[") and s.endswith("]"):
        lst = json.loads(s)
        return "-".join(str(int(i)) for i in lst)
    return s


def analyze_breakdown(
    sigs_csv: Path,
    top_n: int = 5,
    include_signature_label: Optional[str] = None,
) -> Mapping[str, object]:
    sigs_csv = Path(sigs_csv).expanduser().resolve()

    total_by_sig: Dict[str, int] = defaultdict(int)
    decl_by_sig: Dict[Tuple[str, str], int] = defaultdict(int)

    with sigs_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            signature_label = _to_signature_label(row["signature"]) if "signature" in row else None
            decl_class = row.get("decl_class", "")
            if not signature_label:
                continue
            total_by_sig[signature_label] += 1
            decl_by_sig[(signature_label, decl_class)] += 1

    # Top-N signatures by mass
    top_labels = [lbl for lbl, _ in sorted(total_by_sig.items(), key=lambda kv: kv[1], reverse=True)[: top_n]]
    if include_signature_label and include_signature_label not in top_labels and include_signature_label in total_by_sig:
        top_labels.append(include_signature_label)

    breakdown: List[Mapping[str, object]] = []
    for lbl in top_labels:
        total = total_by_sig.get(lbl, 0)
        parts: List[Mapping[str, object]] = []
        # Collect all decl_classes seen for this signature
        items = [(dc, cnt) for (sig, dc), cnt in decl_by_sig.items() if sig == lbl]
        items.sort(key=lambda kv: kv[1], reverse=True)
        for dc, cnt in items:
            prop = (cnt / total) if total else 0.0
            parts.append({"decl_class": dc, "count": cnt, "proportion": prop})
        breakdown.append({
            "signature_label": lbl,
            "total": total,
            "declension_breakdown": parts,
        })

    return {
        "top_n": top_n,
        "results": breakdown,
    }


def _build_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Top-N signature declension breakdown from signatures_san2.csv")
    p.add_argument("--in", dest="sigs", default="results/tables/san2/signatures_san2.csv", help="Path to signatures_san2.csv")
    p.add_argument("--out", dest="out", default="results/tables/san2/top_signature_declensions.json", help="Output JSON path")
    p.add_argument("--top_n", type=int, default=5, help="How many top signatures to include")
    p.add_argument(
        "--include_signature",
        dest="include_signature",
        default=None,
        help="Optionally include a specific signature (either as JSON list or hyphen-joined label)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_args().parse_args(argv)
    include_lbl = _normalize_include_signature(args.include_signature)
    summary = analyze_breakdown(Path(args.sigs), top_n=args.top_n, include_signature_label=include_lbl)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print a concise view to stdout
    for item in summary["results"]:
        lbl = item["signature_label"]
        total = item["total"]
        parts = ", ".join(f"{p['decl_class']}={p['count']} ({p['proportion']:.2f})" for p in item["declension_breakdown"][:5])
        print(f"{lbl} | total={total} | {parts}")


if __name__ == "__main__":
    main()


