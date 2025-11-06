"""
Generate a small Sanskrit noun dataset TSV from the markdown tables in
`sanskrit_nouns.md`.

Output format (no header):
    lemma\tform\tN;CASE;NUMBER;GENDER

GENDER in {MASC,FEM,NEUT}; CASE in {NOM,VOC,ACC,INS,DAT,ABL,GEN,LOC}; NUMBER in {SG,DU,PL}.
"""
from pathlib import Path
import re
from typing import Iterator, List, Tuple


CASE_MAP = {
    "Nom.": ["NOM"],
    "Voc.": ["VOC"],
    "Acc.": ["ACC"],
    "Instr.": ["INS"],
    "Dat.": ["DAT"],
    "Abl.": ["ABL"],
    "Gen.": ["GEN"],
    "Loc.": ["LOC"],
}

NUM_COLS: List[Tuple[str, int]] = [("SG", 1), ("DU", 2), ("PL", 3)]


def _clean_cell(s: str) -> str:
    s = s.strip()
    if s.startswith("**") and s.endswith("**"):
        s = s[2:-2]
    # collapse multiple spaces
    s = re.sub(r"\s+", " ", s)
    return s


def _normalize_lemma(raw: str) -> str:
    s = raw.strip()
    # remove zero-widths
    s = s.replace("\u200d", "").replace("\u200c", "")
    # split alternatives like "रयि- / रै-" and take the first
    if "/" in s:
        s = s.split("/")[0].strip()
    # strip trailing hyphen/dash variants
    s = re.sub(r"[\-\u2010\u2011\u2012\u2013\u2014\u2212]+$", "", s).strip()
    return s


def _iter_tables(lines: List[str]) -> Iterator[Tuple[str, str, List[List[str]]]]:
    """Yield (lemma, gender, rows) for each table.

    - lemma: Devanagari lemma (stem, without trailing hyphen)
    - gender: one of MASC/FEM/NEUT
    - rows: list of [case_label, sg, du, pl]
    """
    # Capture full bold content; normalize lemma later (handles alternants and trailing hyphens)
    heading_re = re.compile(r"^###\s+.*?\*\*(.+?)\*\*\s*\((m\.|f\.|n\.)\)")
    i = 0
    while i < len(lines):
        m = heading_re.match(lines[i])
        if not m:
            i += 1
            continue
        lemma = _normalize_lemma(m.group(1))
        g_raw = m.group(2)
        gender = {"m.": "MASC", "f.": "FEM", "n.": "NEU"}.get(g_raw, "")

        # Scan forward to header row of table
        i += 1
        while i < len(lines) and "| Case" not in lines[i]:
            i += 1
        if i >= len(lines):
            break
        # Skip header and separator
        i += 2

        rows: List[List[str]] = []
        while i < len(lines):
            line = lines[i]
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.split("|")]
            # cells: ['', ' Case ', ' Singular ', ' Dual ', ' Plural ', '']
            if len(cells) < 5:
                i += 1
                continue
            case_label = _clean_cell(cells[1])
            sg = _clean_cell(cells[2])
            du = _clean_cell(cells[3])
            pl = _clean_cell(cells[4])
            rows.append([case_label, sg, du, pl])
            i += 1

        yield lemma, gender, rows


def _expand_rows_to_triples(lemma: str, gender: str, rows: List[List[str]]) -> Iterator[Tuple[str, str, str, str]]:
    for case_label, sg, du, pl in rows:
        cases = CASE_MAP.get(case_label)
        if cases is None and case_label.endswith("."):
            # tolerate odd punctuation variants by removing zero-width / non-breaking dashes, etc.
            key = case_label.replace("\u200d", "").replace("\u200c", "")
            cases = CASE_MAP.get(key)
        if not cases:
            cases = []
            # fall back: try splitting on '/'
            for tok in case_label.split("/"):
                tok = tok.strip()
                if tok:
                    tok += "." if not tok.endswith(".") else ""
                    cases.extend(CASE_MAP.get(tok, []))
        if not cases:
            continue
        cols = [sg, du, pl]
        for (num, idx) in NUM_COLS:
            form = cols[idx - 1]
            if not form:
                continue
            for case in cases:
                tag = f"N;{case};{num};{gender}"
                yield lemma, form, tag, gender


def generate_from_markdown(md_path: Path, out_tsv: Path) -> None:
    md_path = Path(md_path)
    out_tsv = Path(out_tsv)
    lines = md_path.read_text(encoding="utf-8").splitlines()

    triples: List[Tuple[str, str, str]] = []
    for lemma, gender, rows in _iter_tables(lines):
        for lem, form, tag, _g in _expand_rows_to_triples(lemma, gender, rows):
            triples.append((lem, form, tag))

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8") as f:
        for lem, form, tag in triples:
            f.write(f"{lem}\t{form}\t{tag}\n")


if __name__ == "__main__":
    root = Path("eda/sanskrit_nouns")
    md = root / "sanskrit_nouns.md"
    out = root / "data" / "sanskrit_nouns_test.tsv"
    generate_from_markdown(md, out)
