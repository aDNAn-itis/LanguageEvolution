"""Tests for dataset utilities and builders."""

from pathlib import Path

from src.datasets import (
    SLOTSETS,
    build_unimorph_paradigms,
    make_slotset,
    _clean_phon_form,
    _normalise_orth_key,
    _parse_um_tags,
)


def test_make_slotset_preserves_canonical_order() -> None:
    slotset = make_slotset(["ind"], ["prs"], ["3", "1", "2"], ["pl", "sg"])
    labels = [spec.label for spec in slotset]
    assert labels == [
        "IND.PRS.1SG",
        "IND.PRS.2SG",
        "IND.PRS.3SG",
        "IND.PRS.1PL",
        "IND.PRS.2PL",
        "IND.PRS.3PL",
    ]


def test_clean_phon_form_normalises_stress_marker() -> None:
    assert _clean_phon_form("' par lo") == "ˈparlo"
    assert _clean_phon_form("\t' par ' li  ") == "ˈparˈli"


def test_parse_um_tags_handles_variants() -> None:
    assert _parse_um_tags("V;IND;PRS;1;SG") == ("IND", "PRS", "1", "SG")
    # Non-verbal tags should be ignored entirely
    assert _parse_um_tags("N;NOM;SG") == (None, None, None, None)


def test_build_unimorph_paradigms_requires_complete_slotset(tmp_path: Path) -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "2"], ["SG"])
    unimorph_path = tmp_path / "ita.txt"
    unimorph_path.write_text(
        """
parlare	parlo	V;IND;PRS;1;SG
parlare	parli	V;IND;PRS;2;SG
man-care	manco	V;IND;PRS;1;SG
        """.strip(),
        encoding="utf-8",
    )
    wikipron_path = tmp_path / "wiki.tsv"
    wikipron_path.write_text(
        """
parlò	parlo
parli	parli
manco	manko
        """.strip(),
        encoding="utf-8",
    )

    df = build_unimorph_paradigms(unimorph_path, slotset, wikipron_path)
    assert len(df) == 2
    assert set(df["lemma"].unique()) == {"parlare"}
    assert set(df["slot_label"].unique()) == {"IND.PRS.1SG", "IND.PRS.2SG"}
    assert (df["source"] == "UniMorph").all()


def test_build_unimorph_paradigms_handles_missing_wikipron(tmp_path: Path) -> None:
    slotset = SLOTSETS["present6_ind"][:1]
    unimorph_path = tmp_path / "ita_missing.txt"
    unimorph_path.write_text("lemma\tforma\tV;IND;PRS;1;SG\n", encoding="utf-8")
    df = build_unimorph_paradigms(unimorph_path, tuple(slotset), None)
    assert df.empty


def test_build_unimorph_paradigms_orth_mode(tmp_path: Path) -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "2"], ["SG"])
    unimorph_path = tmp_path / "ita.txt"
    unimorph_path.write_text(
        """
parlare	parlo	V;IND;PRS;1;SG
parlare	parli	V;IND;PRS;2;SG
        """.strip(),
        encoding="utf-8",
    )

    df = build_unimorph_paradigms(unimorph_path, slotset, None, use_ipa=False)
    assert len(df) == 2
    assert (df["ipa"] == df["orth_form"]).all()
    assert (df["source"] == "UniMorph-Orth").all()


def test_normalise_orth_key_strips_diacritics_and_punctuation() -> None:
    assert _normalise_orth_key("Parlò") == "parlo"
    assert _normalise_orth_key("d'accordo") == "daccordo"
