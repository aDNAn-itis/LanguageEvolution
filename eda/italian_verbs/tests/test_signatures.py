"""Tests for signature computation utilities."""

import pandas as pd

from src.datasets import make_slotset
from src.signatures import StemExtractor, compute_signatures, encode_signature


def test_encode_signature_assigns_incremental_ids() -> None:
    signature = encode_signature(["stem1", "stem1", "stem2", "stem1"])
    assert signature == [0, 0, 1, 0]


def test_compute_signatures_basic_are_paradigm() -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "2"], ["SG"])
    paradigms = pd.DataFrame(
        [
            {
                "lexeme_id": "parlare",
                "lemma": "parlare",
                "slot_label": "IND.PRS.1SG",
                "slot_index": 0,
                "orth_form": "parlo",
                "ipa": "parlo",
                "conjugation": "ARE",
            },
            {
                "lexeme_id": "parlare",
                "lemma": "parlare",
                "slot_label": "IND.PRS.2SG",
                "slot_index": 1,
                "orth_form": "parli",
                "ipa": "parli",
                "conjugation": "ARE",
            },
        ]
    )

    result = compute_signatures(paradigms, slotset)
    assert len(result) == 1
    record = result.iloc[0]
    assert record["signature"] == [0, 0]
    assert record["stems_ipa"] == ["parl", "parl"]
    assert record["removed_suffixes_ipa"] == ["o", "i"]
    assert record["representation"] == "ipa"
    assert bool(record["stress_stripped"]) is False


def test_stem_extractor_detects_isc_conjugation() -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "3"], ["SG"])
    extractor = StemExtractor(slotset)
    conjugation = extractor.normalise_conjugation(
        conjugation_hint=None,
        lemma="finire",
        forms=["finisco", "finish"],
        ipa_forms=["finisko", "finire"],
    )
    assert conjugation == "IRE_ISC"


def test_stem_extractor_handles_discutere_without_false_isc() -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "2"], ["SG"])
    extractor = StemExtractor(slotset)
    conjugation = extractor.normalise_conjugation(
        conjugation_hint=None,
        lemma="discutere",
        forms=["discuto", "discuti"],
        ipa_forms=["diskuto", "diskuti"],
    )
    assert conjugation == "ERE"


def test_compute_signatures_orth_representation() -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "2"], ["SG"])
    paradigms = pd.DataFrame(
        [
            {
                "lexeme_id": "parlare",
                "lemma": "parlare",
                "slot_label": "IND.PRS.1SG",
                "slot_index": 0,
                "orth_form": "parlo",
                "ipa": pd.NA,
                "conjugation": "ARE",
            },
            {
                "lexeme_id": "parlare",
                "lemma": "parlare",
                "slot_label": "IND.PRS.2SG",
                "slot_index": 1,
                "orth_form": "parli",
                "ipa": pd.NA,
                "conjugation": "ARE",
            },
        ]
    )

    result = compute_signatures(paradigms, slotset, representation="orth")
    assert len(result) == 1
    record = result.iloc[0]
    assert record["signature"] == [0, 0]
    assert record["stems_orth"] == ["parl", "parl"]
    assert record["representation"] == "orth"
    assert bool(record["stress_stripped"]) is False


def test_compute_signatures_strip_stress_merges_allomorphs() -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "2"], ["SG"])
    paradigms = pd.DataFrame(
        [
            {
                "lexeme_id": "partire",
                "lemma": "partire",
                "slot_label": "IND.PRS.1SG",
                "slot_index": 0,
                "orth_form": "parto",
                "ipa": "ˈparto",
                "conjugation": "IRE",
            },
            {
                "lexeme_id": "partire",
                "lemma": "partire",
                "slot_label": "IND.PRS.2SG",
                "slot_index": 1,
                "orth_form": "parti",
                "ipa": "parˈti",
                "conjugation": "IRE",
            },
        ]
    )

    result = compute_signatures(paradigms, slotset, strip_stress=True)
    assert len(result) == 1
    record = result.iloc[0]
    assert record["stems_ipa"] == ["part", "part"]
    assert record["signature"] == [0, 0]
    assert bool(record["stress_stripped"]) is True


def test_compute_signatures_discutere_suffix_stripping() -> None:
    slotset = make_slotset(["IND"], ["PRS"], ["1", "2"], ["PL"])
    paradigms = pd.DataFrame(
        [
            {
                "lexeme_id": "discutere",
                "lemma": "discutere",
                "slot_label": "IND.PRS.1PL",
                "slot_index": 0,
                "orth_form": "discutiamo",
                "ipa": "diskutjamo",
                "conjugation": "ERE",
            },
            {
                "lexeme_id": "discutere",
                "lemma": "discutere",
                "slot_label": "IND.PRS.2PL",
                "slot_index": 1,
                "orth_form": "discutete",
                "ipa": "diskutete",
                "conjugation": "ERE",
            },
        ]
    )

    result = compute_signatures(paradigms, slotset)
    assert len(result) == 1
    record = result.iloc[0]
    assert record["stems_ipa"] == ["diskut", "diskut"]
    assert record["signature"] == [0, 0]
