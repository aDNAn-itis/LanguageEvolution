"""Tests for shared utilities in ``src.common``."""

from pathlib import Path

import pytest

from src.common import ensure_parent, load_json_file, parse_list


def test_parse_list_all_returns_sorted() -> None:
    universe = {"leffi", "unimorph"}
    assert parse_list(["all"], universe, "dataset") == ["leffi", "unimorph"]


def test_parse_list_subset_and_casefold() -> None:
    universe = {"leffi", "unimorph"}
    assert parse_list(["LeFFI"], universe, "dataset") == ["leffi"]


def test_parse_list_invalid_value_raises() -> None:
    universe = {"leffi"}
    with pytest.raises(ValueError):
        parse_list(["invalid"], universe, "dataset")


def test_ensure_parent_creates_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.txt"
    assert not target.parent.exists()
    ensure_parent(target)
    assert target.parent.exists()


def test_load_json_file_roundtrip(tmp_path: Path) -> None:
    payload = {"foo": 1, "bar": [1, 2]}
    json_path = tmp_path / "data.json"
    json_path.write_text("{\n  \"foo\": 1,\n  \"bar\": [1, 2]\n}\n", encoding="utf-8")
    assert load_json_file(json_path) == payload
    assert load_json_file(None) is None
    with pytest.raises(FileNotFoundError):
        load_json_file(tmp_path / "missing.json")
