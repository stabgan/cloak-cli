"""Unit tests for cloak.io — file discovery, text/tabular I/O, and atomic write."""

from pathlib import Path

import pandas as pd
import pytest

from cloak.exceptions import UnsupportedFormatError
from cloak.io import (
    atomic_write,
    discover_files,
    load_tabular,
    load_text,
    save_tabular,
    save_text,
)


# ---------------------------------------------------------------------------
# discover_files
# ---------------------------------------------------------------------------


class TestDiscoverFilesSingleFile:
    """discover_files with a single file path."""

    def test_returns_single_text_file(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("hello")
        result = discover_files(f, "text")
        assert result == [f.resolve()]

    def test_returns_single_csv_file(self, tmp_path: Path):
        f = tmp_path / "data.csv"
        f.write_text("a,b\n1,2")
        result = discover_files(f, "tabular")
        assert result == [f.resolve()]

    def test_returns_single_audio_file(self, tmp_path: Path):
        f = tmp_path / "song.wav"
        f.write_bytes(b"\x00")
        result = discover_files(f, "audio")
        assert result == [f.resolve()]


class TestDiscoverFilesDirectory:
    """discover_files with a directory containing multiple files."""

    def test_finds_all_text_files(self, tmp_path: Path):
        (tmp_path / "a.md").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        (tmp_path / "c.py").write_text("c")  # should be ignored
        result = discover_files(tmp_path, "text")
        names = {p.name for p in result}
        assert names == {"a.md", "b.txt"}

    def test_finds_all_tabular_files(self, tmp_path: Path):
        (tmp_path / "data.csv").write_text("a\n1")
        (tmp_path / "data.tsv").write_text("a\n1")
        (tmp_path / "other.txt").write_text("x")
        result = discover_files(tmp_path, "tabular")
        names = {p.name for p in result}
        assert names == {"data.csv", "data.tsv"}

    def test_empty_directory_returns_empty(self, tmp_path: Path):
        result = discover_files(tmp_path, "audio")
        assert result == []


class TestDiscoverFilesUnsupported:
    """discover_files raises UnsupportedFormatError for wrong extension."""

    def test_wrong_extension_for_text(self, tmp_path: Path):
        f = tmp_path / "data.csv"
        f.write_text("a,b")
        with pytest.raises(UnsupportedFormatError, match="Unsupported extension"):
            discover_files(f, "text")

    def test_wrong_extension_for_audio(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("hello")
        with pytest.raises(UnsupportedFormatError, match="Supported formats"):
            discover_files(f, "audio")


class TestDiscoverFilesPathTraversal:
    """discover_files rejects paths with '..' traversal."""

    def test_dotdot_in_path_raises(self, tmp_path: Path):
        evil = tmp_path / "sub" / ".." / "escape.txt"
        with pytest.raises(ValueError, match="Path traversal"):
            discover_files(evil, "text")


# ---------------------------------------------------------------------------
# Text I/O round-trip
# ---------------------------------------------------------------------------


class TestTextIO:
    def test_round_trip(self, tmp_path: Path):
        content = "Hello, world!\nLine two with émojis 🎉"
        f = tmp_path / "test.txt"
        save_text(content, f)
        assert load_text(f) == content

    def test_utf8_encoding(self, tmp_path: Path):
        content = "日本語テスト — Ñoño"
        f = tmp_path / "unicode.md"
        save_text(content, f)
        assert load_text(f) == content


# ---------------------------------------------------------------------------
# Tabular I/O round-trip
# ---------------------------------------------------------------------------


class TestTabularCSV:
    def test_csv_round_trip(self, tmp_path: Path):
        df = pd.DataFrame({"name": ["Alice", "Bob"], "age": [30, 25]})
        f = tmp_path / "data.csv"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)

    def test_tsv_round_trip(self, tmp_path: Path):
        df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        f = tmp_path / "data.tsv"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)


class TestTabularParquet:
    def test_parquet_round_trip(self, tmp_path: Path):
        pytest.importorskip("pyarrow")
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        f = tmp_path / "data.parquet"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)


class TestTabularJSON:
    def test_json_round_trip(self, tmp_path: Path):
        df = pd.DataFrame({"col": [10, 20], "label": ["a", "b"]})
        f = tmp_path / "data.json"
        save_tabular(df, f)
        loaded = load_tabular(f)
        pd.testing.assert_frame_equal(loaded, df)


# ---------------------------------------------------------------------------
# Atomic write
# ---------------------------------------------------------------------------


class TestAtomicWrite:
    def test_creates_file(self, tmp_path: Path):
        target = tmp_path / "output.txt"
        atomic_write(lambda p: p.write_text("atomic content"), target)
        assert target.read_text() == "atomic content"

    def test_overwrites_existing(self, tmp_path: Path):
        target = tmp_path / "output.txt"
        target.write_text("old")
        atomic_write(lambda p: p.write_text("new"), target)
        assert target.read_text() == "new"

    def test_no_partial_write_on_failure(self, tmp_path: Path):
        target = tmp_path / "output.txt"
        target.write_text("original")

        def failing_writer(p: Path):
            p.write_text("partial")
            raise RuntimeError("simulated crash")

        with pytest.raises(RuntimeError, match="simulated crash"):
            atomic_write(failing_writer, target)

        # Original file should be untouched
        assert target.read_text() == "original"
