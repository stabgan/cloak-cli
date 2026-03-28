"""Unit tests for fixture generators."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

from tests.fixtures.audio import generate_test_audio
from tests.fixtures.image import generate_test_image
from tests.fixtures.tabular import generate_test_csv
from tests.fixtures.text import generate_test_document
from tests.fixtures.video import generate_test_video


class TestGenerateTestImage:
    """Tests for generate_test_image."""

    def test_creates_valid_png(self, tmp_path: Path) -> None:
        out = generate_test_image(tmp_path / "img.png")
        assert out.exists()
        assert out.suffix == ".png"

    def test_correct_dimensions(self, tmp_path: Path) -> None:
        out = generate_test_image(tmp_path / "img.png", width=256, height=256)
        img = Image.open(out)
        assert img.size == (256, 256)

    def test_custom_dimensions(self, tmp_path: Path) -> None:
        out = generate_test_image(tmp_path / "img.png", width=128, height=64)
        img = Image.open(out)
        assert img.size == (128, 64)

    def test_rgb_mode(self, tmp_path: Path) -> None:
        out = generate_test_image(tmp_path / "img.png")
        img = Image.open(out)
        assert img.mode == "RGB"


class TestGenerateTestAudio:
    """Tests for generate_test_audio."""

    def test_creates_valid_wav(self, tmp_path: Path) -> None:
        out = generate_test_audio(tmp_path / "audio.wav")
        assert out.exists()
        assert out.suffix == ".wav"

    def test_correct_duration(self, tmp_path: Path) -> None:
        out = generate_test_audio(tmp_path / "audio.wav", duration=3.0, sample_rate=16000)
        info = sf.info(str(out))
        assert abs(info.duration - 3.0) < 0.01

    def test_correct_sample_rate(self, tmp_path: Path) -> None:
        out = generate_test_audio(tmp_path / "audio.wav", sample_rate=16000)
        info = sf.info(str(out))
        assert info.samplerate == 16000

    def test_deterministic_output(self, tmp_path: Path) -> None:
        a = generate_test_audio(tmp_path / "a.wav")
        b = generate_test_audio(tmp_path / "b.wav")
        data_a, _ = sf.read(str(a))
        data_b, _ = sf.read(str(b))
        np.testing.assert_array_equal(data_a, data_b)


class TestGenerateTestDocument:
    """Tests for generate_test_document."""

    def test_returns_string(self) -> None:
        doc = generate_test_document()
        assert isinstance(doc, str)

    def test_minimum_word_count(self) -> None:
        doc = generate_test_document()
        word_count = len(doc.split())
        assert word_count >= 200

    def test_has_markdown_headers(self) -> None:
        doc = generate_test_document()
        lines = doc.splitlines()
        header_lines = [l for l in lines if l.startswith("#")]
        assert len(header_lines) >= 2


class TestGenerateTestCsv:
    """Tests for generate_test_csv."""

    def test_creates_csv(self, tmp_path: Path) -> None:
        out = generate_test_csv(tmp_path / "data.csv")
        assert out.exists()
        assert out.suffix == ".csv"

    def test_correct_row_count(self, tmp_path: Path) -> None:
        out = generate_test_csv(tmp_path / "data.csv", n_rows=500)
        df = pd.read_csv(out)
        assert len(df) == 500

    def test_expected_columns(self, tmp_path: Path) -> None:
        out = generate_test_csv(tmp_path / "data.csv")
        df = pd.read_csv(out)
        expected = {
            "feature_1", "feature_2", "feature_3", "feature_4", "feature_5",
            "category_1", "category_2", "target",
        }
        assert set(df.columns) == expected

    def test_target_is_binary(self, tmp_path: Path) -> None:
        out = generate_test_csv(tmp_path / "data.csv")
        df = pd.read_csv(out)
        assert set(df["target"].unique()).issubset({0, 1})

    def test_deterministic_output(self, tmp_path: Path) -> None:
        a = generate_test_csv(tmp_path / "a.csv", seed=42)
        b = generate_test_csv(tmp_path / "b.csv", seed=42)
        df_a = pd.read_csv(a)
        df_b = pd.read_csv(b)
        pd.testing.assert_frame_equal(df_a, df_b)


class TestGenerateTestVideo:
    """Tests for generate_test_video."""

    def test_creates_valid_mp4(self, tmp_path: Path) -> None:
        out = generate_test_video(tmp_path / "vid.mp4")
        assert out.exists()
        assert out.suffix == ".mp4"

    def test_approximate_frame_count(self, tmp_path: Path) -> None:
        out = generate_test_video(tmp_path / "vid.mp4", duration=2.0, fps=30)
        cap = cv2.VideoCapture(str(out))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert abs(n_frames - 60) <= 2  # allow small tolerance

    def test_frame_dimensions(self, tmp_path: Path) -> None:
        out = generate_test_video(tmp_path / "vid.mp4")
        cap = cv2.VideoCapture(str(out))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert (w, h) == (256, 256)
