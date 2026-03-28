"""Effectiveness test infrastructure — fixtures, skip logic, and cost reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.effectiveness.bedrock_client import BedrockClient
from tests.fixtures.audio import generate_test_audio
from tests.fixtures.image import generate_test_image
from tests.fixtures.tabular import generate_test_csv
from tests.fixtures.text import generate_test_document
from tests.fixtures.video import generate_test_video

_CREDENTIALS_PATH = Path(__file__).resolve().parents[3] / "api_credentials.json"


# ------------------------------------------------------------------
# Session-scoped Bedrock client
# ------------------------------------------------------------------

@pytest.fixture(scope="session")
def bedrock_client() -> BedrockClient:
    """Load credentials and create a BedrockClient.

    Skips the entire session if credentials are missing or the API is
    unreachable.
    """
    if not _CREDENTIALS_PATH.exists():
        pytest.skip(f"Credentials file not found: {_CREDENTIALS_PATH}")

    try:
        data = json.loads(_CREDENTIALS_PATH.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        pytest.skip(f"Cannot read credentials: {exc}")

    try:
        client = BedrockClient.from_credentials_file(_CREDENTIALS_PATH)
    except (KeyError, ValueError) as exc:
        pytest.skip(f"Invalid credentials format: {exc}")

    # Quick connectivity check
    try:
        client.chat(
            model=data.get("models", {}).get(
                "gemma_3_27b", "google.gemma-3-27b-it"
            ),
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=4,
        )
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"API unreachable: {exc}")

    return client


# ------------------------------------------------------------------
# Per-modality asset fixtures
# ------------------------------------------------------------------

@pytest.fixture
def test_image(tmp_path: Path) -> Path:
    """Generate a deterministic test image in a temporary directory."""
    return generate_test_image(tmp_path / "test.png")


@pytest.fixture
def test_audio(tmp_path: Path) -> Path:
    """Generate a deterministic test audio file in a temporary directory."""
    return generate_test_audio(tmp_path / "test.wav")


@pytest.fixture
def test_document() -> str:
    """Return the deterministic Eiffel Tower markdown document."""
    return generate_test_document()


@pytest.fixture
def test_csv(tmp_path: Path) -> Path:
    """Generate a deterministic test CSV in a temporary directory."""
    return generate_test_csv(tmp_path / "test.csv")


@pytest.fixture
def test_video(tmp_path: Path) -> Path:
    """Generate a deterministic test video in a temporary directory."""
    return generate_test_video(tmp_path / "test.mp4")


# ------------------------------------------------------------------
# Skip effectiveness tests unless explicitly requested
# ------------------------------------------------------------------

def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip tests marked ``@pytest.mark.effectiveness`` unless the user
    explicitly selects them with ``-m effectiveness``."""
    marker_expr = config.getoption("-m", default="")
    if "effectiveness" in str(marker_expr):
        return  # user explicitly requested effectiveness tests

    skip_marker = pytest.mark.skip(
        reason="Effectiveness tests not selected — run with -m effectiveness"
    )
    for item in items:
        if "effectiveness" in item.keywords:
            item.add_marker(skip_marker)


# ------------------------------------------------------------------
# Session-scoped cost reporting
# ------------------------------------------------------------------

def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Print total estimated API cost at the end of the session."""
    # The bedrock_client fixture stores itself on the session for cost access
    client = getattr(session, "_bedrock_client", None)
    if client is not None and client.total_cost_estimate > 0:
        print(f"\n💰 Total estimated API cost: ${client.total_cost_estimate:.4f}")


@pytest.fixture(scope="session", autouse=True)
def _register_client_for_cost_report(request: pytest.FixtureRequest) -> None:
    """Stash the bedrock_client on the session object so the
    ``pytest_sessionfinish`` hook can access it for cost reporting."""
    # Only attempt if the bedrock_client fixture is actually used
    try:
        client = request.getfixturevalue("bedrock_client")
        request.session._bedrock_client = client  # type: ignore[attr-defined]
    except pytest.FixtureLookupError:
        pass
