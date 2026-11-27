import pytest

from dryads.core.config import Settings


def test_env_prefix_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYADS_LOG_LEVEL", "DEBUG")
    assert Settings().log_level == "DEBUG"


def test_empty_api_token_means_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYADS_API_TOKEN", "")
    assert Settings().api_token is None


def test_api_token_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYADS_API_TOKEN", "secret")
    assert Settings().api_token == "secret"
