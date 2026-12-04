from unittest.mock import patch

import pytest

from vaak.runtime import source_revision


def test_container_revision_is_explicit_and_missing_git_is_not_invented(monkeypatch):
    monkeypatch.setenv("VAAK_BENCHMARK_COMMIT", "a" * 40)
    assert source_revision() == "a" * 40
    monkeypatch.delenv("VAAK_BENCHMARK_COMMIT")
    with patch("vaak.runtime.subprocess.check_output", side_effect=FileNotFoundError):
        assert source_revision() is None


def test_malformed_caller_revision_is_rejected(monkeypatch):
    monkeypatch.setenv("VAAK_BENCHMARK_COMMIT", "not-a-git-revision")
    with pytest.raises(ValueError, match="Invalid benchmark source revision"):
        source_revision()
