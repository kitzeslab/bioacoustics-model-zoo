"""Tests of Nighthawk that need neither tensorflow nor a network connection"""

import sys
from unittest.mock import MagicMock

import pytest

from bioacoustics_model_zoo import nighthawk


@pytest.mark.parametrize("redownload_existing", [True, False])
def test_download_arguments(monkeypatch, tmp_path, redownload_existing):
    """version, cache_dir and redownload_existing apply to weights and class lists"""
    weights_calls, file_calls = [], []

    def fake_subfolder(*args, **kwargs):
        weights_calls.append(kwargs)
        return tmp_path

    def fake_file(url, **kwargs):
        file_calls.append((url, kwargs))
        path = tmp_path / url.split("/")[-1]
        path.write_text("a\nb\n")
        return path

    monkeypatch.setitem(sys.modules, "tensorflow", MagicMock())
    monkeypatch.setattr(nighthawk, "download_cached_subfolder", fake_subfolder)
    monkeypatch.setattr(nighthawk, "download_cached_file", fake_file)

    nighthawk.Nighthawk(
        version="v9.9.9",
        cache_dir=tmp_path,
        redownload_existing=redownload_existing,
    )

    assert len(weights_calls) == 1
    assert weights_calls[0]["ref"] == "v9.9.9"
    assert len(file_calls) == 5  # 4 class lists and the species-to-group table
    assert all("/refs/tags/v9.9.9/" in url for url, _ in file_calls)
    for kwargs in weights_calls + [kwargs for _, kwargs in file_calls]:
        assert kwargs["model_version"] == "v9.9.9"
        assert kwargs["cache_dir"] == tmp_path
        assert kwargs["redownload_existing"] == redownload_existing
