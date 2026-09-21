import pytest

torch = pytest.importorskip("torch")

from gowho.utils.device import resolve_device  # noqa: E402


def test_auto_resolves_without_cuda(monkeypatch):
    """The regression that made `cnn-eval` unrunnable on a CPU-only box."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_auto_prefers_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"


def test_explicit_device_is_passed_through():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("cuda:1") == torch.device("cuda:1")
