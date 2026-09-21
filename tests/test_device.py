"""Tests for device selection.

MPS was previously excluded from ``auto`` because one reading of a tiny model
showed it slower. Re-measured on the models this project actually uses it is
faster on all three - 8.2x on the default detector - and bit-identical. These
tests pin the preference order so the exclusion cannot creep back silently.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from kicklab_lab.detectors._torchvision import resolve_device  # noqa: E402


@pytest.fixture
def devices(monkeypatch):
    """Pretend a machine has whichever accelerators the test asks for."""

    def configure(*, cuda: bool, mps: bool) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    return configure


class TestAuto:
    def test_cuda_wins_when_present(self, devices) -> None:
        devices(cuda=True, mps=False)
        assert resolve_device("auto").type == "cuda"

    def test_mps_is_used_when_there_is_no_cuda(self, devices) -> None:
        """8.2x on the default detector, and identical results."""
        devices(cuda=False, mps=True)
        assert resolve_device("auto").type == "mps"

    def test_cpu_is_the_last_resort(self, devices) -> None:
        devices(cuda=False, mps=False)
        assert resolve_device("auto").type == "cpu"

    def test_cuda_is_preferred_over_mps(self, devices) -> None:
        devices(cuda=True, mps=True)
        assert resolve_device("auto").type == "cuda"


class TestExplicit:
    def test_an_explicit_device_is_honoured(self, devices) -> None:
        devices(cuda=False, mps=True)
        assert resolve_device("cpu").type == "cpu"

    def test_cuda_falls_back_when_unavailable(self, devices) -> None:
        devices(cuda=False, mps=False)
        assert resolve_device("cuda").type == "cpu"

    def test_mps_falls_back_when_unavailable(self, devices) -> None:
        devices(cuda=False, mps=False)
        assert resolve_device("mps").type == "cpu"

    def test_case_and_padding_are_tolerated(self, devices) -> None:
        devices(cuda=False, mps=False)
        assert resolve_device("  AUTO ").type == "cpu"
