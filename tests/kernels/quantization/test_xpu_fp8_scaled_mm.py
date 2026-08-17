# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.kernels.linear.scaled_mm import xpu as xpu_scaled_mm

pytestmark = pytest.mark.cpu_test


class _Layer:
    def __init__(self, n: int, k: int) -> None:
        self.weight = torch.empty(n, k, dtype=torch.float8_e4m3fn)
        self.weight_scale = torch.ones(1, dtype=torch.float32)


def test_esimd_gemm_is_enabled_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_ESIMD_FP8_PER_TENSOR_GEMM", raising=False)
    importlib.reload(xpu_scaled_mm)
    assert xpu_scaled_mm._ENABLE_ESIMD_FP8_PER_TENSOR_GEMM

    monkeypatch.setenv("ENABLE_ESIMD_FP8_PER_TENSOR_GEMM", "0")
    importlib.reload(xpu_scaled_mm)
    assert not xpu_scaled_mm._ENABLE_ESIMD_FP8_PER_TENSOR_GEMM

    monkeypatch.delenv("ENABLE_ESIMD_FP8_PER_TENSOR_GEMM")
    importlib.reload(xpu_scaled_mm)


@pytest.fixture
def mocked_fp8_ops(monkeypatch):
    esimd = Mock(side_effect=lambda inputs, weight, scale, output: output)
    native = Mock(
        side_effect=lambda inputs, weight, scale, bias: torch.empty(
            inputs.shape[0], weight.shape[1], dtype=torch.float16
        )
    )
    monkeypatch.setattr(xpu_scaled_mm, "ESIMD_AVAILABLE", True)
    monkeypatch.setattr(xpu_scaled_mm, "disable_esimd_gemm", lambda: False)
    monkeypatch.setattr(xpu_scaled_mm, "esimd_gemm_fp8_pert", esimd)
    monkeypatch.setattr(torch.ops._xpu_C, "fp8_gemm_w8a16", native)
    return esimd, native


def test_esimd_gemm_can_be_disabled(monkeypatch, mocked_fp8_ops):
    esimd, native = mocked_fp8_ops
    monkeypatch.setattr(
        xpu_scaled_mm,
        "_ENABLE_ESIMD_FP8_PER_TENSOR_GEMM",
        False,
    )
    layer = _Layer(n=256, k=128)
    inputs = torch.empty(64, 128, dtype=torch.float16)

    xpu_scaled_mm.XPUFP8ScaledMMLinearKernel.apply_weights(None, layer, inputs)

    esimd.assert_not_called()
    native.assert_called_once()


def test_esimd_gemm_can_be_enabled_for_small_m(monkeypatch, mocked_fp8_ops):
    esimd, native = mocked_fp8_ops
    monkeypatch.setattr(
        xpu_scaled_mm,
        "_ENABLE_ESIMD_FP8_PER_TENSOR_GEMM",
        True,
    )
    layer = _Layer(n=256, k=128)
    inputs = torch.empty(64, 128, dtype=torch.float16)

    xpu_scaled_mm.XPUFP8ScaledMMLinearKernel.apply_weights(None, layer, inputs)

    esimd.assert_called_once()
    native.assert_not_called()


@pytest.mark.parametrize("m", [65, 96, 128])
def test_esimd_gemm_never_handles_large_m(monkeypatch, mocked_fp8_ops, m):
    esimd, native = mocked_fp8_ops
    monkeypatch.setattr(
        xpu_scaled_mm,
        "_ENABLE_ESIMD_FP8_PER_TENSOR_GEMM",
        True,
    )
    layer = _Layer(n=256, k=128)
    inputs = torch.empty(m, 128, dtype=torch.float16)

    xpu_scaled_mm.XPUFP8ScaledMMLinearKernel.apply_weights(None, layer, inputs)

    esimd.assert_not_called()
    native.assert_called_once()
