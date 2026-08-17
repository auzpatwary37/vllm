# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn

from vllm.model_executor.layers.quantization import sym_int4


def test_disabled_esimd_int4_does_not_retain_source_layout(monkeypatch):
    monkeypatch.setattr(sym_int4, "disable_esimd_int4", lambda: True)
    layer = nn.Module()
    qweight = torch.zeros((4, 8), dtype=torch.int32)
    scale = torch.zeros((4, 2), dtype=torch.float16)

    sym_int4._register_linear_int4_layouts(layer, qweight, scale)

    assert not hasattr(layer, "weight_esimd")
    assert not hasattr(layer, "scale_esimd")
    assert layer.qweight.shape == (8, 4)
    assert layer.scales.shape == (2, 4)
    assert layer.qweight.untyped_storage().data_ptr() == (
        qweight.untyped_storage().data_ptr()
    )
    assert layer.scales.untyped_storage().data_ptr() != (
        scale.untyped_storage().data_ptr()
    )


def test_enabled_esimd_int4_retains_source_layout(monkeypatch):
    monkeypatch.setattr(sym_int4, "disable_esimd_int4", lambda: False)
    layer = nn.Module()
    qweight = torch.zeros((4, 8), dtype=torch.int32)
    scale = torch.zeros((4, 2), dtype=torch.float16)

    sym_int4._register_linear_int4_layouts(layer, qweight, scale)

    assert layer.weight_esimd.untyped_storage().data_ptr() == (
        qweight.untyped_storage().data_ptr()
    )
    assert layer.scale_esimd.untyped_storage().data_ptr() == (
        scale.untyped_storage().data_ptr()
    )
    assert layer.qweight.untyped_storage().data_ptr() == (
        qweight.untyped_storage().data_ptr()
    )
    assert layer.scales.untyped_storage().data_ptr() != (
        scale.untyped_storage().data_ptr()
    )
