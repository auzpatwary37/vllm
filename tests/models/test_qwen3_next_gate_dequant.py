# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the fused-router FP8 gate dequantization helper.

The fused post-attention RMSNorm + MoE router GEMV path needs the router gate
as per-tensor FP8. When a checkpoint ships an already-quantized gate it must be
dequantized first, because ``scaled_fp8_quant`` dispatches on the input dtype
and has no FP8 case. These tests pin the block-scale expansion, in particular
for dimensions that are not a multiple of the block size.
"""

import pytest
import torch

from vllm.model_executor.models.qwen3_next import _dequantize_fp8_gate_weight


class _FakeGate:
    def __init__(self, weight_scale_inv=None, weight_scale=None, weight_block_size=None):
        if weight_scale_inv is not None:
            self.weight_scale_inv = weight_scale_inv
        if weight_scale is not None:
            self.weight_scale = weight_scale
        if weight_block_size is not None:
            self.weight_block_size = weight_block_size


def _fp8(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float8_e4m3fn)


@pytest.mark.parametrize("n,k", [(256, 256), (129, 129), (128, 200), (1, 1)])
def test_block_scale_expansion_matches_reference(n, k):
    """Every element must be scaled by the block that actually owns it."""
    bn = bk = 128
    torch.manual_seed(0)
    w = _fp8(torch.randn(n, k) * 4)
    scale = torch.rand((n + bn - 1) // bn, (k + bk - 1) // bk) + 0.5
    gate = _FakeGate(weight_scale_inv=scale, weight_block_size=[bn, bk])

    out = _dequantize_fp8_gate_weight(gate, w)

    wf = w.to(torch.float32)
    ref = torch.empty(n, k, dtype=torch.float32)
    for i in range(n):
        for j in range(k):
            ref[i, j] = wf[i, j] * scale[i // bn, j // bk]

    assert out.dtype == torch.float16
    assert out.shape == (n, k)
    torch.testing.assert_close(out, ref.to(torch.float16), rtol=1e-3, atol=1e-3)


def test_non_multiple_dim_is_not_split_evenly():
    """Regression: a ratio-derived block size would give 65/65 for N=129."""
    n, k, bn, bk = 129, 128, 128, 128
    w = _fp8(torch.ones(n, k))
    scale = torch.tensor([[2.0], [7.0]])
    gate = _FakeGate(weight_scale_inv=scale, weight_block_size=[bn, bk])

    out = _dequantize_fp8_gate_weight(gate, w).to(torch.float32)

    # Rows 0..127 belong to block 0, only row 128 belongs to block 1.
    assert torch.all(out[:128] == 2.0)
    assert torch.all(out[128] == 7.0)


def test_missing_block_size_fails_closed():
    gate = _FakeGate(weight_scale_inv=torch.ones(1, 1))
    with pytest.raises(RuntimeError, match="weight_block_size"):
        _dequantize_fp8_gate_weight(gate, _fp8(torch.ones(4, 4)))


def test_scale_shape_mismatch_fails_closed():
    gate = _FakeGate(weight_scale_inv=torch.ones(3, 1), weight_block_size=[128, 128])
    with pytest.raises(RuntimeError, match="does not match"):
        _dequantize_fp8_gate_weight(gate, _fp8(torch.ones(129, 128)))


def test_missing_any_scale_fails_closed():
    with pytest.raises(RuntimeError, match="neither weight_scale"):
        _dequantize_fp8_gate_weight(_FakeGate(), _fp8(torch.ones(4, 4)))


def test_per_tensor_scale():
    w = _fp8(torch.ones(8, 4))
    gate = _FakeGate(weight_scale=torch.tensor([3.0]))
    out = _dequantize_fp8_gate_weight(gate, w).to(torch.float32)
    assert torch.all(out == 3.0)


def test_per_channel_scale_broadcasts_over_rows():
    n, k = 4, 3
    w = _fp8(torch.ones(n, k))
    scale = torch.tensor([1.0, 2.0, 3.0, 4.0])
    gate = _FakeGate(weight_scale=scale)
    out = _dequantize_fp8_gate_weight(gate, w).to(torch.float32)
    torch.testing.assert_close(out, scale.reshape(-1, 1).expand(n, k).contiguous())


# ---------------------------------------------------------------------------
# LoRA guard wiring
#
# The fused post-attn RMSNorm + router GEMV path caches a snapshot of the
# *base* gate weight, so an active LoRA adapter on mlp.gate would silently not
# affect routing. _init_esimd_flags therefore takes a lora_enabled flag. Every
# DecoderLayer that calls it must pass that flag: Qwen3_5DecoderLayer bypasses
# Qwen3NextDecoderLayer.__init__ and calls the helper itself, and both models
# declare SupportsLoRA. A forgotten argument is a silent accuracy bug, not a
# crash, so pin the wiring statically.
# ---------------------------------------------------------------------------

import ast
import inspect
import textwrap


def _init_esimd_flags_signature():
    import vllm.model_executor.models.qwen3_next as qwen3_next

    return inspect.signature(qwen3_next.Qwen3NextDecoderLayer._init_esimd_flags)


def test_lora_enabled_has_no_default():
    """A default would let a caller silently skip the LoRA guard."""
    param = _init_esimd_flags_signature().parameters["lora_enabled"]
    assert param.default is inspect.Parameter.empty, (
        "lora_enabled must not have a default: callers that forget it would "
        "silently re-enable the fused router GEMV under LoRA."
    )


@pytest.mark.parametrize(
    "module_name",
    ["vllm.model_executor.models.qwen3_next", "vllm.model_executor.models.qwen3_5"],
)
def test_every_caller_passes_lora_enabled(module_name):
    import importlib

    module = importlib.import_module(module_name)
    tree = ast.parse(textwrap.dedent(inspect.getsource(module)))

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_init_esimd_flags"
    ]
    assert calls, f"no _init_esimd_flags call found in {module_name}"

    for call in calls:
        passes_lora = len(call.args) >= 2 or any(
            kw.arg == "lora_enabled" for kw in call.keywords
        )
        assert passes_lora, (
            f"{module_name}:{call.lineno} calls _init_esimd_flags without "
            "lora_enabled; the fused router GEMV would bypass gate LoRA."
        )
