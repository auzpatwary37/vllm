import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
    _xpu_block_moe_forward,
)
from vllm.model_executor.models.qwen3_next import (
    _require_fp16_block_moe_activations,
)


def test_modular_block_moe_bf16_has_actionable_error() -> None:
    hidden_states = torch.empty((1, 128), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="--dtype float16"):
        _xpu_block_moe_forward(
            experts=None,
            output=None,
            hidden_states=hidden_states,
            w1=None,
            w2=None,
            w1_scale=None,
            w2_scale=None,
            topk_weights=None,
            topk_ids=None,
            activation=None,
        )


def test_qwen_block_moe_bf16_has_actionable_error() -> None:
    hidden_states = torch.empty((1, 128), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="--dtype float16"):
        _require_fp16_block_moe_activations(hidden_states)
