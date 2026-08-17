# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.models import muse_glimmer as muse_glimmer_module
from vllm.model_executor.models.muse_glimmer import MuseGlimmerAttention, MuseGlimmerMLP, MuseGlimmerModel
from vllm.model_executor.models.muse_glimmer_mm import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerProcessingInfo,
    MuseGlimmerVisionEncoder,
    _apply_rotary_emb,
    _grid_size,
    _restore_patch_groups,
)
from vllm.model_executor.models.qwen3_dflash import (
    _maybe_permute_muse_glimmer_qk_weight,
)
from vllm.transformers_utils.configs.muse_glimmer import (
    MuseGlimmerAssistantConfig,
    MuseGlimmerConfig,
)


def _new_module(module_cls: type[nn.Module]) -> nn.Module:
    module = object.__new__(module_cls)
    nn.Module.__init__(module)
    return module


class _AddOneLayer(nn.Module):
    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return hidden_states + 1


class _InPlaceAddLayer(nn.Module):
    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return hidden_states.add_(10)


def test_muse_glimmer_vision_rotary_uses_neox_layout() -> None:
    x = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(1, 2, 3, 8)
    angles = torch.arange(2 * 4, dtype=torch.float32).reshape(2, 4) / 10
    freqs_cis = torch.polar(torch.ones_like(angles), angles)

    cos = angles.cos().unsqueeze(0).unsqueeze(2)
    sin = angles.sin().unsqueeze(0).unsqueeze(2)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    expected = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    assert torch.allclose(_apply_rotary_emb(x, freqs_cis), expected)


def test_muse_glimmer_vision_position_interpolation_is_row_major() -> None:
    encoder = _new_module(MuseGlimmerVisionEncoder)
    encoder.latent_dim = 1
    encoder.pos_emb_grid_h = 2
    encoder.pos_emb_grid_w = 2
    encoder.positional_embedding_vlm = nn.Parameter(
        torch.arange(4, dtype=torch.float32).reshape(4, 1)
    )

    actual = encoder._get_pos_emb(grid_h=2, grid_w=4, device=torch.device("cpu"))
    expected = torch.tensor(
        [0.0, 0.25, 0.75, 0.75, 1.5, 2.25, 2.75, 2.25]
    ).reshape(8, 1)

    assert torch.allclose(actual, expected)


def test_muse_glimmer_grid_size_matches_upstream_processor() -> None:
    assert _grid_size(100, 60, patch_size=28, max_tokens=4096) == (56, 84, 6)


def test_muse_glimmer_restores_image_and_video_patch_groups() -> None:
    temporal_patch_size = 2
    patch_size = 2
    frames = torch.arange(
        temporal_patch_size * 3 * 4 * 6, dtype=torch.float32
    ).reshape(temporal_patch_size, 3, 4, 6)
    patches = (
        frames.view(temporal_patch_size, 3, 2, patch_size, 3, patch_size)
        .permute(2, 4, 0, 1, 3, 5)
        .contiguous()
        .view(6, -1)
    )
    grid = torch.tensor([1, 2, 3])

    image = _restore_patch_groups(
        patches,
        grid,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        is_video=False,
    )
    video = _restore_patch_groups(
        patches,
        grid,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        is_video=True,
    )

    assert torch.equal(image, frames[0])
    assert torch.equal(video, frames.reshape(6, 4, 6).unsqueeze(0))


def test_muse_glimmer_processing_budget_includes_video() -> None:
    image_processor = SimpleNamespace(
        max_image_tokens=4096,
        patch_size=14,
        merge_size=2,
    )
    video_processor = SimpleNamespace(
        max_video_frame_tokens=144,
        temporal_patch_size=2,
        num_frames=96,
    )
    info = object.__new__(MuseGlimmerProcessingInfo)
    info.get_hf_processor = lambda: SimpleNamespace(
        image_processor=image_processor,
        video_processor=video_processor,
    )

    assert info.get_supported_mm_limits() == {"image": None, "video": None}
    assert info.get_image_size_with_most_features() == (1792, 1792)
    assert info.get_mm_max_tokens_per_item(8192, {"video": 1}) == {
        "image": 4096,
        "video": 6912,
    }


def test_muse_glimmer_accepts_single_image_tensor() -> None:
    model = _new_module(MuseGlimmerForConditionalGeneration)
    image = torch.zeros(3, 8, 12)

    parsed = model._parse_and_validate_image_input(
        image_pixel_values=image,
        image_feature_sizes=torch.tensor([6]),
    )

    assert parsed is not None
    assert parsed["pixel_values"].shape == (1, 3, 8, 12)
    assert parsed["feature_sizes"].tolist() == [6]


def test_muse_glimmer_single_token_aux_hidden_state_is_not_aliased() -> None:
    model = _new_module(MuseGlimmerModel)
    model.aux_hidden_state_layers = (2,)
    hidden_states = torch.arange(4, dtype=torch.float32).reshape(1, 4)

    aux_hidden_states = model._maybe_add_hidden_state(
        [], 2, hidden_states, residual=None
    )
    expected = hidden_states.clone()
    hidden_states.add_(10)

    assert torch.equal(aux_hidden_states[0], expected)


def test_muse_glimmer_forward_preserves_captured_hidden_state(monkeypatch) -> None:
    model = _new_module(MuseGlimmerModel)
    model.aux_hidden_state_layers = (1,)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = nn.ModuleList([_AddOneLayer(), _InPlaceAddLayer()])
    model.norm = nn.Identity()
    monkeypatch.setattr(
        muse_glimmer_module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    output, aux_hidden_states = model.forward(
        input_ids=None,
        positions=torch.tensor([0]),
        inputs_embeds=torch.zeros(1, 4),
    )

    assert torch.equal(output, torch.full((1, 4), 11.0))
    assert torch.equal(aux_hidden_states[0], torch.ones(1, 4))


def test_muse_glimmer_batched_aux_hidden_state_avoids_unnecessary_clone() -> None:
    model = _new_module(MuseGlimmerModel)
    model.aux_hidden_state_layers = (2,)
    hidden_states = torch.zeros(2, 4)

    aux_hidden_states = model._maybe_add_hidden_state(
        [], 2, hidden_states, residual=None
    )

    assert aux_hidden_states[0] is hidden_states


def test_muse_glimmer_permute_qk_weight_from_hf_layout() -> None:
    weight = torch.arange(8, dtype=torch.float32).reshape(8, 1)

    permuted = MuseGlimmerModel._permute_qk_weight(weight, num_heads=2)

    assert torch.equal(
        permuted[:, 0],
        torch.tensor([0, 2, 1, 3, 4, 6, 5, 7], dtype=torch.float32),
    )


def test_muse_glimmer_config_reuses_muse_glimmer_layout() -> None:
    config = MuseGlimmerConfig(
        text_config={
            "model_type": "muse_glimmer_text",
            "hidden_size": 6656,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 19968,
            "vocab_size": 202048,
            "layer_rope_theta": [500000.0, 0],
            "qk_scale_factor": 3.87,
        }
    )

    assert config.text_config.model_type == "muse_glimmer_text"
    assert config.hidden_size == 6656
    assert config.no_rope_layers == [1, 0]


def test_muse_glimmer_assistant_config_normalizes_dflash_fields() -> None:
    config = MuseGlimmerAssistantConfig()

    assert config.vocab_size == 202048
    assert config.rope_is_neox_style is False
    assert config.dflash_config == {
        "mask_token_id": 201818,
        "sliding_attention_causal": False,
        "target_layer_ids": [1, 13, 25, 37, 49],
        "use_aux_hidden_state": True,
    }


def test_muse_glimmer_assistant_permutes_hf_qk_layout() -> None:
    config = MuseGlimmerAssistantConfig()
    config.architectures = ["DFlashMuseGlimmerAssistantModel"]
    config.num_attention_heads = 2
    projection_weight = torch.arange(8, dtype=torch.float32).reshape(8, 1)

    permuted_projection = _maybe_permute_muse_glimmer_qk_weight(
        config,
        "layers.0.self_attn.q_proj.weight",
        projection_weight,
    )
    permuted_norm = _maybe_permute_muse_glimmer_qk_weight(
        config,
        "layers.0.self_attn.q_norm.weight",
        projection_weight[:, 0],
    )

    assert torch.equal(
        permuted_projection[:, 0],
        torch.tensor([0, 2, 1, 3, 4, 6, 5, 7], dtype=torch.float32),
    )
    assert torch.equal(
        permuted_norm,
        torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.float32),
    )


def test_dflash_draft_keeps_native_qk_layout() -> None:
    config = MuseGlimmerAssistantConfig()
    config.architectures = ["DFlashDraftModel"]
    weight = torch.arange(8, dtype=torch.float32)

    loaded_weight = _maybe_permute_muse_glimmer_qk_weight(
        config,
        "layers.0.self_attn.q_norm.weight",
        weight,
    )

    assert loaded_weight is weight


def test_muse_glimmer_fused_rope_positions_refresh_in_place() -> None:
    attention = _new_module(MuseGlimmerAttention)
    positions = torch.tensor([7, 8], dtype=torch.int64)

    prepared = attention._prepare_fused_rope_positions(positions)
    data_ptr = prepared.data_ptr()
    positions.add_(1)
    refreshed = attention._prepare_fused_rope_positions(positions)

    assert refreshed.data_ptr() == data_ptr
    assert refreshed.dtype == torch.int32
    assert refreshed.is_contiguous()
    assert torch.equal(refreshed, positions.to(torch.int32))


def test_muse_glimmer_fused_rope_positions_reallocate_for_new_shape() -> None:
    attention = _new_module(MuseGlimmerAttention)
    prepared = attention._prepare_fused_rope_positions(torch.tensor([7]))

    refreshed = attention._prepare_fused_rope_positions(torch.tensor([8, 9]))

    assert refreshed is not prepared
    assert torch.equal(refreshed, torch.tensor([8, 9], dtype=torch.int32))


@pytest.mark.parametrize(
    ("gate_up_dtype", "down_dtype"),
    [
        (torch.float16, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, torch.float16),
    ],
)
def test_muse_glimmer_dense_esimd_rejects_non_fp8_projection(
    gate_up_dtype: torch.dtype,
    down_dtype: torch.dtype,
) -> None:
    mlp = _new_module(MuseGlimmerMLP)
    mlp.gate_up_proj = SimpleNamespace(
        weight=torch.empty(256, 128, dtype=gate_up_dtype),
        weight_scale=torch.ones(1),
    )
    mlp.down_proj = SimpleNamespace(
        weight=torch.empty(128, 128, dtype=down_dtype),
        weight_scale=torch.ones(1),
    )

    assert not mlp._probe_dense_esimd()


def test_muse_glimmer_dense_esimd_accepts_fp8_projections(monkeypatch) -> None:
    mlp = _new_module(MuseGlimmerMLP)
    mlp._dense_max_bsz = 4
    mlp.gate_up_proj = SimpleNamespace(
        weight=torch.empty(256, 128, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(1),
    )
    mlp.down_proj = SimpleNamespace(
        weight=torch.empty(128, 128, dtype=torch.float8_e5m2),
        weight_scale=torch.ones(1),
    )
    fake_op = object()
    fake_module = SimpleNamespace(esimd_gemm_fp8_pert=fake_op)
    monkeypatch.setitem(sys.modules, "custom_esimd_kernels_vllm", fake_module)
    monkeypatch.setattr(muse_glimmer_module, "get_tensor_model_parallel_world_size", lambda: 1)

    assert mlp._probe_dense_esimd()
    assert mlp._dense_op is fake_op
    assert mlp._m_gate_up.shape == (4, 256)
    assert mlp._m_down.shape == (4, 128)
