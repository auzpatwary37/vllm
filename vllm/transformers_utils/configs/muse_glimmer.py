# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Vendored MuseGlimmerConfig for vLLM registration.
# Copied verbatim from day0_model/hf/configuration_muse_glimmer.py (container transformers=5.8.0
# does not recognise model_type="muse_glimmer"), then trimmed unused fields left as-is.
from __future__ import annotations

import math

from transformers import PretrainedConfig


class MuseGlimmerConfig(PretrainedConfig):
    model_type = "muse_glimmer"

    def __init__(
        self,
        hidden_size: int = 6656,
        num_hidden_layers: int = 52,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        intermediate_size: int = 19968,
        vocab_size: int = 202048,
        rms_norm_eps: float = 1e-5,
        post_norm_eps: float = 1e-8,
        rope_theta: float = 500_000.0,
        max_position_embeddings: int = 16384,
        use_qk_norm: bool = True,
        qk_scale_factor: float = 43.7840518911,
        use_attn_output_gate: bool = True,
        output_multiplier: float = 0.19611613513818404,
        output_soft_cap_temp: float | None = 20.0,
        normalize_tok_embeddings: bool = True,
        sliding_window: int = 2048,
        sliding_window_pattern: list[int] | None = None,
        every_n_layers_nope: int = 4,
        no_rope_layers: list[int] | None = None,
        layer_types: list[str] | None = None,
        # Vision (kept for config-load parity; we do NOT build vision in vLLM v1)
        vision_latent_dim: int = 1536,
        vision_output_dim: int = 6144,
        vision_layers: int = 50,
        vision_heads: int = 16,
        vision_mlp_ratio: float = 8960 / 1536,
        vision_patch_size: int = 14,
        vision_patch_temporal: int = 2,
        vision_downsample_factor: int = 2,
        vision_sparse_attention_factor: int = 4,
        vision_pos_emb_grid_h: int = 32,
        vision_pos_emb_grid_w: int = 32,
        vision_adapter_dim: int = 4096,
        patch_token_id: int = 200092,
        video_token_id: int = 200091,
        vid_start_id: int = 200082,
        vid_end_id: int = 200083,
        vid_frame_sep_id: int = 200087,
        video_num_frames: int = 96,
        video_sampling_fps: float = 2.0,
        has_vision: bool = True,
        hidden_act: str = "silu",
        tie_word_embeddings: bool = False,
        bos_token_id: int = 200000,
        eos_token_id: int = 200001,
        text_config: dict | None = None,
        vision_config: dict | None = None,
        **kwargs,
    ):
        nested_text_config = text_config if isinstance(text_config, dict) else None
        if nested_text_config is not None:
            hidden_size = int(nested_text_config.get("hidden_size", hidden_size))
            num_hidden_layers = int(
                nested_text_config.get("num_hidden_layers", num_hidden_layers)
            )
            num_attention_heads = int(
                nested_text_config.get("num_attention_heads", num_attention_heads)
            )
            num_key_value_heads = int(
                nested_text_config.get("num_key_value_heads", num_key_value_heads)
            )
            head_dim = int(nested_text_config.get("head_dim", head_dim))
            intermediate_size = int(
                nested_text_config.get("intermediate_size", intermediate_size)
            )
            vocab_size = int(nested_text_config.get("vocab_size", vocab_size))
            rms_norm_eps = float(nested_text_config.get("rms_norm_eps", rms_norm_eps))
            post_norm_eps = float(
                nested_text_config.get("post_norm_eps", post_norm_eps)
            )
            max_position_embeddings = int(
                nested_text_config.get(
                    "max_position_embeddings", max_position_embeddings
                )
            )
            hidden_act = nested_text_config.get("hidden_activation", hidden_act)
            output_multiplier = float(
                nested_text_config.get("output_multiplier", output_multiplier)
            )
            output_soft_cap_temp = nested_text_config.get(
                "final_logit_softcapping", output_soft_cap_temp
            )
            tie_word_embeddings = bool(
                nested_text_config.get("tie_word_embeddings", tie_word_embeddings)
            )
            bos_token_id = int(nested_text_config.get("bos_token_id", bos_token_id))
            eos_token_id = int(nested_text_config.get("eos_token_id", eos_token_id))
            layer_types = nested_text_config.get("layer_types", layer_types)

            rope_parameters = nested_text_config.get("rope_parameters")
            if isinstance(rope_parameters, dict):
                rope_theta = float(rope_parameters.get("rope_theta", rope_theta))
            layer_rope_theta = nested_text_config.get("layer_rope_theta")
            if isinstance(layer_rope_theta, list):
                nonzero_theta = next(
                    (float(theta) for theta in layer_rope_theta if float(theta) > 0),
                    None,
                )
                if nonzero_theta is not None:
                    rope_theta = nonzero_theta
                no_rope_layers = [
                    0 if float(theta) == 0 else 1 for theta in layer_rope_theta
                ]

            nested_qk_scale = nested_text_config.get("qk_scale_factor")
            if nested_qk_scale is not None:
                # The vLLM attention path divides this value by sqrt(head_dim).
                qk_scale_factor = float(nested_qk_scale) * math.sqrt(head_dim)

        if isinstance(vision_config, dict):
            vision_latent_dim = int(vision_config.get("hidden_size", vision_latent_dim))
            vision_layers = int(vision_config.get("num_hidden_layers", vision_layers))
            vision_heads = int(vision_config.get("num_attention_heads", vision_heads))
            vision_patch_size = int(vision_config.get("patch_size", vision_patch_size))
            vision_patch_temporal = int(
                vision_config.get("patch_temporal", vision_patch_temporal)
            )
            vision_downsample_factor = int(
                vision_config.get("merge_size", vision_downsample_factor)
            )
            vision_mlp_ratio = (
                float(vision_config.get("intermediate_size", vision_latent_dim))
                / vision_latent_dim
            )
            vision_pos_emb_grid_h = int(
                vision_config.get("pos_emb_height", vision_pos_emb_grid_h)
            )
            vision_pos_emb_grid_w = int(
                vision_config.get("pos_emb_width", vision_pos_emb_grid_w)
            )

        patch_token_id = int(kwargs.get("image_token_id", patch_token_id))
        vision_output_dim = int(kwargs.get("out_hidden_size", vision_output_dim))
        vision_adapter_dim = int(
            kwargs.get("projector_hidden_size", vision_adapter_dim)
        )

        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.post_norm_eps = post_norm_eps
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.use_qk_norm = use_qk_norm
        self.qk_scale_factor = qk_scale_factor
        self.use_attn_output_gate = use_attn_output_gate
        self.output_multiplier = output_multiplier
        self.output_soft_cap_temp = output_soft_cap_temp
        self.normalize_tok_embeddings = normalize_tok_embeddings
        self.sliding_window = sliding_window
        self.every_n_layers_nope = every_n_layers_nope
        self.hidden_act = hidden_act

        self.vision_latent_dim = vision_latent_dim
        self.vision_output_dim = vision_output_dim
        self.vision_layers = vision_layers
        self.vision_heads = vision_heads
        self.vision_mlp_ratio = vision_mlp_ratio
        self.vision_patch_size = vision_patch_size
        self.vision_patch_temporal = vision_patch_temporal
        self.vision_downsample_factor = vision_downsample_factor
        self.vision_sparse_attention_factor = vision_sparse_attention_factor
        self.vision_pos_emb_grid_h = vision_pos_emb_grid_h
        self.vision_pos_emb_grid_w = vision_pos_emb_grid_w
        self.vision_adapter_dim = vision_adapter_dim
        self.patch_token_id = patch_token_id
        self.video_token_id = video_token_id
        self.vid_start_id = vid_start_id
        self.vid_end_id = vid_end_id
        self.vid_frame_sep_id = vid_frame_sep_id
        self.video_num_frames = video_num_frames
        self.video_sampling_fps = video_sampling_fps
        self.has_vision = has_vision

        if sliding_window_pattern is None:
            sliding_window_pattern = [sliding_window, sliding_window, sliding_window, 0]
        self.sliding_window_pattern = sliding_window_pattern

        if no_rope_layers is None:
            no_rope_layers = []
            for layer_idx in range(num_hidden_layers):
                backward_idx = num_hidden_layers - layer_idx - 1
                is_nope = backward_idx % every_n_layers_nope == 0
                no_rope_layers.append(0 if is_nope else 1)
        self.no_rope_layers = no_rope_layers

        if layer_types is None:
            nope_freq = every_n_layers_nope or 1
            layer_types = []
            for layer_idx in range(num_hidden_layers):
                count_backward = layer_idx + nope_freq - num_hidden_layers % nope_freq
                cfg_val = sliding_window_pattern[
                    count_backward % len(sliding_window_pattern)
                ]
                layer_types.append(
                    "sliding_attention" if cfg_val > 0 else "full_attention"
                )
        self.layer_types = layer_types

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

        if nested_text_config is not None:
            self.text_config = PretrainedConfig(**nested_text_config)


class MuseGlimmerAssistantConfig(PretrainedConfig):
    model_type = "muse_glimmer_assistant"

    def __init__(
        self,
        vocab_size: int = 202048,
        hidden_size: int = 6656,
        intermediate_size: int = 19968,
        num_hidden_layers: int = 5,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        hidden_act: str = "silu",
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 131072,
        sliding_window: int = 2048,
        layer_types: list[str] | None = None,
        rope_parameters: dict | None = None,
        mask_token_id: int = 201818,
        target_layer_ids: list[int] | None = None,
        block_size: int = 16,
        attention_dropout: float = 0.0,
        bos_token_id: int = 200000,
        eos_token_id: int = 200001,
        pad_token_id: int = 200018,
        **kwargs,
    ):
        if layer_types is None:
            layer_types = ["sliding_attention"] * num_hidden_layers
        if rope_parameters is None:
            rope_parameters = {
                "rope_theta": 500000.0,
                "rope_type": "default",
            }
        if target_layer_ids is None:
            target_layer_ids = [1, 13, 25, 37, 49]

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.sliding_window = sliding_window
        self.layer_types = layer_types
        self.rope_parameters = rope_parameters
        self.rope_theta = float(rope_parameters["rope_theta"])
        self.rope_is_neox_style = False
        self.mask_token_id = mask_token_id
        self.target_layer_ids = target_layer_ids
        self.target_hidden_size = hidden_size
        self.block_size = block_size
        self.attention_dropout = attention_dropout
        self.dflash_config = {
            "mask_token_id": mask_token_id,
            "sliding_attention_causal": False,
            "target_layer_ids": target_layer_ids,
            "use_aux_hidden_state": True,
        }

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=False,
            **kwargs,
        )
