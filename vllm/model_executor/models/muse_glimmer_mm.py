# SPDX-License-Identifier: Apache-2.0
# MuseGlimmer multimodal (image and video) support for vLLM XPU.
#
# Refactored to align with the gemma4_mm.py / mllama4.py multimodal patterns:
#   * `init_vllm_registered_model` + `_mark_language_model` / `_mark_tower_model`
#     so vLLM can correctly scope LoRA, quantization skip, mm-encoder-only mode
#     and TP sharding to the right sub-modules.
#   * `WeightsMapper` + `AutoWeightsLoader` — no more hand-rolled prefix
#     matching / `.data.copy_()`. Weights that need fp8 quantisation, kv scale
#     remapping, TP sharding, pp_missing skipping all go through the standard
#     path.
#   * `MuseGlimmerImagePixelInputs(TensorSchema)` with dynamic H/W for the pixel_values
#     tensor list — makes MM budget profiling honest.
#   * `embed_multimodal` returns one tensor per input image (aligned with
#     mm_items) so multi-image prompts work with `_merge_multimodal_embeddings`.
#   * `get_mm_mapping` for LoRA / debug reports.
#   * Vision tower is created inside `_mark_tower_model(vllm_config, "image")`
#     and cast to the model_config dtype — no accidental fp8 quantisation of
#     vision Linears, and no bf16↔fp16 upcasts at runtime.
#
# Ports of the reference vision tower (day0_model/hf/modeling_muse_glimmer.py) are
# left unchanged from the first version — they stay in the model dtype
# because they're small (~1.6 GB) and replicated on every rank.

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_pil_image
from transformers import BatchFeature
from transformers.video_utils import VideoMetadata

from vllm.config import VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import (
    ImageSize,
    MultiModalDataItems,
    MultiModalDataParser,
    VideoEmbeddingItems,
    VideoProcessorItems,
)
from vllm.multimodal.processing import BaseDummyInputsBuilder
from vllm.multimodal.processing.processor import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from .interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsMultiModal,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)

logger = init_logger(__name__)


# --------------------------------------------------------------------------- #
# Input schema                                                                #
# --------------------------------------------------------------------------- #


class MuseGlimmerImagePixelInputs(TensorSchema):
    """Batched variable-resolution image inputs."""

    type: Literal["image_pixels"] = "image_pixels"
    pixel_values: Annotated[
        list[torch.Tensor] | torch.Tensor,
        TensorShape("bn", 3, "h", "w", dynamic_dims={"h", "w"}),
    ]
    feature_sizes: Annotated[torch.Tensor, TensorShape("bn")]


class MuseGlimmerVideoPixelInputs(TensorSchema):
    """Batched variable-length, variable-resolution video inputs."""

    type: Literal["video_pixels"] = "video_pixels"
    pixel_values: Annotated[
        list[torch.Tensor] | torch.Tensor,
        TensorShape(
            "bn",
            "ng",
            "c",
            "h",
            "w",
            dynamic_dims={"ng", "h", "w"},
        ),
    ]
    feature_sizes: Annotated[torch.Tensor, TensorShape("bn")]


# --------------------------------------------------------------------------- #
# Vision tower — direct port of day0_model/hf/modeling_muse_glimmer.py                #
# --------------------------------------------------------------------------- #


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    x = x.float()
    cos = freqs_cis.real.unsqueeze(0).unsqueeze(2)
    sin = freqs_cis.imag.unsqueeze(0).unsqueeze(2)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(
        orig_dtype
    )


class MuseGlimmerVisionAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(dim, n_heads * head_dim, bias=True)
        self.v_proj = nn.Linear(dim, n_heads * head_dim, bias=True)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=True)

    def forward(self, x, slen, freqs_cis=None, attn_bias=None):
        bs_slen, d = x.shape
        bs = bs_slen // slen
        xq = self.q_proj(x).view(bs, slen, self.n_heads, self.head_dim)
        xk = self.k_proj(x).view(bs, slen, self.n_heads, self.head_dim)
        xv = self.v_proj(x).view(bs, slen, self.n_heads, self.head_dim)
        if freqs_cis is not None:
            xq = _apply_rotary_emb(xq, freqs_cis)
            xk = _apply_rotary_emb(xk, freqs_cis)
        out = F.scaled_dot_product_attention(
            xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2),
            attn_mask=attn_bias,
        )
        out = out.transpose(1, 2).contiguous().view(bs_slen, -1)
        return self.o_proj(out)


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden_dim, bias=True)
        self.c_proj = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class MuseGlimmerVisionBlock(nn.Module):
    def __init__(self, dim, n_heads, head_dim, mlp_hidden):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = MuseGlimmerVisionAttention(dim, n_heads, head_dim)
        self.ln_2 = nn.LayerNorm(dim)
        self.mlp = MuseGlimmerVisionMLP(dim, mlp_hidden)

    def forward(self, x, slen, freqs_cis=None, attn_bias=None):
        bs, s, d = x.shape
        flat = x.view(bs * s, d)
        h = self.ln_1(flat)
        h = self.attn(h, slen=s, freqs_cis=freqs_cis, attn_bias=attn_bias)
        flat = flat + h
        h = self.ln_2(flat)
        h = self.mlp(h)
        flat = flat + h
        return flat.view(bs, s, d)


class MuseGlimmerVisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        latent_dim = config.vision_latent_dim
        n_heads = config.vision_heads
        head_dim = latent_dim // n_heads
        mlp_hidden = int(config.vision_mlp_ratio * latent_dim)
        patch_dim = config.vision_patch_temporal * 3 * config.vision_patch_size**2
        self.latent_dim = latent_dim
        self.patch_size = config.vision_patch_size
        self.patch_temporal = config.vision_patch_temporal
        self.downsample_factor = config.vision_downsample_factor
        self.sparse_attention_factor = config.vision_sparse_attention_factor
        self.pos_emb_grid_h = config.vision_pos_emb_grid_h
        self.pos_emb_grid_w = config.vision_pos_emb_grid_w
        self.head_dim = head_dim

        self.conv1_linear = nn.Linear(patch_dim, latent_dim, bias=False)
        self.positional_embedding_vlm = nn.Parameter(
            torch.zeros(
                config.vision_pos_emb_grid_h * config.vision_pos_emb_grid_w,
                latent_dim,
            )
        )
        self.ln_pre = nn.LayerNorm(latent_dim)
        self.transformer = nn.ModuleList(
            [
                MuseGlimmerVisionBlock(latent_dim, n_heads, head_dim, mlp_hidden)
                for _ in range(config.vision_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(latent_dim)

    def _make_2d_rope(self, grid_h, grid_w, device):
        half_dim = self.head_dim // 2
        quarter = half_dim // 2
        theta = 10000.0
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, half_dim, 2, dtype=torch.float32, device=device)[
                :quarter
            ] / half_dim)
        )
        idx_h = torch.arange(1, grid_h + 1, dtype=torch.float32, device=device)
        idx_w = torch.arange(1, grid_w + 1, dtype=torch.float32, device=device)
        idx_ij_h = idx_h.unsqueeze(1).expand(-1, grid_w).reshape(-1)
        idx_ij_w = idx_w.unsqueeze(0).expand(grid_h, -1).reshape(-1)
        freq_h = torch.outer(idx_ij_h, inv_freq)
        freq_w = torch.outer(idx_ij_w, inv_freq)
        freq = torch.cat([freq_w, freq_h], dim=-1)
        return torch.view_as_complex(
            torch.stack([torch.cos(freq), torch.sin(freq)], dim=-1)
        )

    def _get_pos_emb(self, grid_h, grid_w, device):
        h_grid = (
            torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5
        ) * (self.pos_emb_grid_h / grid_h) - 0.5
        w_grid = (
            torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5
        ) * (self.pos_emb_grid_w / grid_w) - 0.5
        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_floor_valid = (h_floor >= 0) & (h_floor < self.pos_emb_grid_h)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil < self.pos_emb_grid_h)
        w_floor_valid = (w_floor >= 0) & (w_floor < self.pos_emb_grid_w)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil < self.pos_emb_grid_w)
        h_floor = h_floor.clamp(0, self.pos_emb_grid_h - 1)
        h_ceil = h_ceil.clamp(0, self.pos_emb_grid_h - 1)
        w_floor = w_floor.clamp(0, self.pos_emb_grid_w - 1)
        w_ceil = w_ceil.clamp(0, self.pos_emb_grid_w - 1)

        h_floor_offset = h_floor * self.pos_emb_grid_w
        h_ceil_offset = h_ceil * self.pos_emb_grid_w
        indices = torch.stack(
            [
                (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
                (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
            ]
        )
        weights = torch.stack(
            [
                (
                    (1 - h_frac)[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_floor_valid[:, None] & w_floor_valid[None, :])
                ).flatten(),
                (
                    (1 - h_frac)[:, None]
                    * w_frac[None, :]
                    * (h_floor_valid[:, None] & w_ceil_valid[None, :])
                ).flatten(),
                (
                    h_frac[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_ceil_valid[:, None] & w_floor_valid[None, :])
                ).flatten(),
                (
                    h_frac[:, None]
                    * w_frac[None, :]
                    * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
                ).flatten(),
            ]
        )
        return (self.positional_embedding_vlm[indices] * weights[..., None]).sum(0)

    def _pixel_shuffle_downsample(self, x, grid_h, grid_w):
        f = self.downsample_factor
        n_out = (grid_h // f) * (grid_w // f)
        device = x.device
        ds_perm = torch.arange(grid_h * grid_w, device=device)
        ds_perm = ds_perm.view(grid_h // f, f, grid_w // f, f)
        ds_perm = ds_perm.permute(0, 2, 1, 3).reshape(-1)
        x_flat = x.squeeze(0)
        ds_x = x_flat[ds_perm]
        d = x_flat.shape[-1]
        ds_x = (
            ds_x.view(n_out, f * f, d)
            .permute(0, 2, 1)
            .contiguous()
            .view(n_out, d * f * f)
        )
        return ds_x.unsqueeze(0)

    def _get_sparse_perm_and_mask(self, grid_h, grid_w, device):
        gh, gw = self.pos_emb_grid_h, self.pos_emb_grid_w
        pad_h = math.ceil(grid_h / gh) * gh
        pad_w = math.ceil(grid_w / gw) * gw
        idx = torch.arange(grid_h * grid_w, device=device).view(grid_h, grid_w)
        idx = F.pad(idx, (0, pad_w - grid_w, 0, pad_h - grid_h), value=-1).flatten()
        idx = idx.view(pad_h // gh, gh, pad_w // gw, gw)
        idx = idx.permute(0, 2, 1, 3).reshape(-1)
        sp_perm = idx[idx != -1]
        valid = (idx != -1).view(-1, gh * gw)
        sp_slens = valid.sum(dim=1).tolist()
        return sp_perm, sp_slens

    def _make_block_diag_mask(self, slens, device):
        total = sum(slens)
        mask = torch.zeros(total, total, dtype=torch.bool, device=device)
        offset = 0
        for s in slens:
            mask[offset : offset + s, offset : offset + s] = True
            offset += s
        return mask

    def encode_one(self, img: torch.Tensor) -> torch.Tensor:
        """Encode a single image and return [n_downsampled_tokens, vision_output_dim]."""
        device = self.conv1_linear.weight.device
        dtype = self.conv1_linear.weight.dtype
        ps = self.patch_size
        sf = self.sparse_attention_factor

        img = img.to(device=device, dtype=dtype)
        if img.ndim == 3:
            img = img.unsqueeze(0)
        _, c, h, w = img.shape
        grid_h, grid_w = h // ps, w // ps
        n_tokens = grid_h * grid_w
        if c == 3:
            patches = img.unfold(2, ps, ps).unfold(3, ps, ps)
            patches = patches.contiguous().view(1, c, grid_h, grid_w, ps, ps)
            patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
            patches = patches.unsqueeze(3).expand(
                -1, -1, -1, self.patch_temporal, -1, -1, -1
            )
        else:
            frame_patches = []
            for t in range(self.patch_temporal):
                frame = img[:, t * 3 : (t + 1) * 3]
                fp = frame.unfold(2, ps, ps).unfold(3, ps, ps)
                fp = fp.contiguous().view(1, 3, grid_h, grid_w, ps, ps)
                fp = fp.permute(0, 2, 3, 1, 4, 5).contiguous()
                frame_patches.append(fp)
            patches = torch.stack(frame_patches, dim=3)
        patches = patches.reshape(1, n_tokens, -1)

        x = self.conv1_linear(patches)
        pos_emb = self._get_pos_emb(grid_h, grid_w, device)
        x = x + pos_emb.unsqueeze(0).to(dtype)
        x = self.ln_pre(x.view(-1, self.latent_dim)).view(1, -1, self.latent_dim)

        freqs_cis = self._make_2d_rope(grid_h, grid_w, device)
        sp_perm = None
        sp_slens: list[int] = []
        if sf > 1:
            sp_perm, sp_slens = self._get_sparse_perm_and_mask(grid_h, grid_w, device)
            x = x[:, sp_perm]
            freqs_cis = freqs_cis[sp_perm]

        total_tokens = x.shape[1]
        sp_mask = (
            self._make_block_diag_mask(sp_slens, device) if sp_slens else None
        )
        for i, block in enumerate(self.transformer):
            is_global = (i == len(self.transformer) - 1) or ((i + 1) % sf == 0)
            if is_global or not sp_slens:
                x = block(x, slen=total_tokens, freqs_cis=freqs_cis, attn_bias=None)
            else:
                x = block(x, slen=total_tokens, freqs_cis=freqs_cis, attn_bias=sp_mask)

        if sp_perm is not None:
            inv_perm = torch.empty_like(sp_perm)
            inv_perm[sp_perm] = torch.arange(len(sp_perm), device=device)
            x = x[:, inv_perm]
        x = self.ln_post(x.view(-1, self.latent_dim)).view(
            1, -1, self.latent_dim
        )
        x = self._pixel_shuffle_downsample(x, grid_h, grid_w)
        return x.squeeze(0)  # [n_downsampled_tokens, vision_output_dim]


class MuseGlimmerVisionAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(
            config.vision_output_dim, config.vision_adapter_dim, bias=False
        )
        self.c_proj = nn.Linear(
            config.vision_adapter_dim, config.vision_adapter_dim, bias=False
        )

    def forward(self, x):
        return F.gelu(self.c_proj(F.gelu(self.c_fc(x))))


# --------------------------------------------------------------------------- #
# HF-processor bridge                                                         #
# --------------------------------------------------------------------------- #


IMAGE_TOKEN = "<|patch|>"
IMAGE_SENTINEL = "<|image|>"
VIDEO_TOKEN = "<|video|>"


def _grid_size(
    image_width: int,
    image_height: int,
    patch_size: int,
    max_tokens: int,
) -> tuple[int, int, int]:
    grid_h = image_height / patch_size
    grid_w = image_width / patch_size
    ratio = grid_w / grid_h if grid_h > 0 else 1.0
    if grid_h * grid_w > max_tokens:
        grid_h = (max_tokens / ratio) ** 0.5
        grid_w = grid_h * ratio

    candidates = {
        (math.floor(grid_h), math.floor(grid_w)),
        (math.floor(grid_h), math.ceil(grid_w)),
        (math.ceil(grid_h), math.floor(grid_w)),
        (math.ceil(grid_h), math.ceil(grid_w)),
    }
    candidates = {
        (height, width)
        for height, width in candidates
        if height >= 1 and width >= 1 and height * width <= max_tokens
    }
    if not candidates:
        candidates = {(max(1, round(grid_h)), max(1, round(grid_w)))}
    target_h, target_w = min(
        candidates,
        key=lambda size: abs(size[0] / size[1] - image_height / image_width),
    )
    return target_h * patch_size, target_w * patch_size, target_h * target_w


def _resize_with_lanczos(
    image: object,
    *,
    patch_size: int,
    downsample_factor: int,
    max_tokens: int,
) -> Image.Image:
    pil_image = (
        image if isinstance(image, Image.Image) else to_pil_image(image)
    ).convert("RGB")
    target_h, target_w, _ = _grid_size(
        pil_image.width,
        pil_image.height,
        patch_size * downsample_factor,
        max_tokens,
    )
    return pil_image.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _restore_patch_groups(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    *,
    patch_size: int,
    temporal_patch_size: int,
    is_video: bool,
) -> torch.Tensor:
    grid_t, grid_h, grid_w = (int(value) for value in grid_thw.tolist())
    patches_per_group = grid_h * grid_w
    expected_patches = grid_t * patches_per_group
    patch_dim = temporal_patch_size * 3 * patch_size**2
    if pixel_values.ndim != 2 or tuple(pixel_values.shape) != (
        expected_patches,
        patch_dim,
    ):
        raise ValueError(
            "Unexpected Muse pixel patch shape: "
            f"{tuple(pixel_values.shape)}, expected "
            f"({expected_patches}, {patch_dim})"
        )

    groups: list[torch.Tensor] = []
    for group_idx in range(grid_t):
        start = group_idx * patches_per_group
        patches = pixel_values[start : start + patches_per_group].view(
            grid_h,
            grid_w,
            temporal_patch_size,
            3,
            patch_size,
            patch_size,
        )
        if is_video:
            group = (
                patches.permute(2, 3, 0, 4, 1, 5)
                .contiguous()
                .view(
                    temporal_patch_size * 3,
                    grid_h * patch_size,
                    grid_w * patch_size,
                )
            )
        else:
            if grid_t != 1:
                raise ValueError(
                    f"MuseGlimmer image input must have grid_t=1, got {grid_t}"
                )
            group = (
                patches[:, :, 0]
                .permute(2, 0, 3, 1, 4)
                .contiguous()
                .view(3, grid_h * patch_size, grid_w * patch_size)
            )
        groups.append(group)
    return torch.stack(groups) if is_video else groups[0]


class MuseGlimmerMultiModalDataParser(MultiModalDataParser):
    """Preserve video metadata when the media loader provides it."""

    def _parse_video_data(self, data):
        if data is None:
            return None
        if self.is_embeddings(data):
            return VideoEmbeddingItems(data, self.expected_hidden_size)

        if isinstance(data, tuple) and len(data) == 2:
            data_items = [data]
        elif isinstance(data, (np.ndarray, torch.Tensor)) and data.ndim == 4:
            data_items = [data]
        elif (
            isinstance(data, Sequence)
            and data
            and isinstance(data[0], Image.Image)
        ):
            data_items = [data]
        elif isinstance(data, (np.ndarray, torch.Tensor)):
            data_items = list(data)
        else:
            data_items = list(data)

        videos = []
        metadata = []
        for item in data_items:
            video, item_metadata = self._get_video_with_metadata(item)
            videos.append(
                (video, item_metadata) if item_metadata is not None else video
            )
            metadata.append(item_metadata)
        return VideoProcessorItems(videos, metadata=metadata)


class MuseGlimmerProcessingInfo(BaseProcessingInfo):
    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(**kwargs)

    def get_data_parser(self):
        return MuseGlimmerMultiModalDataParser(
            expected_hidden_size=self._get_expected_hidden_size()
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        processor = self.get_hf_processor()
        image_processor = processor.image_processor
        video_processor = processor.video_processor
        num_frames = self.get_num_frames_with_most_features(seq_len, mm_counts)
        return {
            "image": int(image_processor.max_image_tokens),
            "video": (
                num_frames
                // int(video_processor.temporal_patch_size)
                * int(video_processor.max_video_frame_tokens)
            ),
        }

    def get_image_size_with_most_features(self) -> ImageSize:
        image_processor = self.get_hf_processor().image_processor
        grid_size = math.isqrt(int(image_processor.max_image_tokens))
        side = (
            int(image_processor.patch_size)
            * int(image_processor.merge_size)
            * grid_size
        )
        return ImageSize(width=side, height=side)

    def get_num_frames_with_most_features(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> int:
        video_processor = self.get_hf_processor().video_processor
        num_videos = max(mm_counts.get("video", 0), 1)
        groups = max(
            1,
            seq_len
            // num_videos
            // int(video_processor.max_video_frame_tokens),
        )
        temporal_patch_size = int(video_processor.temporal_patch_size)
        max_groups = max(
            1,
            int(video_processor.num_frames) // temporal_patch_size,
        )
        return min(groups, max_groups) * temporal_patch_size

class MuseGlimmerMultiModalProcessor(BaseMultiModalProcessor[MuseGlimmerProcessingInfo]):
    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        processor = self.info.get_hf_processor(**mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        image_processor = processor.image_processor
        video_processor = processor.video_processor
        images = mm_data.get("images", ())
        videos = mm_data.get("videos", ())
        if not isinstance(images, Sequence) or not isinstance(videos, Sequence):
            raise TypeError("MuseGlimmer multi-modal data must be a sequence")

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not images and not videos:
            return BatchFeature(
                data={
                    "input_ids": [prompt_ids],
                    "attention_mask": [[1] * len(prompt_ids)],
                },
                tensor_type=None,
            )

        image_sentinel_id = tokenizer.convert_tokens_to_ids(IMAGE_SENTINEL)
        video_sentinel_id = tokenizer.convert_tokens_to_ids(VIDEO_TOKEN)
        if prompt_ids.count(image_sentinel_id) != len(images):
            raise ValueError("The number of image placeholders does not match images")
        if prompt_ids.count(video_sentinel_id) != len(videos):
            raise ValueError("The number of video placeholders does not match videos")

        image_pixels: list[torch.Tensor] = []
        image_sizes: list[int] = []
        image_prompt_blocks: list[list[int]] = []
        image_call_kwargs = dict(mm_kwargs)
        image_kwargs = dict(image_call_kwargs.pop("images_kwargs", {}))
        image_kwargs["do_resize"] = False
        image_call_kwargs["images_kwargs"] = image_kwargs
        media_tok_kwargs = dict(tok_kwargs)
        media_tok_kwargs["add_special_tokens"] = False
        for image in images:
            resized = _resize_with_lanczos(
                image,
                patch_size=int(image_processor.patch_size),
                downsample_factor=int(image_processor.merge_size),
                max_tokens=int(image_processor.max_image_tokens),
            )
            output = super()._call_hf_processor(
                prompt=IMAGE_SENTINEL,
                mm_data={"images": [resized]},
                mm_kwargs=image_call_kwargs,
                tok_kwargs=media_tok_kwargs,
            )
            pixels = output["pixel_values"]
            grid = torch.as_tensor(output["image_grid_thw"])[0]
            merge_tokens = int(image_processor.merge_size) ** 2
            feature_size = int(grid.prod()) // merge_tokens
            image_pixels.append(
                _restore_patch_groups(
                    pixels,
                    grid,
                    patch_size=int(image_processor.patch_size),
                    temporal_patch_size=int(
                        image_processor.temporal_patch_size
                    ),
                    is_video=False,
                )
            )
            image_sizes.append(feature_size)
            image_prompt_blocks.append(
                [
                    tokenizer.convert_tokens_to_ids("<|image_start|>"),
                    *[tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)] * feature_size,
                    tokenizer.convert_tokens_to_ids("<|image_end|>"),
                ]
            )

        video_pixels: list[torch.Tensor] = []
        video_sizes: list[int] = []
        video_prompt_blocks: list[list[int]] = []
        for item in videos:
            if isinstance(item, tuple):
                video, metadata = item
            else:
                video, metadata = item, None
            if not isinstance(video, (np.ndarray, torch.Tensor, Sequence)):
                raise TypeError("MuseGlimmer video input must contain frames")
            frames = list(video)
            if not frames:
                raise ValueError("MuseGlimmer video must contain at least one frame")
            resized_frames = [
                _resize_with_lanczos(
                    frame,
                    patch_size=int(video_processor.patch_size),
                    downsample_factor=int(video_processor.merge_size),
                    max_tokens=int(video_processor.max_video_frame_tokens),
                )
                for frame in frames
            ]

            if metadata is None:
                frame_count = len(resized_frames)
                metadata = {
                    "fps": float(video_processor.fps),
                    "duration": frame_count / float(video_processor.fps),
                    "total_num_frames": frame_count,
                    "frames_indices": list(range(frame_count)),
                    "video_backend": "unknown",
                    "do_sample_frames": frame_count
                    > int(video_processor.num_frames),
                }
            metadata = dict(metadata)
            do_sample_frames = bool(metadata.pop("do_sample_frames", False))
            video_metadata = VideoMetadata(
                **{
                    key: value
                    for key, value in metadata.items()
                    if key
                    in {
                        "total_num_frames",
                        "fps",
                        "width",
                        "height",
                        "duration",
                        "video_backend",
                        "frames_indices",
                    }
                }
            )
            video_call_kwargs = dict(mm_kwargs)
            video_kwargs = dict(video_call_kwargs.pop("videos_kwargs", {}))
            video_kwargs.update(
                do_resize=False,
                do_sample_frames=do_sample_frames,
            )
            video_call_kwargs["videos_kwargs"] = video_kwargs
            output = super()._call_hf_processor(
                prompt=VIDEO_TOKEN,
                mm_data={
                    "videos": [resized_frames],
                    "video_metadata": [video_metadata],
                },
                mm_kwargs=video_call_kwargs,
                tok_kwargs=media_tok_kwargs,
            )
            pixels = output["pixel_values_videos"]
            grid = torch.as_tensor(output["video_grid_thw"])[0]
            merge_tokens = int(video_processor.merge_size) ** 2
            feature_size = int(grid.prod()) // merge_tokens
            video_pixels.append(
                _restore_patch_groups(
                    pixels,
                    grid,
                    patch_size=int(video_processor.patch_size),
                    temporal_patch_size=int(
                        video_processor.temporal_patch_size
                    ),
                    is_video=True,
                )
            )
            video_sizes.append(feature_size)
            block_ids = output["input_ids"][0]
            if isinstance(block_ids, torch.Tensor):
                block_ids = block_ids.tolist()
            video_prompt_blocks.append(block_ids)

        combined_prompt_ids: list[int] = []
        image_idx = video_idx = 0
        for token_id in prompt_ids:
            if token_id == image_sentinel_id:
                combined_prompt_ids.extend(image_prompt_blocks[image_idx])
                image_idx += 1
            elif token_id == video_sentinel_id:
                combined_prompt_ids.extend(video_prompt_blocks[video_idx])
                video_idx += 1
            else:
                combined_prompt_ids.append(token_id)

        data: dict[str, object] = {
            "input_ids": [combined_prompt_ids],
            "attention_mask": [[1] * len(combined_prompt_ids)],
        }
        if image_pixels:
            data.update(
                image_pixel_values=image_pixels,
                image_feature_sizes=torch.tensor(image_sizes),
            )
        if video_pixels:
            data.update(
                video_pixel_values=video_pixels,
                video_feature_sizes=torch.tensor(video_sizes),
                video_prompt_ids=[
                    torch.tensor(block) for block in video_prompt_blocks
                ],
            )
        return BatchFeature(data=data, tensor_type=None)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        fields = {}
        if "image_pixel_values" in hf_inputs:
            fields.update(
                image_pixel_values=MultiModalFieldConfig.batched("image"),
                image_feature_sizes=MultiModalFieldConfig.batched("image"),
            )
        if "video_pixel_values" in hf_inputs:
            fields.update(
                video_pixel_values=MultiModalFieldConfig.batched("video"),
                video_feature_sizes=MultiModalFieldConfig.batched("video"),
                video_prompt_ids=MultiModalFieldConfig.batched(
                    "video", keep_on_cpu=True
                ),
            )
        return fields

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        tokenizer = self.info.get_tokenizer()
        image_start = tokenizer.convert_tokens_to_ids("<|image_start|>")
        image_end = tokenizer.convert_tokens_to_ids("<|image_end|>")
        patch = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        image_sentinel = tokenizer.convert_tokens_to_ids(IMAGE_SENTINEL)
        video_sentinel = tokenizer.convert_tokens_to_ids(VIDEO_TOKEN)

        def image_replacement(item_idx: int):
            out_item = out_mm_kwargs["image"][item_idx]
            num_tokens = int(out_item["image_feature_sizes"].data)
            block = [image_start] + [patch] * num_tokens + [image_end]
            return PromptUpdateDetails.select_token_id(block, patch)

        def video_replacement(item_idx: int):
            out_item = out_mm_kwargs["video"][item_idx]
            num_tokens = int(out_item["video_feature_sizes"].data)
            block = out_item["video_prompt_ids"].data
            if isinstance(block, torch.Tensor):
                block = block.tolist()
            if block.count(video_sentinel) != num_tokens:
                raise ValueError(
                    "MuseGlimmer video prompt token count does not match "
                    "video features"
                )
            return PromptUpdateDetails.select_token_id(block, video_sentinel)

        return [
            PromptReplacement(
                modality="image",
                target=[image_sentinel],
                replacement=image_replacement,
            ),
            PromptReplacement(
                modality="video",
                target=[video_sentinel],
                replacement=video_replacement,
            ),
        ]


class MuseGlimmerDummyInputsBuilder(BaseDummyInputsBuilder[MuseGlimmerProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return IMAGE_SENTINEL * mm_counts.get("image", 0) + VIDEO_TOKEN * mm_counts.get(
            "video", 0
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        processor = self.info.get_hf_processor()
        video_processor = processor.video_processor
        image_width, image_height = self.info.get_image_size_with_most_features()
        video_grid = math.isqrt(int(video_processor.max_video_frame_tokens))
        video_size = (
            int(video_processor.patch_size)
            * int(video_processor.merge_size)
            * video_grid
        )
        return {
            "image": self._get_dummy_images(
                width=image_width,
                height=image_height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": self._get_dummy_videos(
                width=video_size,
                height=video_size,
                num_frames=self.info.get_num_frames_with_most_features(
                    seq_len, mm_counts
                ),
                num_videos=mm_counts.get("video", 0),
                overrides=mm_options.get("video"),
            ),
        }


# --------------------------------------------------------------------------- #
# ForConditionalGeneration                                                    #
# --------------------------------------------------------------------------- #


@MULTIMODAL_REGISTRY.register_processor(
    MuseGlimmerMultiModalProcessor,
    info=MuseGlimmerProcessingInfo,
    dummy_inputs=MuseGlimmerDummyInputsBuilder,
)
class MuseGlimmerForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsPP, SupportsEagle3
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    # Map HF checkpoint prefixes -> vLLM sub-module paths.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(
                r"^model\.language_model\.layers\.(\d+)\.post_attention_layernorm\."
                r"(weight|bias)$"
            ): r"model.layers.\1.post_attn_norm.\2",
            re.compile(
                r"^model\.language_model\.layers\.(\d+)\.pre_feedforward_layernorm\."
                r"(weight|bias)$"
            ): r"model.layers.\1.post_attention_layernorm.\2",
            re.compile(
                r"^model\.language_model\.layers\.(\d+)\.post_feedforward_layernorm\."
                r"(weight|bias)$"
            ): r"model.layers.\1.post_ffn_norm.\2",
            re.compile(
                r"^model\.language_model\.layers\.(\d+)\.self_attn\.gate_proj\."
                r"(weight|bias)$"
            ): r"model.layers.\1.self_attn.output_gate_proj.\2",
            re.compile(
                r"^model\.vision_tower\.patch_embedder\.patch_embedding\.weight$"
            ): "model.vision_encoder.conv1_linear.weight",
            re.compile(
                r"^model\.vision_tower\.patch_embedder\.position_embedding_table\."
                r"weight$"
            ): "model.vision_encoder.positional_embedding_vlm",
            re.compile(
                r"^model\.vision_tower\.layers\.(\d+)\.attn\.proj\."
                r"(weight|bias)$"
            ): r"model.vision_encoder.transformer.\1.attn.o_proj.\2",
            re.compile(
                r"^model\.vision_tower\.layers\.(\d+)\.attn\."
                r"(q_proj|k_proj|v_proj)\.(weight|bias)$"
            ): r"model.vision_encoder.transformer.\1.attn.\2.\3",
            re.compile(
                r"^model\.vision_tower\.layers\.(\d+)\.norm1\.(weight|bias)$"
            ): r"model.vision_encoder.transformer.\1.ln_1.\2",
            re.compile(
                r"^model\.vision_tower\.layers\.(\d+)\.norm2\.(weight|bias)$"
            ): r"model.vision_encoder.transformer.\1.ln_2.\2",
            re.compile(
                r"^model\.vision_tower\.layers\.(\d+)\.mlp\.fc1\.(weight|bias)$"
            ): r"model.vision_encoder.transformer.\1.mlp.c_fc.\2",
            re.compile(
                r"^model\.vision_tower\.layers\.(\d+)\.mlp\.fc2\.(weight|bias)$"
            ): r"model.vision_encoder.transformer.\1.mlp.c_proj.\2",
            re.compile(r"^model\.vision_adapter\.fc1\.(weight|bias)$"):
            r"model.vision_adapter.c_fc.\1",
            re.compile(r"^model\.vision_adapter\.fc2\.(weight|bias)$"):
            r"model.vision_adapter.c_proj.\1",
            re.compile(r"^model\.vision_tower\."): "model.vision_encoder.",
        },
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.vision_tower.": "model.vision_encoder.",
            "model.vision_encoder.": "vision_encoder.",
            "model.vision_adapter.": "vision_adapter.",
            "model.vision_projection.": "vision_projection.",
            "model.perception_emb_norm.": "perception_emb_norm.",
            "model.embed_tokens.": "language_model.model.embed_tokens.",
            "model.layers.": "language_model.model.layers.",
            "model.norm.": "language_model.model.norm.",
            "lm_head.": "language_model.lm_head.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_SENTINEL
        if modality.startswith("video"):
            return VIDEO_TOKEN
        return None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        model_dtype = vllm_config.model_config.dtype
        self.config = config
        self.quant_config = vllm_config.quant_config

        # ---- Vision tower (image + video). No TP; not quantised. ----
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.vision_encoder = MuseGlimmerVisionEncoder(config).to(model_dtype)
            self.vision_adapter = MuseGlimmerVisionAdapter(config).to(model_dtype)
            self.vision_projection = nn.Linear(
                config.vision_adapter_dim, config.hidden_size, bias=False,
            ).to(model_dtype)
            if config.normalize_tok_embeddings:
                self.perception_emb_norm = RMSNorm(
                    hidden_size=config.hidden_size,
                    eps=config.rms_norm_eps,
                    has_weight=False,
                    dtype=torch.float32,
                )
            else:
                self.perception_emb_norm = None

        # ---- Language model (vLLM-optimised, fp8-quantisable, TP sharded) ----
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["MuseGlimmerForCausalLM"],
            )

        self.patch_token_id = config.patch_token_id
        self.video_token_id = getattr(config, "video_token_id", None)
        mm_ids = [self.patch_token_id]
        if self.video_token_id is not None:
            mm_ids.append(self.video_token_id)
        self.configure_mm_token_handling(
            vocab_size=config.vocab_size, mm_token_ids=mm_ids
        )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    # ---------------- vision pipeline ----------------

    def _parse_and_validate_image_input(self, **kwargs) -> MuseGlimmerImagePixelInputs | None:
        pixel_values = kwargs.pop("image_pixel_values", None)
        feature_sizes = kwargs.pop("image_feature_sizes", None)
        if pixel_values is None and feature_sizes is None:
            return None
        if pixel_values is None or feature_sizes is None:
            raise ValueError(
                "MuseGlimmer image_pixel_values and image_feature_sizes "
                "must be provided together"
            )
        if not isinstance(feature_sizes, torch.Tensor):
            raise ValueError("MuseGlimmer image_feature_sizes must be a tensor")
        if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 3:
            pixel_values = pixel_values.unsqueeze(0)
        return MuseGlimmerImagePixelInputs(
            pixel_values=pixel_values,
            feature_sizes=feature_sizes.reshape(-1),
        )

    def _parse_and_validate_video_input(
        self,
        **kwargs,
    ) -> MuseGlimmerVideoPixelInputs | None:
        pixel_values = kwargs.pop("video_pixel_values", None)
        feature_sizes = kwargs.pop("video_feature_sizes", None)
        kwargs.pop("video_prompt_ids", None)
        if pixel_values is None and feature_sizes is None:
            return None
        if pixel_values is None or feature_sizes is None:
            raise ValueError(
                "MuseGlimmer video_pixel_values and video_feature_sizes "
                "must be provided together"
            )
        if not isinstance(feature_sizes, torch.Tensor):
            raise ValueError("MuseGlimmer video_feature_sizes must be a tensor")
        if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 4:
            pixel_values = pixel_values.unsqueeze(0)
        return MuseGlimmerVideoPixelInputs(
            pixel_values=pixel_values,
            feature_sizes=feature_sizes.reshape(-1),
            resolve_bindings={"c": self.config.vision_patch_temporal * 3},
        )

    def _encode_pixel_groups(
        self,
        pixel_groups: Sequence[torch.Tensor],
        feature_sizes: Sequence[int],
    ) -> list[torch.Tensor]:
        target_dtype = self.vision_projection.weight.dtype
        encoded_groups: list[torch.Tensor] = []
        for pixels in pixel_groups:
            features = self.vision_encoder.encode_one(pixels)
            features = self.vision_adapter(features)
            features = self.vision_projection(features)
            if self.perception_emb_norm is not None:
                features = self.perception_emb_norm(features.float()).to(target_dtype)
            encoded_groups.append(features)
        features = torch.cat(encoded_groups)
        if features.shape[0] != sum(feature_sizes):
            raise ValueError(
                f"MuseGlimmer produced {features.shape[0]} vision features for "
                f"{sum(feature_sizes)} placeholder tokens"
            )
        return list(features.split(list(feature_sizes)))

    def _process_image_input(
        self, image_input: MuseGlimmerImagePixelInputs
    ) -> list[torch.Tensor]:
        images = list(image_input["pixel_values"])
        sizes = [int(size) for size in image_input["feature_sizes"].tolist()]
        if len(images) != len(sizes):
            raise ValueError("MuseGlimmer image batch metadata does not match pixels")
        return self._encode_pixel_groups(images, sizes)

    def _process_video_input(
        self, video_input: MuseGlimmerVideoPixelInputs
    ) -> list[torch.Tensor]:
        videos = list(video_input["pixel_values"])
        sizes = [int(size) for size in video_input["feature_sizes"].tolist()]
        if len(videos) != len(sizes):
            raise ValueError("MuseGlimmer video batch metadata does not match pixels")
        groups = [group for video in videos for group in video]
        return self._encode_pixel_groups(groups, sizes)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        video_input = self._parse_and_validate_video_input(**kwargs)
        embeddings: MultiModalEmbeddings = []
        for key in kwargs:
            if key == "image_pixel_values" and image_input is not None:
                embeddings.extend(self._process_image_input(image_input))
            elif key == "video_pixel_values" and video_input is not None:
                embeddings.extend(self._process_video_input(video_input))
        return embeddings

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return super().embed_input_ids(input_ids)
        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.embed_input_ids(input_ids)

    # ---------------- forward passthrough ----------------

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    # ---------------- weight loading ----------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Drop keys we don't reconstruct in vLLM (rotary buffer is
        # regenerated per-forward; freqs comes as a persistent buffer
        # in the HF checkpoint) before AutoWeightsLoader sees them.
        def _filter(ws):
            for name, w in ws:
                if name.endswith("rotary_emb.freqs"):
                    continue
                yield name, w
        loader = AutoWeightsLoader(self)
        return loader.load_weights(_filter(weights), mapper=self.hf_to_vllm_mapper)

    # ---------------- LoRA / debug mapping ----------------

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["vision_adapter", "vision_projection", "perception_emb_norm"],
            tower_model="vision_encoder",
        )
