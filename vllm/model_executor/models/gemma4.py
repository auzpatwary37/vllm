# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The vLLM team.
# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
#
#

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gemma 4 model implementation for vLLM."""

import os
from collections.abc import Iterable
from dataclasses import replace
from itertools import islice

import regex as re
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import get_act_and_mul_fn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoE,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.esimd_utils import (
    ESIMD_AVAILABLE,
    disable_esimd_norm,
    esimd_fused_add_rms_norm,
    esimd_fused_scaled_add_rms_norm,
    esimd_rms_norm,
)

# PROFILE(xpu): env-gated per-section timing for the decoder layer.
# DIFFUSION_PROFILE_LAYER=1 syncs around attn/mlp/moe/norm to attribute the
# 256-canvas forward cost. The syncs distort ABSOLUTE numbers but give correct
# RELATIVE proportions (the thing we use to pick an optimization target).
# Zero overhead when off. Dump via _dg_layer_prof_dump().
import time as _time

_DG_LAYER_PROF = os.environ.get("DIFFUSION_PROFILE_LAYER", "0") == "1"
_dg_layer_acc: dict[str, float] = {}
_dg_layer_cnt: dict[str, int] = {}


def _dg_prof_section(name: str, fn):
    if not _DG_LAYER_PROF:
        return fn()
    torch.xpu.synchronize()
    _t0 = _time.perf_counter()
    out = fn()
    torch.xpu.synchronize()
    _dg_layer_acc[name] = _dg_layer_acc.get(name, 0.0) + (_time.perf_counter() - _t0)
    _dg_layer_cnt[name] = _dg_layer_cnt.get(name, 0) + 1
    return out


def dg_layer_prof_dump_and_reset(logger_obj):
    """Log accumulated per-section times (summed over all layers of one or
    more forwards) and reset. Called from DiffusionGemma.forward when
    DIFFUSION_PROFILE_LAYER=1."""
    if not _DG_LAYER_PROF or not _dg_layer_acc:
        return
    parts = " ".join(
        f"{k}={_dg_layer_acc[k]*1000:.1f}ms/{_dg_layer_cnt[k]}call"
        for k in sorted(_dg_layer_acc)
    )
    logger_obj.info("DG_LAYER_PROF %s", parts)
    _dg_layer_acc.clear()
    _dg_layer_cnt.clear()


def _esimd_rms_norm_or_fallback(
    norm_module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Run an RMSNorm via esimd_rms_norm at decode (M==1) when possible;
    fall back to the PyTorch RMSNorm module otherwise. Caches a contiguous
    output buffer on the module."""
    if (
        ESIMD_AVAILABLE
        and not disable_esimd_norm()
        and hidden_states.shape[0] == 1
        and hidden_states.is_contiguous()
        and hidden_states.dtype == torch.float16
        and norm_module.weight.dtype == torch.float16
    ):
        if not hasattr(norm_module, "_esimd_out_buf"):
            norm_module._esimd_out_buf = torch.empty_like(hidden_states)
        out = norm_module._esimd_out_buf
        esimd_rms_norm(
            hidden_states, out, norm_module.weight.data,
            norm_module.variance_epsilon)
        return out
    return norm_module(hidden_states)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import KVSharingFastPrefillMetadata

from .interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)


def _pad_int4_input(
    inputs: torch.Tensor,
    packed_weight: torch.Tensor,
) -> torch.Tensor:
    required_k = packed_weight.shape[-1] * 2
    input_k = inputs.shape[-1]
    if input_k >= required_k:
        return inputs
    padding = required_k - input_k
    return torch.nn.functional.pad(inputs, (0, padding)).contiguous()


def _remap_gemma4_expert_weight_name(name: str) -> str:
    return re.sub(r"(?<!\.moe)\.experts\.(\d+)\.", r".moe.experts.\1.", name)


@triton.jit
def _gemma4_routing_kernel(
    gating_ptr,
    per_expert_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E

    logits = tl.load(
        gating_ptr + pid * E + offs_e,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)

    max_l = tl.max(logits, axis=0)

    # Float32 → ascending-sortable bijection
    MIN32 = -2147483648
    logit_bits = logits.to(tl.int32, bitcast=True)
    sign_b = logit_bits >> 31
    key = tl.where(sign_b == 0, logit_bits ^ -1, logit_bits ^ MIN32)
    key = tl.where(valid, key, 0x7FFFFFFF)
    sk64 = key.to(tl.int64) & 0x00000000FFFFFFFF
    packed = (sk64 << 32) | offs_e.to(tl.int64)
    sorted_p = tl.sort(packed, descending=False)

    # Vectorized extraction of ALL sorted elements — no K-loop, no cross-lane reductions
    all_keys = ((sorted_p >> 32) & 0x00000000FFFFFFFF).to(tl.int32)
    all_ids = (sorted_p & 0x00000000FFFFFFFF).to(tl.int32)

    # Inverse bijection: recover original logit bits
    sign_k = all_keys >> 31
    all_bits = tl.where(sign_k < 0, all_keys ^ -1, all_keys ^ MIN32)
    all_logits = all_bits.to(tl.float32, bitcast=True)

    # Compute raw_exp for ALL BLOCK_E elements — vectorized, ~2 VALU clocks
    all_raw_exp = tl.math.exp2((all_logits - max_l) * 1.4426950408889634)

    # Sum only top-K for renorm — ONE masked reduction
    top_mask = offs_e < K
    renorm_raw = tl.sum(tl.where(top_mask, all_raw_exp, 0.0), axis=0)
    renorm_raw = tl.where(renorm_raw > 0.0, renorm_raw, 1.0)
    inv_renorm = 1.0 / renorm_raw

    # Load scales for top-K only (masked gather; scale array is tiny → L1 cached)
    all_scales = tl.load(
        per_expert_scale_ptr + all_ids.to(tl.int64),
        mask=top_mask,
        other=1.0,
    ).to(tl.float32)

    # Final weights: vectorized multiply (only top-K will be stored)
    all_weights = (all_raw_exp * inv_renorm * all_scales).to(tl.float32)

    # Write results with TWO masked stores — replaces K × 2 serial scalar stores
    base_off = pid * K + offs_e
    tl.store(topk_ids_ptr + base_off, all_ids, mask=top_mask)
    tl.store(topk_weights_ptr + base_off, all_weights, mask=top_mask)


def gemma4_fused_routing_kernel_triton(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor,
    num_warps: int = 1,
    weights_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    gating_output = gating_output.contiguous()
    per_expert_scale = per_expert_scale.contiguous()
    T, E = gating_output.shape
    # weights_dtype: decode (M==1) passes fp16 to skip the downstream cast;
    # prefill keeps fp32 (the DPAS expert path is precision-sensitive — fp16
    # routing weights drop gsm8k to 4/5). The triton kernel's tl.store casts
    # to the buffer dtype, so all reductions still run in fp32 internally.
    weights = torch.empty(T, topk, dtype=weights_dtype, device=gating_output.device)
    ids = torch.empty(T, topk, dtype=torch.int32, device=gating_output.device)
    BLOCK_E = triton.next_power_of_2(E)
    _gemma4_routing_kernel[(T,)](
        gating_output,
        per_expert_scale,
        weights,
        ids,
        E,
        topk,
        BLOCK_E,
        num_warps=num_warps,
    )
    return weights, ids


def gemma4_routing_function_torch(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, topk_ids = torch.topk(gating_output, k=topk, dim=-1)
    router_probabilities = torch.nn.functional.softmax(gating_output, dim=-1)
    indicator = torch.nn.functional.one_hot(
        topk_ids, num_classes=gating_output.size(-1)
    ).sum(dim=-2)
    gate_weights = indicator * router_probabilities
    renorm_factor = torch.sum(gate_weights, dim=-1, keepdim=True)
    renorm_factor = torch.where(renorm_factor > 0.0, renorm_factor, 1.0)
    dispatch_weights = gate_weights / renorm_factor

    topk_weights = dispatch_weights.gather(1, topk_ids)

    # Fold per_expert_scale into routing weights
    expert_scales = per_expert_scale[topk_ids].to(topk_weights.dtype)
    topk_weights = topk_weights * expert_scales
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


def _get_text_config(config):
    """Dereference text_config if config is a nested Gemma4Config.

    Gemma4 checkpoints use architectures=["Gemma4ForConditionalGeneration"]
    which yields a Gemma4Config with nested text_config. This function
    transparently returns the text config regardless of nesting.
    """
    if hasattr(config, "text_config"):
        return config.text_config
    return config


class Gemma4MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = get_act_and_mul_fn(hidden_activation)

        # ESIMD FP8 dense-MLP fast path (decode / small batch).
        # The FP8 GEMV kernel reaches only ~23% HBM bandwidth at M=1 on BMG,
        # while esimd_gemm_fp8_pert reaches ~100% even at M=1, so route ALL
        # M<=MAX_DECODE_BSZ (including M==1) through GEMM. Buffers are
        # pre-allocated to avoid per-forward allocation. Gated by
        # DISABLE_ESIMD_DENSE. fp8-weight presence is probed lazily on first
        # forward (quant state is only set after weight load). The down_proj
        # is RowParallel with reduce_results=True, so the fast path (which
        # bypasses down_proj.forward) MUST all_reduce manually under TP>1.
        _qname = quant_config.get_name() if quant_config is not None else ""
        self._dense_quant = _qname  # "fp8" | "sym_int4" | ""
        # fp8: default OFF (31B dense MLP already at BMG bandwidth wall, esimd
        #   same-speed as native, A/B 32.56 vs 32.62ms). ENABLE_ESIMD_DENSE=1.
        # sym_int4: default ON. native sym_int4 decode is NOT bandwidth-optimal
        #   (INT4 ITL 31.5ms vs its ~16ms weight-read floor), so esimd int4
        #   GEMM has real headroom. DISABLE_ESIMD_DENSE_INT4=1 to turn off.
        self._dense_esimd_enabled = ESIMD_AVAILABLE and (
            (_qname == "fp8"
             and os.environ.get("ENABLE_ESIMD_DENSE", "0") == "1")
            or (_qname == "sym_int4"
                and os.environ.get("DISABLE_ESIMD_DENSE_INT4", "0") != "1")
        )
        self._dense_esimd_ready = None  # None = not yet probed
        self._dense_max_bsz = int(os.environ.get("MAX_DECODE_BSZ", "64"))
        # Gemma4 MTP constructs this MLP with quant_config=None, so its
        # gate/up weights are fp16 even when the target model is FP8. Fuse the
        # M==1 gate-up GEMV with GELU-tanh and mul to remove one launch.
        self._fp16_mtp_esimd_enabled = (
            quant_config is None
            and ESIMD_AVAILABLE
            and os.environ.get("DISABLE_GEMMA4_MTP_FUSED_MLP", "0") != "1"
        )
        self._fp16_mtp_esimd_ready = None

    def _probe_dense_esimd(self) -> bool:
        """Verify quantized weight/scale tensors exist; allocate decode
        buffers; pick the esimd op. Returns False (disabling) if missing."""
        try:
            if self._dense_quant == "fp8":
                gu_w = self.gate_up_proj.weight
                gu_s = self.gate_up_proj.weight_scale
                dn_w = self.down_proj.weight
                dn_s = self.down_proj.weight_scale
                if gu_w.dtype not in (torch.float8_e4m3fn,
                                      torch.float8_e5m2):
                    return False
                from custom_esimd_kernels_vllm import esimd_gemm_fp8_pert
                self._dense_op = esimd_gemm_fp8_pert
                self._dense_op_gemm = None  # fp8 uses one op for all M
                self._dense_int4_decode_only = False
                gu_n, dn_n = gu_w.shape[0], dn_w.shape[0]
            elif self._dense_quant == "sym_int4":
                gu_w = self.gate_up_proj.weight_esimd
                gu_s = self.gate_up_proj.scale_esimd
                dn_w = self.down_proj.weight_esimd
                dn_s = self.down_proj.scale_esimd
                gu_n, dn_n = gu_s.shape[0], dn_s.shape[0]
                # M==1: esimd_gemv_int4 (GEMV). M>1: esimd_gemm_int4_pgrp
                # (DPAS GEMM). Both group32-aware (infer group from scale dim).
                from custom_esimd_kernels_vllm import esimd_gemv_int4
                self._dense_op = esimd_gemv_int4
                # M>1 GEMM (esimd_gemm_int4_pgrp) is opt-in: on gemma4-31B M=8
                # it underperforms native sym_int4 (193 vs 236 tok/s) because
                # the DPAS int4 GEMM is tuned for large-M prefill, not small
                # decode batches. M=1 GEMV is the proven win. Enable the GEMM
                # path with ENABLE_ESIMD_INT4_GEMM=1.
                if os.environ.get("ENABLE_ESIMD_INT4_GEMM", "0") == "1":
                    from custom_esimd_kernels_vllm import esimd_gemm_int4_pgrp
                    self._dense_op_gemm = esimd_gemm_int4_pgrp
                else:
                    self._dense_op_gemm = None
                self._dense_int4_decode_only = (self._dense_op_gemm is None)
            else:
                return False
        except AttributeError:
            return False
        dev = gu_w.device
        mb = self._dense_max_bsz
        self._m_gate_up = torch.empty(
            mb, gu_n, dtype=torch.float16, device=dev)
        self._m_down = torch.empty(
            mb, dn_n, dtype=torch.float16, device=dev)
        self._gu_w, self._gu_s = gu_w, gu_s
        self._dn_w, self._dn_s = dn_w, dn_s
        from vllm.distributed import get_tensor_model_parallel_world_size
        self._dense_tp = get_tensor_model_parallel_world_size()
        return True

    def _probe_fp16_mtp_esimd(self) -> bool:
        weight = getattr(self.gate_up_proj, "weight", None)
        if weight is None or weight.dtype != torch.float16:
            return False
        if weight.ndim != 2 or weight.shape[0] % 2 != 0:
            return False
        if not weight.is_contiguous():
            return False
        self._fp16_mtp_gate_up = weight
        self._fp16_mtp_out = torch.empty(
            1, weight.shape[0] // 2, dtype=torch.float16, device=weight.device
        )
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp16_mtp_esimd_enabled and x.shape[0] == 1:
            if self._fp16_mtp_esimd_ready is None:
                self._fp16_mtp_esimd_ready = self._probe_fp16_mtp_esimd()
            if (
                self._fp16_mtp_esimd_ready
                and x.is_contiguous()
                and x.dtype == torch.float16
            ):
                from custom_esimd_kernels_vllm import esimd_gemv_fp16_gelu_mul

                esimd_gemv_fp16_gelu_mul(
                    x, self._fp16_mtp_gate_up, self._fp16_mtp_out
                )
                x, _ = self.down_proj(self._fp16_mtp_out)
                return x
        if self._dense_esimd_enabled:
            if self._dense_esimd_ready is None:
                self._dense_esimd_ready = self._probe_dense_esimd()
            n_tokens = x.shape[0]
            _i4_blk = (getattr(self, "_dense_int4_decode_only", False)
                       and n_tokens != 1)
            if (
                self._dense_esimd_ready
                and not _i4_blk
                and x.is_contiguous()
                and x.dtype == torch.float16
                and 1 <= n_tokens <= self._dense_max_bsz
            ):
                gate_up = self._m_gate_up[:n_tokens]
                down = self._m_down[:n_tokens]
                _gemm = getattr(self, "_dense_op_gemm", None)
                if n_tokens == 1 or _gemm is None:
                    _op_gu = _op_dn = self._dense_op
                else:
                    _op_gu = _op_dn = _gemm
                _gu_input = x
                if self._dense_quant == "sym_int4":
                    _gu_input = _pad_int4_input(x, self._gu_w)
                _op_gu(_gu_input, self._gu_w, self._gu_s, gate_up)
                act = self.act_fn(gate_up)
                if self._dense_quant == "sym_int4":
                    act = _pad_int4_input(act, self._dn_w)
                _op_dn(
                    act,
                    self._dn_w,
                    self._dn_s,
                    down,
                )
                if self._dense_tp > 1:
                    from vllm.distributed import (
                        tensor_model_parallel_all_reduce)
                    down = tensor_model_parallel_all_reduce(down)
                return down
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Gemma4Router(nn.Module):
    """Router for Gemma4 MoE that preprocesses input before projection.

    Applies RMSNorm (no learned weight), root_size scaling
    (hidden_size^{-0.5}), then a learned per-dimension scale before
    projecting to expert logits.

    This preprocessing is applied ONLY to the router's input, not to
    the expert MLPs' input.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        # RMSNorm without learned weight — pure normalization only
        self.norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps, has_weight=False)
        # Per-dimension learned scale, applied after norm + root_size
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        # Constant 1/sqrt(hidden_size) scaling factor
        self.register_buffer(
            "root_size",
            torch.tensor(self.hidden_size**-0.5),
            persistent=False,
        )
        # Project to expert logits; replicated across TP for consistent routing
        # GateLinear supports bf16 W/A → fp32 output, which is important
        # because the topk kernel often needs fp32 for stable routing.
        self.proj = GateLinear(
            self.hidden_size,
            config.num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw router logits [T, E]."""
        # Decode-batch fast path (M==1):
        # 1. fold the constant root_size = 1/sqrt(hidden_size) into the learnable
        #    `scale` once → cached fp16 [hidden] tensor.
        # 2. use esimd_gemv_fp16 for the projection — measured ~4× faster than
        #    PyTorch F.linear on (N=128, K=2816) gemma4 router shape.
        # The downstream consumer (gemma4_fused_routing_kernel_triton) does its
        # own fp32 promotion, so we skip GateLinear's fp16->fp32 output cast.
        if x.shape[0] == 1 and not getattr(self, "_disable_fast_router", False):
            if not hasattr(self, "_scale_with_root"):
                self._scale_with_root = (
                    self.scale.data * self.root_size).to(x.dtype).contiguous()
            x = self.norm(x)
            x = x * self._scale_with_root
            if (ESIMD_AVAILABLE
                    and os.environ.get("DISABLE_ESIMD_ROUTER_GEMV", "0") != "1"
                    and x.is_contiguous()
                    and self.proj.weight.is_contiguous()
                    and x.dtype == torch.float16
                    and self.proj.weight.dtype == torch.float16):
                if not hasattr(self, "_router_logits_buf"):
                    n_experts = self.proj.weight.shape[0]
                    self._router_logits_buf = torch.empty(
                        1, n_experts, dtype=torch.float16, device=x.device)
                from custom_esimd_kernels_vllm import esimd_gemv_fp16
                esimd_gemv_fp16(x, self.proj.weight, self._router_logits_buf)
                return self._router_logits_buf
            return torch.nn.functional.linear(x, self.proj.weight)
        x = self.norm(x)
        x = x * self.root_size.to(x.dtype)
        x = x * self.scale.to(x.dtype)
        router_logits, _ = self.proj(x)
        return router_logits


class Gemma4MoE(nn.Module):
    """Mixture of Experts for Gemma4 using vLLM's FusedMoE.

    Wraps FusedMoE with custom routing. The router projection is
    external (Gemma4Router) — this class only handles expert dispatch.

    Gemma4 routing: softmax over ALL experts → top-k → renormalize.
    per_expert_scale is folded into routing weights for mathematical
    correctness with FusedMoE's fused kernel.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts

        # Per-expert output scale folded into routing weights so that
        # FusedMoE's fused kernel computes: Σ_e (expert_e * w_e * scale_e)
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))

        # Gemma4 routing: softmax over ALL experts → top-k → renormalize.
        # FusedMoE's built-in fused_topk scopes softmax differently, so
        # a custom routing function is needed for numerical correctness.
        per_expert_scale = self.per_expert_scale

        def routing_function(
            hidden_states: torch.Tensor,
            gating_output: torch.Tensor,
            topk: int,
            renormalize: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _lean = os.environ.get("DISABLE_MOE_ROUTING_LEAN", "0") != "1"
            _decode = gating_output.shape[0] == 1
            if (current_platform.is_xpu() and _decode and _lean
                    and os.environ.get("DISABLE_MOE_PROD_TOPK", "0") != "1"
                    and gating_output.shape[-1] == 128 and topk == 8):
                # Production moe_topk (fp32-internal softmax+top8+norm) replaces
                # the per-layer triton routing launch (~130us). Verified
                # numerically aligned with triton (200-trial id-set match, weight
                # diff <2e-4) AND gsm8k 5/5 — the fp32-internal softmax is the key
                # (the fp16-internal esimd_moe_topk path below drops to 4/5).
                # Same-binary A/B: 21.45 -> 20.62ms. Then fold per_expert_scale.
                import torch as _torch
                pi, pw = _torch.ops.moe_ops.moe_topk(
                    gating_output.contiguous(), topk, True)
                w = pw * per_expert_scale[pi.long()].to(_torch.float16)
                return w, pi
            if (current_platform.is_xpu() and not _decode
                    and os.environ.get("DISABLE_MOE_PROD_TOPK_BATCH", "0") != "1"
                    and gating_output.shape[-1] == 128 and topk == 8):
                # Batch (M>1) routing via the SAME fp32-internal moe_topk used by
                # decode (kernel parallelizes over n_tokens; verified 5/5). Replaces
                # gemma4_fused_routing_kernel_triton (the ~8% batch bottleneck per
                # unitrace). fp32-internal softmax avoids the fp16-prefill accuracy
                # loss; output weights kept fp32 to match the batch MoE consumer.
                import torch as _torch
                # moe_topk requires fp16 logits; gating_output is fp32 at prefill.
                # Cast is safe — the kernel softmax is fp32-internal regardless.
                pi, pw = _torch.ops.moe_ops.moe_topk(
                    gating_output.to(_torch.float16).contiguous(), topk, True)
                w = pw.to(_torch.float32) * per_expert_scale[pi.long()].to(_torch.float32)
                return w, pi
            if (current_platform.is_xpu() and _decode and _lean
                    and ESIMD_AVAILABLE
                    and os.environ.get("ENABLE_MOE_ESIMD_ROUTING", "0") == "1"
                    and gating_output.shape[-1] == 128 and topk == 8):
                # Decode fast routing: esimd_moe_topk (fused softmax+top8+norm,
                # ~4us vs ~130us triton). NOTE: opt-in only (ENABLE_MOE_ESIMD_
                # ROUTING=1) — although a single-shot unit test matched triton
                # exactly, on real gsm8k decode it diverges on near-tie top8
                # boundaries and drops accuracy to 4/5. Kept as future material;
                # needs tie-break / fp32-internal alignment with triton first.
                from custom_esimd_kernels_vllm import esimd_moe_topk
                if not hasattr(self, "_route_tv"):
                    self._route_tv = torch.empty(1, topk, dtype=torch.float16,
                                                 device=gating_output.device)
                    self._route_ti = torch.empty(1, topk, dtype=torch.int32,
                                                  device=gating_output.device)
                esimd_moe_topk(gating_output.contiguous(),
                               self._route_tv, self._route_ti, 1)
                w = self._route_tv * per_expert_scale[self._route_ti.long()].to(torch.float16)
                return w, self._route_ti
            if current_platform.is_cuda_alike() or current_platform.is_xpu():
                _wdt = (torch.float16
                        if (_decode and _lean)
                        else torch.float32)
                return gemma4_fused_routing_kernel_triton(
                    gating_output, topk, per_expert_scale, weights_dtype=_wdt
                )

            return gemma4_routing_function_torch(gating_output, topk, per_expert_scale)

        # FusedMoE experts with custom Gemma4 routing
        self.experts = FusedMoE(
            num_experts=config.num_experts,
            top_k=config.top_k_experts,
            hidden_size=config.hidden_size,
            intermediate_size=getattr(
                config,
                "moe_intermediate_size",
                getattr(config, "expert_intermediate_size", None),
            ),
            renormalize=True,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=routing_function,
            activation="gelu_tanh",
        )

        # ESIMD MoE fast path (decode batch only). Replaces Triton
        # fused_moe_kernel for fp8 e4m3 weights at small M. Routing is
        # computed externally so per_expert_scale is honored exactly.
        self._esimd_routing_fn = routing_function
        self._top_k = config.top_k_experts
        self._n_routed_experts = config.num_experts
        self._esimd_disabled = (
            os.environ.get("DISABLE_ESIMD_MOE_GELU", "0") == "1"
        )
        # Cache for shape-validity check; set on first forward.
        self._esimd_shape_ok: bool | None = None

    def _esimd_can_run(self, x: torch.Tensor) -> bool:
        if self._esimd_disabled or not ESIMD_AVAILABLE:
            return False
        if not (current_platform.is_xpu() and x.dtype == torch.float16):
            return False
        # Decode-batch (M==1) only. Tried extending the routed esimd MoE to
        # M>1 for DiffusionGemma's 256-canvas: the isolated kernel matches
        # torch ref up to T=256 (max_abs_diff 6e-5), but wired into the real
        # model the *routed* batch path produced empty/garbage output
        # (gsm8k 0/5, chars=0) AND ran ~28x slower than Triton fp8 fused_moe
        # (76s vs 2.7s/prompt). The internal output-buffer ring + routed
        # batch combination is not correct/fast at M=256. This *routed* path
        # stays M==1; the separate expert-GROUPED path (_forward_grouped, gated
        # in Gemma4MoE.forward) is the M>1 batch path and is verified correct.
        if x.size(0) != 1:
            return False
        if self._esimd_shape_ok is False:
            return False
        if self._esimd_shape_ok is None:
            self._esimd_shape_ok = self._validate_esimd_shapes()
            if not self._esimd_shape_ok:
                logger.warning_once(
                    "Gemma4MoE: esimd MoE fast path disabled due to shape "
                    "mismatch; falling back to FusedMoE."
                )
        return self._esimd_shape_ok

    def _validate_esimd_shapes(self) -> bool:
        e = self.experts
        w13 = getattr(e, "w13_weight", None)
        w2 = getattr(e, "w2_weight", None)
        if w13 is None or w2 is None:
            return False
        if w13.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
            return False
        # Native vllm FusedMoE layout: w13 [E, 2*inter, hidden],
        # w2 [E, hidden, inter]. Backend-specific transposes (e.g. XPUExperts)
        # produce a different shape and must fall back.
        E = w13.size(0)
        if w2.size(0) != E:
            return False
        two_inter = w13.size(1)
        hidden = w13.size(2)
        if two_inter % 2 != 0:
            return False
        inter = two_inter // 2
        if w2.shape != (E, hidden, inter):
            return False
        if hidden % 16 != 0 or inter % 16 != 0:
            return False
        scale_attr = "w13_weight_scale"
        gu_s = getattr(e, scale_attr, None)
        dn_s = getattr(e, "w2_weight_scale", None)
        if gu_s is None or dn_s is None:
            return False
        # Per-tensor MoE keeps scales as [E] after process_weights; reject
        # block-quant or unsqueezed shapes.
        if gu_s.shape != (E,) or dn_s.shape != (E,):
            return False
        return True

    def _esimd_batch_can_run(self, x: torch.Tensor) -> bool:
        if self._esimd_disabled or not ESIMD_AVAILABLE:
            return False
        if not (current_platform.is_xpu() and x.dtype == torch.float16):
            return False
        m = x.size(0)
        if m <= 1:
            return False  # M==1 handled by the decode GEMV path
        if os.environ.get("DISABLE_ESIMD_MOE_BATCH_GROUPED", "0") == "1":
            return False
        if m > int(os.environ.get("MOE_GROUPED_MAX_M", "2048")):
            return False
        # fp8-only: the grouped kernels (moe_up/down_fp8_grouped) dequant
        # fp8_e4m3 weights. int4 (sym_int4, uint8-packed) must NOT use this
        # path -- it stays on its own int4 route / Triton. (_validate_esimd_
        # shapes also rejects non-fp8 weights, but gate it explicitly here.)
        w13 = getattr(self.experts, "w13_weight", None)
        if w13 is None or w13.dtype != torch.float8_e4m3fn:
            return False
        # Reuse the per-tensor fp8 shape validation (w13/w2 layout + [E] scales).
        if self._esimd_shape_ok is None:
            self._esimd_shape_ok = self._validate_esimd_shapes()
        return bool(self._esimd_shape_ok)

    def _forward_grouped(self, x: torch.Tensor,
                         router_logits: torch.Tensor) -> torch.Tensor:
        import custom_esimd_kernels_vllm.moe_int4_prefill_ops  # noqa: registers gather
        e = self.experts
        M = x.size(0)
        # External routing (folds per_expert_scale): weights [M, top_k] fp16,
        # indices [M, top_k] int32.
        weights, indices = self._esimd_routing_fn(
            x, router_logits, self._top_k, True)
        weights = weights.to(torch.float16).contiguous()
        indices = indices.to(torch.int32).contiguous()
        # Gather tokens by expert (weight-dtype agnostic).
        go = torch.ops.moe_int4_prefill_ops.moe_prefill_gather_forward_v2(
            indices, self._n_routed_experts)
        expert_offsets, expert_tokens = go[0], go[1]
        # fp8 weights as uint8 view for the grouped kernels.
        w13u = e.w13_weight.view(torch.uint8)
        w2u = e.w2_weight.view(torch.uint8)
        rw_flat = weights.reshape(-1).contiguous()  # [M*top_k] pair-indexed
        use_full_grouped = (
            os.environ.get("ENABLE_GEMMA4_MOE_FULL_GROUPED", "0") == "1"
            and os.environ.get("DISABLE_GEMMA4_MOE_FULL_GROUPED", "0") != "1"
        )
        if not use_full_grouped:
            intermediate = torch.ops.moe_ops.moe_up_fp8_grouped(
                x.contiguous(), w13u, e.w13_weight_scale,
                expert_offsets, expert_tokens, self._top_k,
                self._n_routed_experts)
            partials = torch.ops.moe_ops.moe_down_fp8_grouped(
                intermediate, w2u, e.w2_weight_scale, rw_flat,
                expert_offsets, expert_tokens, self._top_k,
                self._n_routed_experts)
            out = partials.view(M, self._top_k, -1).sum(1)
        else:
            out = torch.ops.moe_ops.moe_forward_full_fp8_grouped(
                x.contiguous(), w13u, e.w13_weight_scale,
                w2u, e.w2_weight_scale, rw_flat,
                expert_offsets, expert_tokens, self._top_k,
                self._n_routed_experts)
        if get_tensor_model_parallel_world_size() > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce
            out = tensor_model_parallel_all_reduce(out)
        return out

    def forward(self, x: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        # int4 (sym_int4) ESIMD fused decode/small-batch (M <= cap). int4 MoE
        # normally goes through cutlass xpu_fused_moe (gather/remap/count +
        # grouped GEMM, a prefill-shaped path that adds ~90 pure data-shuffle
        # kernels/step). This fused op (internal fp32 topk + per_expert_scale
        # fold + gelu_tanh up + group=32 down + accumulate) indexes experts
        # directly (no gather), reading the SAME implement_zp int4 weights
        # cutlass uses (standard twos-complement s4 -> decode_s4_nibble matches,
        # zero extra memory). Wins for small batch (batch=1 +20%, batch<=12 +19%,
        # even beats fp8 grouped since int4 weights are smaller); cutlass grouped
        # overtakes at large batch (~32, +83%) where its gather amortizes + DPAS
        # scales -- so cap at GEMMA4_INT4_BATCH_MAX_M (default 16). Opt-in:
        # ENABLE_GEMMA4_INT4_DECODE=1.
        if (os.environ.get("ENABLE_GEMMA4_INT4_DECODE", "0") == "1"
                and x.shape[0] <= int(os.environ.get("GEMMA4_INT4_BATCH_MAX_M", "16"))
                and x.dtype == torch.float16
                and self._n_routed_experts == 128 and self._top_k == 8):
            _impl = getattr(getattr(self.experts, "quant_method", None),
                            "_fused_moe_impl", None)
            if (_impl is not None
                    and getattr(_impl, "w13", None) is not None
                    and getattr(_impl, "gemm1_scales", None) is not None):
                import torch as _torch
                _w13 = _impl.w13
                _w2 = _impl.w2
                if _w13.dtype != _torch.uint8:
                    _w13 = _w13.view(_torch.uint8)
                if _w2.dtype != _torch.uint8:
                    _w2 = _w2.view(_torch.uint8)
                out = _torch.ops.moe_int4_ops.moe_forward_gelu_tanh_int4_decode(
                    x.contiguous(), router_logits.to(_torch.float16).contiguous(),
                    _w13, _impl.gemm1_scales,
                    _w2, _impl.gemm2_scales,
                    self.per_expert_scale.data.float().contiguous(),
                    self._top_k, self._n_routed_experts,
                )
                if get_tensor_model_parallel_world_size() > 1:
                    from vllm.distributed import tensor_model_parallel_all_reduce
                    out = tensor_model_parallel_all_reduce(out)
                return out
            # impl not built yet (first call) -> fall through to cutlass which builds it

        # Batch (M>1) ESIMD path: expert-grouped fp8 DPAS GEMM. Default ON.
        # gsm8k (gemma-4-26B, SEQS=8) holds 8/10 == Triton baseline, ITL 11-23%
        # faster across batch 4-128; on DiffusionGemma's 256-canvas it actually
        # *fixes* the Triton fp8 path (3/10 -> 10/10, no prompt/output mismatch).
        # The earlier 0/5+21x in-model failure was on an older base and no longer
        # reproduces. Disable via DISABLE_ESIMD_MOE_BATCH_GROUPED=1; cap via
        # MOE_GROUPED_MAX_M (default covers the 256-canvas).
        if self._esimd_batch_can_run(x):
            return self._forward_grouped(x, router_logits)
        if self._esimd_can_run(x):
            # Fully-fused decode path: router logits -> (internal topk + scale
            # fold + 1D-load gelu_tanh up/down + accumulate) in one op. Replaces
            # the Python-side topk + torch scale-fold + separate expert dispatch.
            # Verified gsm8k 5/5, fingerprint identical, 20.62 -> 18.72ms.
            # Disable via DISABLE_MOE_FULL_FUSED=1.
            if (x.shape[0] == 1
                    and os.environ.get("DISABLE_MOE_FULL_FUSED", "0") != "1"):
                from custom_esimd_kernels_vllm.ops import (
                    moe_forward_full_gelu_tanh_decode,
                )
                e = self.experts
                out = moe_forward_full_gelu_tanh_decode(
                    x.contiguous(), router_logits.contiguous(),
                    e.w13_weight, e.w13_weight_scale,
                    e.w2_weight, e.w2_weight_scale,
                    self.per_expert_scale.data.float().contiguous(),
                    self._top_k, self._n_routed_experts,
                )
                if get_tensor_model_parallel_world_size() > 1:
                    from vllm.distributed import tensor_model_parallel_all_reduce
                    out = tensor_model_parallel_all_reduce(out)
                return out
            from custom_esimd_kernels_vllm.ops import (
                moe_forward_full_gelu_tanh_routed,
                moe_forward_full_gelu_tanh_routed_decode,
            )
            weights, indices = self._esimd_routing_fn(
                x, router_logits, self._top_k, True)
            # Kernel expects fp16 weights, int32 indices. The triton routing
            # kernel emits int32 contiguous ids and (for decode) fp16 weights
            # directly, so the lean path skips redundant .contiguous()/.to().
            # DISABLE_MOE_ROUTING_LEAN=1 restores the full conversion guard
            # (needed by the torch routing fallback on non-XPU/CUDA).
            if os.environ.get("DISABLE_MOE_ROUTING_LEAN", "0") == "1":
                weights = weights.to(torch.float16).contiguous()
                indices = indices.to(torch.int32).contiguous()
            else:
                # triton routing emits int32 contiguous ids; for decode it also
                # emits fp16 weights directly (no cast). Prefill emits fp32, so
                # cast only when needed.
                if weights.dtype != torch.float16:
                    weights = weights.to(torch.float16)
            e = self.experts
            # Decode (M==1) fast path: 1D-load expert GEMV (~528 vs ~315 GB/s,
            # bit-identical to DPAS). Prefill (M>1) keeps the DPAS GEMM path.
            _use_decode_gemv = (
                x.shape[0] == 1
                and os.environ.get("DISABLE_MOE_DECODE_GEMV", "0") != "1"
            )
            _moe_fn = (
                moe_forward_full_gelu_tanh_routed_decode
                if _use_decode_gemv
                else moe_forward_full_gelu_tanh_routed
            )
            # The kernel rotates through a small ring of output buffers
            # internally, so the returned tensor stays valid across the
            # next few MoE layer calls -- no .clone() needed.
            out = _moe_fn(
                x.contiguous(),
                weights, indices,
                e.w13_weight, e.w13_weight_scale,
                e.w2_weight, e.w2_weight_scale,
                self._top_k, self._n_routed_experts,
            )
            # FusedMoE's runner all-reduces partial down-proj outputs
            # across TP ranks; we bypassed it, so do the reduce here.
            if get_tensor_model_parallel_world_size() > 1:
                from vllm.distributed import tensor_model_parallel_all_reduce
                out = tensor_model_parallel_all_reduce(out)
            return out
        return self.experts(x, router_logits)


class Gemma4Attention(nn.Module):
    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position_embeddings: int,
        use_k_eq_v: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        attn_logits_soft_cap: float | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size
        self.use_k_eq_v = use_k_eq_v

        tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # Gemma4 uses scaling=1.0.
        # Unlike Gemma2/3, query_pre_attn_scalar is NOT used here;
        # Q/K norms with learnable weights handle scaling implicitly.
        self.scaling = 1.0

        # QKVParallelLinear handles GQA correctly for all layer types.
        # k_eq_v layers load K weights into both K and V slots via
        # _weight_iterator remapping — no structural difference needed.
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Q/K norms: output = norm(x) * weight (learnable per-head scale)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # V norm: no learnable scale (pure normalization only)
        self.v_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)

        # Determine layer type and sliding window
        layer_idx = extract_layer_index(prefix)
        layer_type = config.layer_types[layer_idx]
        self.is_sliding = layer_type == "sliding_attention"
        sliding_window = config.sliding_window if self.is_sliding else None

        # Initialize RoPE based on layer type.
        # Gemma4 uses different RoPE parameters for sliding vs full attention.
        if layer_type in config.rope_parameters:
            # Per-layer-type rope config (dict format).
            # rope_parameters already contains the correct
            # partial_rotary_factor per layer type (1.0 for full
            # attention, 1.0 for sliding). Do NOT override with
            # global_partial_rotary_factor — that config key is
            # not needed for Gemma4 — config uses per-layer rope_parameters.
            rope_parameters = dict(config.rope_parameters[layer_type])
        else:
            # Legacy config format fallback.
            rope_parameters = dict(config.rope_parameters.copy())
            if self.is_sliding:
                rope_parameters["rope_theta"] = getattr(
                    config, "rope_local_base_freq", 10000.0
                )

        # KV sharing: layers in the last `num_kv_shared_layers` share KV
        # cache with earlier layers of the same type.
        kv_sharing_target_layer_name = None
        self.is_kv_shared_layer = False
        num_kv_shared_layers = getattr(config, "num_kv_shared_layers", 0)
        if num_kv_shared_layers > 0:
            first_kv_shared_layer_idx = config.num_hidden_layers - num_kv_shared_layers
            if layer_idx >= first_kv_shared_layer_idx:
                self.is_kv_shared_layer = True
                # Find the last non-shared layer of the same attention type
                prev_layers = config.layer_types[:first_kv_shared_layer_idx]
                current_layer_type = config.layer_types[layer_idx]
                kv_shared_layer_index = (
                    len(prev_layers) - 1 - prev_layers[::-1].index(current_layer_type)
                )
                if kv_shared_layer_index >= 0:
                    if ".layers." in prefix:
                        param_name_before_layers = prefix.split(".layers.")[0]
                    else:
                        raise ValueError(
                            "Unexpected prefix format for Gemma4Attention: "
                            f"'{prefix}'. Expected to contain '.layers.'."
                        )
                    kv_sharing_target_layer_name = (
                        f"{param_name_before_layers}.layers."
                        f"{kv_shared_layer_index}.self_attn.attn"
                    )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position_embeddings,
            rope_parameters=rope_parameters,
            is_neox_style=True,
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            logits_soft_cap=attn_logits_soft_cap,
            per_layer_sliding_window=sliding_window,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            prefix=f"{prefix}.attn",
        )

        # Fused QKV split + Q/K/V RMSNorm + RoPE (esimd) — gemma4 sliding only:
        #   - kernel hard-codes head_dim=256 (not the head_dim=512 full layers)
        #   - kernel does (w+1.0) RMSNorm internally (Qwen-style); we feed
        #     (w_gemma - 1) so the kernel reproduces gemma4's standard RMSNorm
        #   - V-Norm has_weight=False (weight=1) → pass zeros; kernel +1 = ones
        #   - rotary_dim: gemma4 partial_rotary_factor==1.0 → full head_dim
        #   - skipped on k_eq_v shared-KV layers (those bypass K/V norm anyway)
        self._esimd_qkv_disabled = os.environ.get(
            "DISABLE_ESIMD_QKV_FUSED", "0") == "1"
        self._esimd_qkv_eligible = (
            ESIMD_AVAILABLE
            and not self._esimd_qkv_disabled
            and self.head_dim == 256
            and not self.is_kv_shared_layer
        )
        # Lazily caches qwen-convention norm weights and a contiguous V-zeros.
        self._qkv_fused_cache: dict[str, torch.Tensor] | None = None

        # ESIMD fp8 qkv_proj GEMM fast path (replaces the qkv_proj linear with
        # esimd_gemm_fp8_pert). QKVParallelLinear is column-parallel (no
        # all_reduce), so no manual reduce is needed. Default OFF (opt-in):
        # the qkv weight read floor (~96us/layer x60 = 5.8ms) is BW-bound like
        # the dense MLP, so this is expected to be same-speed as native; kept
        # for A/B and for shapes where launch overhead dominates.
        _qn = quant_config.get_name() if quant_config is not None else ""
        self._qkv_quant = _qn
        # fp8: opt-in (BW-bound, esimd same-speed). sym_int4: default ON
        # (native sym_int4 decode is not BW-optimal; group32 esimd_gemv_int4
        # has headroom). decode-only (M==1); M>1 falls back to native.
        self._qkv_proj_esimd_enabled = ESIMD_AVAILABLE and (
            (_qn == "fp8"
             and os.environ.get("ENABLE_ESIMD_QKV_PROJ", "0") == "1")
            or (_qn == "sym_int4"
                and os.environ.get("DISABLE_ESIMD_QKV_PROJ_INT4", "0") != "1")
        )
        self._qkv_proj_esimd_ready = None
        self._qkv_proj_max_bsz = int(os.environ.get("MAX_DECODE_BSZ", "64"))

    def _probe_qkv_proj_esimd(self) -> bool:
        try:
            if self._qkv_quant == "fp8":
                w = self.qkv_proj.weight
                s = self.qkv_proj.weight_scale
                if w.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                    return False
                from custom_esimd_kernels_vllm import esimd_gemm_fp8_pert
                self._qkv_op = esimd_gemm_fp8_pert
                self._qkv_op_gemm = None
                self._qkv_decode_only = False
                n = w.shape[0]
            elif self._qkv_quant == "sym_int4":
                w = self.qkv_proj.weight_esimd
                s = self.qkv_proj.scale_esimd
                from custom_esimd_kernels_vllm import esimd_gemv_int4
                self._qkv_op = esimd_gemv_int4
                if os.environ.get("ENABLE_ESIMD_INT4_GEMM", "0") == "1":
                    from custom_esimd_kernels_vllm import esimd_gemm_int4_pgrp
                    self._qkv_op_gemm = esimd_gemm_int4_pgrp
                else:
                    self._qkv_op_gemm = None
                self._qkv_decode_only = (self._qkv_op_gemm is None)
                n = s.shape[0]
            else:
                return False
        except AttributeError:
            return False
        dev = w.device
        self._qkv_w, self._qkv_s = w, s
        self._m_qkv = torch.empty(
            self._qkv_proj_max_bsz, n, dtype=torch.float16, device=dev)
        # o_proj (RowParallel) int4 GEMV decode path. Needs manual all_reduce
        # since the esimd path bypasses o_proj.forward (reduce_results=True).
        self._oproj_esimd = False
        if self._qkv_quant == "sym_int4":
            try:
                ow = self.o_proj.weight_esimd
                os_ = self.o_proj.scale_esimd
                self._o_w, self._o_s = ow, os_
                self._m_oproj = torch.empty(
                    self._qkv_proj_max_bsz, os_.shape[0],
                    dtype=torch.float16, device=dev)
                from vllm.distributed import (
                    get_tensor_model_parallel_world_size)
                self._oproj_tp = get_tensor_model_parallel_world_size()
                self._oproj_esimd = (
                    os.environ.get("DISABLE_ESIMD_OPROJ_INT4", "0") != "1")
            except AttributeError:
                self._oproj_esimd = False
        return True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # Unified QKV path (works for both k_eq_v and standard layers).
        # For k_eq_v, K weights are loaded into both K and V slots of
        # qkv_proj, so V == K automatically.
        if self._qkv_proj_esimd_enabled:
            if self._qkv_proj_esimd_ready is None:
                self._qkv_proj_esimd_ready = self._probe_qkv_proj_esimd()
            _n = hidden_states.shape[0]
            _qblk = getattr(self, "_qkv_decode_only", False) and _n != 1
            if (
                self._qkv_proj_esimd_ready
                and not _qblk
                and hidden_states.is_contiguous()
                and hidden_states.dtype == torch.float16
                and 1 <= _n <= self._qkv_proj_max_bsz
            ):
                qkv = self._m_qkv[:_n]
                _qg = getattr(self, "_qkv_op_gemm", None)
                _op = self._qkv_op if (_n == 1 or _qg is None) else _qg
                _qkv_input = hidden_states
                if self._qkv_quant == "sym_int4":
                    _qkv_input = _pad_int4_input(hidden_states, self._qkv_w)
                _op(_qkv_input, self._qkv_w, self._qkv_s, qkv)
            else:
                qkv, _ = self.qkv_proj(hidden_states)
        else:
            qkv, _ = self.qkv_proj(hidden_states)

        if self._esimd_qkv_eligible and qkv.dtype == torch.float16:
            # Fused esimd path: split + Q/K/V RMSNorm + Q/K RoPE in one kernel.
            from custom_esimd_kernels_vllm.ops import (
                esimd_qkv_split_norm_rope_v,
            )
            n_tok = qkv.shape[0]
            dev = qkv.device
            # Lazily build qwen-convention norm weights (w_gemma - 1.0) on the
            # right device/dtype. q_norm/k_norm.weight is fp16 already.
            cache = self._qkv_fused_cache
            if cache is None or cache["wq"].device != dev:
                cache = {
                    "wq": (self.q_norm.weight.data - 1.0).contiguous(),
                    "wk": (self.k_norm.weight.data - 1.0).contiguous(),
                    # V-Norm has_weight=False → effective weight=1 → kernel
                    # input zeros (kernel computes weight+1.0).
                    "wv": torch.zeros(self.head_dim, dtype=torch.float16,
                                      device=dev),
                    # Empty gate buffer for kernel signature; never read.
                    "_gate_unused": torch.empty(
                        (1, self.q_size), dtype=torch.float16, device=dev),
                }
                self._qkv_fused_cache = cache
            # Output buffers (per-call; small)
            q = torch.empty(n_tok, self.q_size, dtype=torch.float16, device=dev)
            k = torch.empty(n_tok, self.kv_size, dtype=torch.float16, device=dev)
            v = torch.empty(n_tok, self.kv_size, dtype=torch.float16, device=dev)
            # cos_sin_cache must match qkv dtype
            cs_cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)
            esimd_qkv_split_norm_rope_v(
                qkv.contiguous(),
                q, cache["_gate_unused"], k, v,
                cache["wq"], cache["wk"], cache["wv"],
                positions.to(torch.int32),
                self.num_heads, self.num_kv_heads,
                False,                     # no attn_output_gate
                self.head_dim,             # gemma4 partial_rotary_factor=1.0
                cs_cache,
            )
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            # Q norm (always applied)
            q = q.unflatten(-1, (self.num_heads, self.head_dim))
            q = self.q_norm(q)
            q = q.flatten(-2, -1)

            if not self.is_kv_shared_layer:
                # Non-shared: apply K norm + RoPE, V norm
                k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
                k = self.k_norm(k)
                k = k.flatten(-2, -1)
                q, k = self.rotary_emb(positions, q, k)

                v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
                v = self.v_norm(v)
                v = v.flatten(-2, -1)
            else:
                # Shared: only apply RoPE to Q
                q = self.rotary_emb(positions, q, k)[0]

        attn_output = self.attn(q, k, v)
        if (
            getattr(self, "_oproj_esimd", False)
            and self._qkv_proj_esimd_ready
            and attn_output.shape[0] == 1
            and attn_output.is_contiguous()
            and attn_output.dtype == torch.float16
        ):
            from custom_esimd_kernels_vllm import esimd_gemv_int4
            output = self._m_oproj[:1]
            _oproj_input = _pad_int4_input(attn_output, self._o_w)
            esimd_gemv_int4(_oproj_input, self._o_w, self._o_s, output)
            if self._oproj_tp > 1:
                from vllm.distributed import (
                    tensor_model_parallel_all_reduce)
                output = tensor_model_parallel_all_reduce(output)
        else:
            output, _ = self.o_proj(attn_output)

        return output


class Gemma4DecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )

        layer_idx = extract_layer_index(prefix)
        self.layer_idx = layer_idx

        # Gemma4 uses different head dimensions for sliding vs full attention
        layer_type = config.layer_types[layer_idx]
        self.is_full_attention = layer_type == "full_attention"
        if self.is_full_attention:
            head_dim = getattr(config, "global_head_dim", config.head_dim)
        else:
            head_dim = config.head_dim

        # Determine if this full-attention layer uses k_eq_v
        # (laptop variant: no v_proj, K reused as V on full attention layers)
        use_k_eq_v = self.is_full_attention and getattr(
            config, "attention_k_eq_v", False
        )

        # For k_eq_v full-attention layers, use num_global_key_value_heads
        # as the KV head count when k_eq_v is enabled.
        if use_k_eq_v:
            num_kv_heads = getattr(
                config, "num_global_key_value_heads", config.num_key_value_heads
            )
        else:
            num_kv_heads = config.num_key_value_heads

        self.self_attn = Gemma4Attention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=config.max_position_embeddings,
            use_k_eq_v=use_k_eq_v,
            cache_config=cache_config,
            quant_config=quant_config,
            attn_logits_soft_cap=getattr(config, "attn_logit_softcapping", None),
            prefix=f"{prefix}.self_attn",
        )

        # Compute per-layer intermediate_size from config.
        # When use_double_wide_mlp is set, intermediate_size doubles for
        # KV-shared layers (layers >= first_kv_shared_layer_idx).
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        is_kv_shared_layer = layer_idx >= first_kv_shared_layer_idx > 0
        use_double_wide_mlp = (
            getattr(config, "use_double_wide_mlp", False) and is_kv_shared_layer
        )
        layer_intermediate_size = config.intermediate_size * (
            2 if use_double_wide_mlp else 1
        )

        self.mlp = Gemma4MLP(
            hidden_size=self.hidden_size,
            intermediate_size=layer_intermediate_size,
            hidden_activation=config.hidden_activation,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

        # Layer norms: output = norm(x) * weight
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # MoE (Mixture of Experts) — router + expert block parallel to MLP
        self.enable_moe_block = getattr(config, "enable_moe_block", False) or getattr(
            config, "use_second_mlp_block", False
        )
        self.router_uses_prenormed_input = getattr(
            config,
            "router_uses_prenormed_input",
            False,
        )
        if self.enable_moe_block:
            self.router = Gemma4Router(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.router",
            )
            self.moe = Gemma4MoE(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.moe",
            )
            self.post_feedforward_layernorm_1 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.pre_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.router = None
            self.moe = None
            self.post_feedforward_layernorm_1 = None
            self.post_feedforward_layernorm_2 = None
            self.pre_feedforward_layernorm_2 = None

        # Per-Layer Embedding (PLE) components — present in each decoder layer
        if (
            self.hidden_size_per_layer_input is not None
            and self.hidden_size_per_layer_input > 0
        ):
            # Gate: projects hidden_states → per-layer dim for gating
            self.per_layer_input_gate = ReplicatedLinear(
                self.hidden_size,
                self.hidden_size_per_layer_input,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_input_gate",
                return_bias=False,
            )
            # Projection: projects gated per-layer input back → hidden size
            self.per_layer_projection = ReplicatedLinear(
                self.hidden_size_per_layer_input,
                self.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_projection",
                return_bias=False,
            )
            # Post-PLE norm: output = norm(x) * weight
            self.post_per_layer_input_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.per_layer_input_gate = None
            self.per_layer_projection = None
            self.post_per_layer_input_norm = None

        # Layer scalar (loaded from checkpoint) — applies to ALL text layers
        self.register_buffer("layer_scalar", torch.ones(1))
        # Host-cached float copy of layer_scalar, consumed by the cross-layer
        # fused-norm fast path (prev_layer_scalar). Populated lazily OUTSIDE the
        # torch.compile/cudagraph-captured region: a `.item()` inside the
        # captured graph does a device->host sync, which is illegal during
        # cudagraph capture ("wait method cannot be used for an event
        # associated with a command graph"). See _layer_scalar_host_value().
        self._layer_scalar_host: float | None = None

    def _layer_scalar_host_value(self) -> float | None:
        """Host float copy of layer_scalar for the cross-layer fused-norm path.

        Returns None while torch.compile is tracing / cudagraph is capturing,
        so the `.item()` device->host sync never enters the compiled graph.
        Passing None there is safe: the xfuse fast path is decode (M==1) only,
        which is never the compiled/captured shape (canvas M==256)."""
        if self._layer_scalar_host is None:
            if torch.compiler.is_compiling():
                return None
            self._layer_scalar_host = float(self.layer_scalar.item())
        return self._layer_scalar_host

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        per_layer_input: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Gemma4 residual pattern:
        # 1. input_norm(x) → attn → post_attn_norm → ADD residual
        # 2. pre_ff_norm → mlp → post_ff_norm → ADD residual
        #
        # Cross-layer fused norm path: when active, the previous layer
        # returned (hidden_states=post_ff_normed, residual=residual_internal)
        # WITHOUT applying its layer_scalar (we apply it here as part of an
        # esimd kernel that fuses prev.scalar_mul + final_add + this.input_norm).
        #
        # Eligibility:
        #   - PLE off (gemma4-12B/26B/31B all have hidden_size_per_layer_input=0)
        #   - decode (n_tok==1)
        #   - residual is a tensor (i.e. not the very first layer of the model)
        #   - prev_layer_scalar provided in kwargs by _run_decoder_layers
        prev_scalar = kwargs.pop("prev_layer_scalar", None)
        _xfuse = (
            ESIMD_AVAILABLE
            and not disable_esimd_norm()
            and per_layer_input is None
            and self.per_layer_input_gate is None
            and hidden_states.shape[0] == 1
            and residual is not None
            and prev_scalar is not None
            and os.environ.get("DISABLE_GEMMA4_XFUSE", "0") != "1"
        )

        if _xfuse:
            # Fuse prev.scalar_mul + final_add + this.input_layernorm in one
            # esimd kernel call. After this:
            #   residual ← (post_ff_normed_prev + residual_internal_prev) * prev_scalar
            #            = original-equivalent layer-N output (entry hs_N+1)
            #   hidden_states ← input_norm(residual)
            esimd_fused_scaled_add_rms_norm(
                hidden_states, residual,
                self.input_layernorm.weight.data,
                self.input_layernorm.variance_epsilon,
                prev_scalar,
            )
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(residual)

        hidden_states = _dg_prof_section("attn", lambda: self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            **kwargs,
        ))

        # Fused (post_attn_norm × w1 → add to residual → pre_ff_norm × w2) in
        # one esimd kernel, replacing 2 launches (esimd_rms_norm +
        # esimd_fused_add_rms_norm). Same pattern as the MoE-output
        # esimd_norm_add_norm fuse (h2_raw → norm_w1 → add_to_h1 → norm_w2).
        _fused_attn_out = (
            ESIMD_AVAILABLE
            and not disable_esimd_norm()
            and hidden_states.shape[0] == 1
            and hidden_states.is_contiguous()
            and residual is not None
            and residual.is_contiguous()
            and hidden_states.dtype == torch.float16
            and self.post_attention_layernorm.weight.dtype == torch.float16
            and self.pre_feedforward_layernorm.weight.dtype == torch.float16
            and os.environ.get("DISABLE_GEMMA4_FUSED_ATTN_OUT", "0") != "1"
        )
        if _fused_attn_out:
            from custom_esimd_kernels_vllm import esimd_norm_add_norm
            if not hasattr(self, "_fused_attn_out_buf"):
                self._fused_attn_out_buf = torch.empty_like(hidden_states)
            esimd_norm_add_norm(
                hidden_states, residual,
                self.post_attention_layernorm.weight.data,
                self.pre_feedforward_layernorm.weight.data,
                self._fused_attn_out_buf,
                self.post_attention_layernorm.variance_epsilon,
                self.pre_feedforward_layernorm.variance_epsilon,
            )
            # residual is now (post_attn_normed + old_residual) in-place;
            # _fused_attn_out_buf is rms_norm(residual_new) * pre_ff_norm.w
            hidden_states = self._fused_attn_out_buf
        else:
            hidden_states = _esimd_rms_norm_or_fallback(
                self.post_attention_layernorm, hidden_states)
            if (
                ESIMD_AVAILABLE
                and not disable_esimd_norm()
                and hidden_states.shape[0] == 1
            ):
                esimd_fused_add_rms_norm(
                    hidden_states, residual,
                    self.pre_feedforward_layernorm.weight.data,
                    self.pre_feedforward_layernorm.variance_epsilon)
            else:
                hidden_states = hidden_states + residual
                residual = hidden_states
                hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = _dg_prof_section("mlp", lambda: self.mlp(hidden_states))

        if self.enable_moe_block:
            hidden_states_1 = _esimd_rms_norm_or_fallback(
                self.post_feedforward_layernorm_1, hidden_states)

            # Router and MoE experts see the residual (pre-MLP state),
            # matching the HF transformers forward path.
            #
            # Fast path: a single esimd_norm_gemv_norm_fp16 kernel computes
            #   - router_logits = ((residual / rms) * scale_with_root) @ proj_w^T
            #   - hidden_states_2 = (residual / rms) * pre_feedforward_layernorm_2.weight
            # sharing the rms reduction. This replaces 3 launches
            # (esimd_rms_norm + esimd_gemv_fp16 + esimd_rms_norm) with one.
            router = self.router
            _fused_router = (
                ESIMD_AVAILABLE
                and not disable_esimd_norm()
                and residual is not None
                and residual.shape[0] == 1
                and residual.is_contiguous()
                and residual.dtype == torch.float16
                and router is not None
                and not getattr(router, "_disable_fast_router", False)
                and router.proj.weight.dtype == torch.float16
                and router.proj.weight.is_contiguous()
                and self.pre_feedforward_layernorm_2.weight.dtype == torch.float16
                and os.environ.get("DISABLE_GEMMA4_FUSED_ROUTER", "0") != "1"
            )
            if _fused_router:
                if not hasattr(router, "_scale_with_root"):
                    router._scale_with_root = (
                        router.scale.data * router.root_size
                    ).to(residual.dtype).contiguous()
                if not hasattr(router, "_router_logits_buf"):
                    n_experts = router.proj.weight.shape[0]
                    router._router_logits_buf = torch.empty(
                        1, n_experts, dtype=torch.float16, device=residual.device)
                if not hasattr(self, "_moe_input_buf"):
                    self._moe_input_buf = torch.empty(
                        1, residual.shape[-1],
                        dtype=torch.float16, device=residual.device)
                from custom_esimd_kernels_vllm import esimd_norm_gemv_norm_fp16
                esimd_norm_gemv_norm_fp16(
                    residual,
                    router._scale_with_root,
                    router.proj.weight,
                    self.pre_feedforward_layernorm_2.weight.data,
                    router._router_logits_buf,
                    self._moe_input_buf,
                    self.pre_feedforward_layernorm_2.variance_epsilon,
                )
                router_logits = router._router_logits_buf
                hidden_states_2 = self._moe_input_buf
            else:
                hidden_states_2 = _esimd_rms_norm_or_fallback(
                    self.pre_feedforward_layernorm_2, residual)
                # DiffusionGemma feeds the residual (router_uses_prenormed_input
                # =False); a True variant routes the pre-normed input instead.
                if getattr(self, "router_uses_prenormed_input", False):
                    router_logits = self.router(hidden_states_2)
                else:
                    router_logits = self.router(residual)
            hidden_states_2 = _dg_prof_section(
                "moe", lambda: self.moe(hidden_states_2, router_logits))

            # Fused (post_ff_norm_2 × w1 → add to h1 → post_ff_norm × w2) in
            # one esimd kernel:
            #   hidden_states_1 ← h2_normed_w1 + hidden_states_1   (in-place)
            #   out             = rms_norm(hidden_states_1) × post_ff_norm.w
            # Replaces 2 launches (esimd_rms_norm + esimd_fused_add_rms_norm).
            _fused_h2_path = (
                ESIMD_AVAILABLE
                and not disable_esimd_norm()
                and hidden_states_2.shape[0] == 1
                and hidden_states_1.is_contiguous()
                and hidden_states_2.is_contiguous()
                and hidden_states_2.dtype == torch.float16
                and self.post_feedforward_layernorm_2.weight.dtype == torch.float16
                and self.post_feedforward_layernorm.weight.dtype == torch.float16
                and os.environ.get("DISABLE_GEMMA4_FUSED_H2", "0") != "1"
            )
            if _fused_h2_path:
                from custom_esimd_kernels_vllm import esimd_norm_add_norm
                if not hasattr(self, "_fused_h2_out_buf"):
                    self._fused_h2_out_buf = torch.empty_like(hidden_states_2)
                esimd_norm_add_norm(
                    hidden_states_2,
                    hidden_states_1,
                    self.post_feedforward_layernorm_2.weight.data,
                    self.post_feedforward_layernorm.weight.data,
                    self._fused_h2_out_buf,
                    self.post_feedforward_layernorm_2.variance_epsilon,
                    self.post_feedforward_layernorm.variance_epsilon,
                )
                hidden_states = self._fused_h2_out_buf
            else:
                hidden_states_2 = _esimd_rms_norm_or_fallback(
                    self.post_feedforward_layernorm_2, hidden_states_2)
                if (
                    ESIMD_AVAILABLE
                    and not disable_esimd_norm()
                    and hidden_states_2.shape[0] == 1
                    and hidden_states_1.is_contiguous()
                    and hidden_states_2.is_contiguous()
                ):
                    esimd_fused_add_rms_norm(
                        hidden_states_2, hidden_states_1,
                        self.post_feedforward_layernorm.weight.data,
                        self.post_feedforward_layernorm.variance_epsilon)
                    hidden_states = hidden_states_2
                else:
                    hidden_states = hidden_states_1 + hidden_states_2
                    hidden_states = self.post_feedforward_layernorm(hidden_states)
        else:
            hidden_states = self.post_feedforward_layernorm(hidden_states)

        if _xfuse:
            # Defer final_add + scalar_mul to the next layer's input_norm
            # via esimd_fused_scaled_add_rms_norm. residual still holds the
            # layer-internal residual (post_attn_normed + entry_hs); the next
            # layer will compute (hidden_states + residual) * self.layer_scalar
            # in a single kernel call.
            return hidden_states, residual

        hidden_states = hidden_states + residual

        # Apply PLE (Per-Layer Embedding) if configured
        if per_layer_input is not None and self.per_layer_input_gate is not None:
            gate = self.per_layer_input_gate(hidden_states)
            gate = torch.nn.functional.gelu(gate, approximate="tanh")
            gated_per_layer = gate * per_layer_input
            per_layer_contribution = self.per_layer_projection(gated_per_layer)
            per_layer_contribution = self.post_per_layer_input_norm(
                per_layer_contribution
            )
            hidden_states = hidden_states + per_layer_contribution

        # Apply layer scalar for full-attention layers
        # Apply per-layer scalar (all text layers)
        hidden_states = hidden_states * self.layer_scalar

        return hidden_states, None


def _run_decoder_layers(
    decoder_layers: list[Gemma4DecoderLayer],
    layer_idx_start: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    per_layer_inputs: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Run a slice of decoder layers with PLE extraction."""
    residual = None
    prev_layer_scalar = None
    for idx, layer in enumerate(decoder_layers):
        layer_idx = idx + layer_idx_start
        layer_per_input = (
            per_layer_inputs[:, layer_idx, :] if per_layer_inputs is not None else None
        )
        hidden_states, residual = layer(
            positions,
            hidden_states,
            residual,
            per_layer_input=layer_per_input,
            prev_layer_scalar=prev_layer_scalar,
            **kwargs,
        )
        prev_layer_scalar = layer._layer_scalar_host_value()
    # After the last layer in xfuse mode, the deferred (hidden_states +
    # residual) * last_layer_scalar must still be applied; do it here so
    # downstream model code sees the same final hidden as the non-xfuse path.
    if residual is not None and prev_layer_scalar is not None:
        # The cross-layer fast path stops returning None for residual only
        # when xfuse was active inside the layer. Apply the deferred ops.
        hidden_states = (hidden_states + residual) * prev_layer_scalar
    return hidden_states


@support_torch_compile(
    enable_if=lambda vllm_config: vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4SelfDecoderLayers(nn.Module):
    """Compiled wrapper: embedding + non-KV-shared layers (YOCO first half).

    Owns the embedding and PLE modules so they are inside the compiled
    graph. Gemma4Model delegates embedding methods here.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layers: list[Gemma4DecoderLayer],
        layer_idx_start: int,
        embed_tokens: VocabParallelEmbedding,
        normalizer: torch.Tensor,
        embed_tokens_per_layer: VocabParallelEmbedding | None,
        embed_scale_per_layer: torch.Tensor | None,
        per_layer_model_projection: ColumnParallelLinear | None,
        per_layer_projection_norm: RMSNorm | None,
        per_layer_input_scale: torch.Tensor | None,
        per_layer_projection_scale: torch.Tensor | None,
    ):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.layer_idx_start = layer_idx_start

        config = _get_text_config(vllm_config.model_config.hf_config)
        self.config = config
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )
        self.vocab_size_per_layer_input = getattr(
            config, "vocab_size_per_layer_input", config.vocab_size
        )

        # Shared references to modules owned by Gemma4Model — must be
        # inside this nn.Module so torch.compile captures them.
        self.embed_tokens = embed_tokens
        self.normalizer = normalizer
        self.embed_tokens_per_layer = embed_tokens_per_layer
        self.embed_scale_per_layer = embed_scale_per_layer
        self.per_layer_model_projection = per_layer_model_projection
        self.per_layer_projection_norm = per_layer_projection_norm
        self.per_layer_input_scale = per_layer_input_scale
        self.per_layer_projection_scale = per_layer_projection_scale

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids) * self.normalizer

    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Get per-layer embeddings from embed_tokens_per_layer.

        Returns:
            Per-layer embeddings (num_tokens, num_layers,
            hidden_size_per_layer_input)
        """
        if self.embed_tokens_per_layer is None:
            return None
        per_layer_inputs_mask = torch.logical_and(
            input_ids >= 0,
            input_ids < self.vocab_size_per_layer_input,
        )
        per_layer_inputs_tokens = torch.where(
            per_layer_inputs_mask, input_ids, torch.zeros_like(input_ids)
        )
        per_layer_embeds = self.embed_tokens_per_layer(per_layer_inputs_tokens)
        per_layer_embeds = per_layer_embeds * self.embed_scale_per_layer
        return per_layer_embeds.reshape(
            *input_ids.shape,
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Project inputs_embeds and combine with per_layer_inputs.

        Steps:
        1. Project inputs_embeds: hidden_size → total_ple_dim
        2. Scale by hidden_size^{-0.5}
        3. Reshape to (num_tokens, num_layers, per_layer_dim)
        4. Normalize with per_layer_projection_norm
        5. Combine: (projection + per_layer_inputs) * 1/sqrt(2)
        """
        if self.per_layer_model_projection is None:
            return None
        per_layer_projection = self.per_layer_model_projection(inputs_embeds)
        per_layer_projection = per_layer_projection * self.per_layer_projection_scale
        per_layer_projection = per_layer_projection.reshape(
            *inputs_embeds.shape[:-1],
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        per_layer_projection = self.per_layer_projection_norm(per_layer_projection)
        if per_layer_inputs is None:
            return per_layer_projection
        return (per_layer_projection + per_layer_inputs) * self.per_layer_input_scale

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
            per_layer_inputs = self.project_per_layer_inputs(
                hidden_states, per_layer_inputs
            )
        else:
            hidden_states = self.embed_input_ids(input_ids)
            per_layer_embeds = self.get_per_layer_inputs(input_ids)
            per_layer_inputs = self.project_per_layer_inputs(
                hidden_states, per_layer_embeds
            )

        hidden_states = _run_decoder_layers(
            self.decoder_layers,
            self.layer_idx_start,
            positions,
            hidden_states,
            per_layer_inputs,
            **kwargs,
        )
        return hidden_states, per_layer_inputs


@support_torch_compile(
    enable_if=lambda vllm_config: vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4CrossDecoderLayers(nn.Module):
    """Cross-decoder layers (YOCO second half, KV-shared)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layers: list[Gemma4DecoderLayer],
        layer_idx_start: int,
    ):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.layer_idx_start = layer_idx_start

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return _run_decoder_layers(
            self.decoder_layers,
            self.layer_idx_start,
            positions,
            hidden_states,
            per_layer_inputs,
            **kwargs,
        )


@support_torch_compile(
    enable_if=lambda vllm_config: not vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4Model(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = _get_text_config(vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config

        # PLE config values (default to 0 if not present — disables PLE)
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )
        self.vocab_size_per_layer_input = getattr(
            config, "vocab_size_per_layer_input", config.vocab_size
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        # Per-Layer Embedding (PLE) components
        if (
            self.hidden_size_per_layer_input is not None
            and self.hidden_size_per_layer_input > 0
        ):
            total_ple_dim = self.hidden_size_per_layer_input * config.num_hidden_layers
            self.embed_tokens_per_layer = VocabParallelEmbedding(
                self.vocab_size_per_layer_input,
                total_ple_dim,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens_per_layer",
            )
            # Scaled embedding factor (from config, not hardcoded)
            # Register as buffer so it moves to GPU with the model
            # and interacts correctly with torch.compile AOT caching.
            self.register_buffer(
                "embed_scale_per_layer",
                torch.tensor(self.hidden_size_per_layer_input**0.5),
                persistent=False,
            )
            # Projection: hidden_size → total_ple_dim
            # ColumnParallelLinear with gather_output=True
            self.per_layer_model_projection = ColumnParallelLinear(
                config.hidden_size,
                total_ple_dim,
                bias=False,
                gather_output=True,
                return_bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_model_projection",
            )
            # PLE projection norm: output = norm(x) * weight
            self.per_layer_projection_norm = RMSNorm(
                self.hidden_size_per_layer_input,
                eps=config.rms_norm_eps,
            )
            # Scale factor for combining projection + per_layer_inputs
            # Register as buffer so it moves to GPU with the model
            # and interacts correctly with torch.compile AOT caching.
            self.register_buffer(
                "per_layer_input_scale",
                torch.rsqrt(torch.tensor(2.0)),
                persistent=False,
            )
            # Scaled projection: multiply output by hidden_size**-0.5.
            # Register as buffer for GPU placement and torch.compile.
            self.register_buffer(
                "per_layer_projection_scale",
                torch.tensor(config.hidden_size**-0.5),
                persistent=False,
            )
        else:
            self.embed_tokens_per_layer = None
            self.embed_scale_per_layer = None
            self.per_layer_model_projection = None
            self.per_layer_projection_norm = None
            self.per_layer_input_scale = None
            self.per_layer_projection_scale = None

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Gemma4DecoderLayer(
                config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        # Final norm: output = norm(x) * weight
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Embedding scale = sqrt(hidden_size)
        # Downcast to model dtype (bfloat16 etc.) for numerical parity
        self.register_buffer(
            "normalizer",
            torch.tensor(config.hidden_size**0.5),
            persistent=False,
        )

        # --- You Only Cache Once (YOCO) split for fast prefill ---
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )

        from vllm.compilation.backends import set_model_tag

        # Layers 0..(K-1) are self-decoder layers in YOCO
        with set_model_tag("self_decoder"):
            self.self_decoder = Gemma4SelfDecoderLayers(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_decoder",
                decoder_layers=self.layers[:first_kv_shared_layer_idx],
                layer_idx_start=0,
                embed_tokens=self.embed_tokens,
                normalizer=self.normalizer,
                embed_tokens_per_layer=getattr(self, "embed_tokens_per_layer", None),
                embed_scale_per_layer=getattr(self, "embed_scale_per_layer", None),
                per_layer_model_projection=getattr(
                    self, "per_layer_model_projection", None
                ),
                per_layer_projection_norm=getattr(
                    self, "per_layer_projection_norm", None
                ),
                per_layer_input_scale=getattr(self, "per_layer_input_scale", None),
                per_layer_projection_scale=getattr(
                    self, "per_layer_projection_scale", None
                ),
            )
        # Layers K..(N-1) are cross-decoder layers in YOCO
        with set_model_tag("cross_decoder"):
            self.cross_decoder = Gemma4CrossDecoderLayers(
                vllm_config=vllm_config,
                prefix=f"{prefix}.cross_decoder",
                decoder_layers=self.layers[first_kv_shared_layer_idx:],
                layer_idx_start=first_kv_shared_layer_idx,
            )

        self.fast_prefill_enabled = cache_config.kv_sharing_fast_prefill

        if self.fast_prefill_enabled:
            # Allocate static buffers for CUDAGraph
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            device = next(self.parameters()).device
            self.positions = torch.zeros(
                max_num_tokens, dtype=torch.int64, device=device
            )
            self.hidden_states = torch.zeros(
                (max_num_tokens, config.hidden_size),
                dtype=self.embed_tokens.weight.dtype,
                device=device,
            )
            if (
                self.hidden_size_per_layer_input
                and self.hidden_size_per_layer_input > 0
            ):
                self.per_layer_inputs = torch.zeros(
                    (
                        max_num_tokens,
                        config.num_hidden_layers,
                        self.hidden_size_per_layer_input,
                    ),
                    dtype=self.embed_tokens.weight.dtype,
                    device=device,
                )
            else:
                self.per_layer_inputs = None

        # Custom factory that includes per_layer_inputs for PLE-enabled PP.
        # per_layer_inputs has shape (batch, num_layers, per_layer_dim),
        # which differs from the standard (batch, hidden_size) shape,
        # so we can't use the default factory.
        ple_dim = self.hidden_size_per_layer_input
        num_layers = config.num_hidden_layers
        hidden_size = config.hidden_size

        def _make_empty_intermediate_tensors(
            batch_size: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> IntermediateTensors:
            tensors: dict[str, torch.Tensor] = {
                "hidden_states": torch.zeros(
                    (batch_size, hidden_size),
                    dtype=dtype,
                    device=device,
                ),
            }
            if ple_dim and ple_dim > 0:
                tensors["per_layer_inputs"] = torch.zeros(
                    (batch_size, num_layers, ple_dim),
                    dtype=dtype,
                    device=device,
                )
            return IntermediateTensors(tensors)

        self.make_empty_intermediate_tensors = _make_empty_intermediate_tensors

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.self_decoder.embed_input_ids(input_ids)

    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Get per-layer embeddings from embed_tokens_per_layer.

        Returns:
            Per-layer embeddings (num_tokens, num_layers,
            hidden_size_per_layer_input)
        """
        return self.self_decoder.get_per_layer_inputs(input_ids)

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Project inputs_embeds and combine with per_layer_inputs.

        Steps:
        1. Project inputs_embeds: hidden_size → total_ple_dim
        2. Scale by hidden_size^{-0.5}
        3. Reshape to (num_tokens, num_layers, per_layer_dim)
        4. Normalize with per_layer_projection_norm
        5. Combine: (projection + per_layer_inputs) * 1/sqrt(2)
        """
        return self.self_decoder.project_per_layer_inputs(
            inputs_embeds, per_layer_inputs
        )

    def fast_prefill_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        logits_indices_padded, num_logits_indices = None, None
        attn_metadata = get_forward_context().attn_metadata

        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)
            layer_attn_metadata = attn_metadata[
                self.layers[-1].self_attn.attn.layer_name
            ]
            if isinstance(layer_attn_metadata, KVSharingFastPrefillMetadata):
                logits_indices_padded = layer_attn_metadata.logits_indices_padded
                num_logits_indices = layer_attn_metadata.num_logits_indices

        batch_size = positions.size(0)
        self.positions[:batch_size].copy_(positions)
        self_decoder_hidden_states, per_layer_inputs = self.self_decoder(
            input_ids=input_ids,
            positions=self.positions[:batch_size],
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            **kwargs,
        )

        if logits_indices_padded is None:
            logits_indices_padded = torch.arange(
                batch_size,
                dtype=positions.dtype,
                device=positions.device,
            )

        # NOTE: Keep .clone() until fix in
        # https://github.com/vllm-project/vllm/pull/22282
        hidden_states = self_decoder_hidden_states.clone()

        num_padded = logits_indices_padded.size(0)
        self.positions[:num_padded].copy_(positions[logits_indices_padded])
        self.hidden_states[:num_padded].copy_(
            self_decoder_hidden_states[logits_indices_padded]
        )
        if self.per_layer_inputs is not None and per_layer_inputs is not None:
            self.per_layer_inputs[:num_padded].copy_(
                per_layer_inputs[logits_indices_padded]
            )

        # Update batch_descriptor so the cross-decoder's piecewise
        # CUDAGraphWrapper dispatches to the correct (reduced) batch size.
        forward_context = get_forward_context()
        orig_batch_desc = forward_context.batch_descriptor
        if orig_batch_desc is not None:
            forward_context.batch_descriptor = replace(
                orig_batch_desc, num_tokens=num_padded
            )

        cross_per_layer = (
            self.per_layer_inputs[:num_padded]
            if self.per_layer_inputs is not None
            else None
        )
        cross_hidden_states = self.cross_decoder(
            self.positions[:num_padded],
            self.hidden_states[:num_padded],
            cross_per_layer,
            **kwargs,
        )

        # Restore the original batch_descriptor
        forward_context.batch_descriptor = orig_batch_desc

        if num_logits_indices is not None:
            assert num_logits_indices > 0
            hidden_states[logits_indices_padded[:num_logits_indices]] = (
                cross_hidden_states[:num_logits_indices]
            )
        else:
            hidden_states = cross_hidden_states

        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.fast_prefill_enabled:
            hidden_states = self.fast_prefill_forward(
                input_ids,
                positions,
                inputs_embeds,
                per_layer_inputs,
                **kwargs,
            )
            hidden_states = self.norm(hidden_states)
            return hidden_states

        # Normal (non-fast-prefill) path with PP support
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
                # When called from the multimodal wrapper, raw PLE
                # embeddings are pre-computed and passed explicitly.
                # Project them through per_layer_model_projection.
                per_layer_inputs = self.project_per_layer_inputs(
                    hidden_states, per_layer_inputs
                )
            else:
                hidden_states = self.embed_input_ids(input_ids)
                # Compute per-layer inputs for PLE
                per_layer_embeds = self.get_per_layer_inputs(input_ids)
                per_layer_inputs = self.project_per_layer_inputs(
                    hidden_states, per_layer_embeds
                )
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            if per_layer_inputs is not None:
                per_layer_inputs = intermediate_tensors["per_layer_inputs"]
        residual = None
        prev_layer_scalar = None
        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            # Extract the per-layer embedding for this specific layer
            if per_layer_inputs is not None:
                actual_layer_idx = self.start_layer + layer_idx
                layer_per_input = per_layer_inputs[
                    :, actual_layer_idx, :
                ]  # (num_tokens, per_layer_dim)
            else:
                layer_per_input = None
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                per_layer_input=layer_per_input,
                prev_layer_scalar=prev_layer_scalar,
                **kwargs,
            )
            prev_layer_scalar = layer._layer_scalar_host_value()
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )
        if not get_pp_group().is_last_rank:
            tensors: dict[str, torch.Tensor] = {
                "hidden_states": hidden_states,
            }
            if per_layer_inputs is not None:
                tensors["per_layer_inputs"] = per_layer_inputs
            return IntermediateTensors(tensors)
        # Gemma4 incorporates residual into hidden_states directly
        # Apply norm without residual fusion when possible.
        if residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            # If the last layer ran in xfuse mode, residual is the layer-internal
            # residual_internal and `hidden_states` is post_ff_normed (no scalar
            # applied yet). Apply the deferred scalar_mul + final_add here so the
            # final RMSNorm sees the same value as the non-xfuse path.
            if prev_layer_scalar is not None:
                hidden_states = (hidden_states + residual) * prev_layer_scalar
                hidden_states = self.norm(hidden_states)
            else:
                hidden_states, _ = self.norm(hidden_states, residual)

        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # MoE expert weight mapping: checkpoint can have either:
        #   1. 3D packed tensors (exploded in _weight_iterator to per-expert 2D)
        #   2. Already per-expert 2D weights (if quantized)
        # Map to FusedMoE parameters:
        #   moe.experts.{id}.gate_proj → FusedMoE w1 (shard of w13)
        #   moe.experts.{id}.up_proj   → FusedMoE w3 (shard of w13)
        #   moe.experts.{id}.down_proj → FusedMoE w2
        num_experts = getattr(self.config, "num_experts", None) or 0
        # Strategy A: dot-separated suffix
        # (standard AWQ/GPTQ e.g. .qweight, .scales, .weight)
        dot_suffix_expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=num_experts,
        )
        # Strategy B: underscore-separated suffix
        # (CompressedTensors-format AWQ/W4A16 _packed, _scale)
        underscore_suffix_expert_params_mapping = [
            (
                f"{param_name}weight_",
                f"{weight_name.rstrip('.')}_",
                expert_id,
                shard_id,
            )
            for (
                param_name,
                weight_name,
                expert_id,
                shard_id,
            ) in dot_suffix_expert_params_mapping
        ]
        expert_params_mapping = (
            dot_suffix_expert_params_mapping + underscore_suffix_expert_params_mapping
        )
        params_dict = dict(self.named_parameters())
        # Include buffers (e.g. layer_scalar) so they can be loaded too
        params_dict.update(dict(self.named_buffers()))
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                loaded_weight = loaded_weight[0]
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue

            if name.endswith((".k_scale", ".v_scale", ".q_scale", ".prob_scale")):
                remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                if remapped_name is not None and remapped_name in params_dict:
                    param = params_dict[remapped_name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(remapped_name)
                    continue

            for param_name, shard_name, shard_id in stacked_params_mapping:
                if shard_name not in name:
                    continue
                stacked_name = name.replace(shard_name, param_name)
                # k_eq_v layers use separate q_proj/k_proj instead of
                # packed qkv_proj. If the stacked param doesn't exist,
                # skip this mapping and fall through to direct load.
                if stacked_name not in params_dict:
                    continue
                if is_pp_missing_parameter(stacked_name, self):
                    continue
                param = params_dict[stacked_name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(stacked_name)
                break
            else:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    shard_id,
                ) in expert_params_mapping:
                    # Match both:
                    #  - Bare weights: "experts.0.down_proj" (from 3D explosion)
                    #  - With suffix: "experts.0.down_proj.weight_scale" (2D quantized)
                    # weight_name has trailing dot, so check with and without it
                    weight_name_base = weight_name.rstrip(".")
                    if weight_name in name:
                        # Has suffix (e.g., .weight_scale)
                        moe_name = name.replace(weight_name, param_name)
                    elif name.endswith(weight_name_base):
                        # Bare weight (no suffix)
                        moe_name = name.replace(
                            weight_name_base, param_name.rstrip("_") + "_weight"
                        )
                    else:
                        continue
                    if moe_name not in params_dict:
                        continue
                    if is_pp_missing_parameter(moe_name, self):
                        continue
                    param = params_dict[moe_name]
                    # Expert weights are already in the correct
                    # orientation for FusedMoE after _weight_iterator:
                    #   gate/up: [I, H] → w1/w3 expects [I, H]
                    #   down:    [H, I] → w2 expects [H, I]
                    # Scales and other quantization params may be 1D or scalar.
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        moe_name,  # Pass mapped name (handles both weights and scales)
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    loaded_params.add(moe_name)
                    break
                else:
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)

        return loaded_params


class Gemma4ForCausalLM(
    nn.Module, SupportsLoRA, SupportsPP, MixtureOfExperts, SupportsEagle3
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            # Gemma4ForConditionalGeneration already loads the text stack
            # from `model.language_model.*`. We reuse that same checkpoint
            # and adapter naming for the text-only Gemma4ForCausalLM path,
            # so LoRA keys from the conditional wrapper map onto `model.*`.
            "model.language_model.": "model.",
        },
        orig_to_new_substr={
            # Gemma4ForConditionalGeneration names MoE adapter targets under
            # `...moe.experts.*`, while the text-only model exposes them
            # under `...moe.*`.
            ".moe.experts.gate_up_proj": ".moe.gate_up_proj",
            ".moe.experts.down_proj": ".moe.down_proj",
        },
    )
    # Note: qkv_proj packing applies to non-k_eq_v layers (sliding
    # attention and full attention without k_eq_v). k_eq_v layers use
    # separate q_proj + k_proj without packing.
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = _get_text_config(vllm_config.model_config.hf_config)
        quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = Gemma4Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(
            config.vocab_size,
            soft_cap=getattr(config, "final_logit_softcapping", None),
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # --- MixtureOfExperts protocol ---
        self.expert_weights: list[list[torch.Tensor]] = []
        self.moe_layers: list[nn.Module] = []
        example_moe: Gemma4MoE | None = None

        for layer in self.model.layers:
            if hasattr(layer, "moe") and isinstance(layer.moe, Gemma4MoE):
                example_moe = layer.moe
                self.moe_layers.append(layer.moe.experts)

        self.num_moe_layers = len(self.moe_layers)

        if example_moe is not None:
            self.num_logical_experts = example_moe.num_experts
            self.num_physical_experts = example_moe.num_experts
            self.num_local_physical_experts = example_moe.num_experts
            self.num_routed_experts = example_moe.num_experts
        else:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0

        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_redundant_experts = 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
            num_redundant_experts=self.num_redundant_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Checkpoint weight names use "language_model." prefix (from the
        # Gemma4ForConditionalGeneration wrapper). Strip it to map to our
        # model tree which is just "model.*".
        def _weight_iterator():
            use_k_eq_v = getattr(self.config, "attention_k_eq_v", False)
            # Build set of k_eq_v layer indices (full_attention layers
            # when attention_k_eq_v is enabled). These layers have k_proj
            # but no v_proj in checkpoint — we duplicate k_proj as v_proj.
            k_eq_v_layer_indices: set[int] = set()
            if use_k_eq_v:
                for idx, lt in enumerate(self.config.layer_types):
                    if lt == "full_attention":
                        k_eq_v_layer_indices.add(idx)

            for name, weight in weights:
                # Remap "language_model." → "" to match our model tree.
                # Checkpoint: model.language_model.layers.X.*
                # Our model:  model.layers.X.*
                name = name.replace("language_model.", "")

                # Remap new HF checkpoint naming to internal vLLM
                # naming: HF moved per_expert_scale to router and
                # renamed moe → experts in the MoE block.
                name = name.replace(
                    ".router.per_expert_scale",
                    ".moe.per_expert_scale",
                )
                if ".experts.gate_up_proj" in name:
                    name = name.replace(
                        ".experts.gate_up_proj",
                        ".moe.gate_up_proj",
                    )
                elif ".experts.down_proj" in name:
                    name = name.replace(
                        ".experts.down_proj",
                        ".moe.down_proj",
                    )

                # Remap individual 2D expert weights:
                # .experts.{id}.{proj} → .moe.experts.{id}.{proj}
                # (This handles per-expert 2D quantized weights)
                name = _remap_gemma4_expert_weight_name(name)

                # MoE expert weights: checkpoint stores as 3D packed
                # tensors.  Explode into per-expert 2D weights for
                # FusedMoE weight_loader.
                #
                # Checkpoint format:
                #   moe.gate_up_proj: [E, 2*I, H]  (fused gate + up)
                #   moe.down_proj:    [E, H, I]
                #
                # FusedMoE expects per-expert:
                #   w1 (gate): [I, H]   — first half of gate_up
                #   w3 (up):   [I, H]   — second half of gate_up
                #   w2 (down): [H, I]   — as-is from checkpoint
                #
                # No transpose needed: checkpoint orientation already
                # matches FusedMoE's expected layout.
                if "moe.gate_up_proj" in name and weight.dim() == 3:
                    num_experts = weight.size(0)
                    intermediate_size = weight.size(1) // 2
                    for expert_id in range(num_experts):
                        gate_weight = weight[expert_id, :intermediate_size, :]
                        up_weight = weight[expert_id, intermediate_size:, :]
                        base = name.replace("moe.", f"moe.experts.{expert_id}.")
                        yield base.replace("gate_up_proj", "gate_proj"), gate_weight
                        yield base.replace("gate_up_proj", "up_proj"), up_weight
                    continue

                if "moe.down_proj" in name and weight.dim() == 3:
                    num_experts = weight.size(0)
                    for expert_id in range(num_experts):
                        expert_name = name.replace("moe.", f"moe.experts.{expert_id}.")
                        yield expert_name, weight[expert_id]
                    continue

                # k_eq_v layers: checkpoint has k_proj but no v_proj.
                # QKVParallelLinear expects both, so duplicate k_proj
                # as v_proj so V gets identical weights to K.
                # ONLY for full_attention layers — sliding layers have
                # their own real v_proj weights.
                if "self_attn.k_proj" in name and k_eq_v_layer_indices:
                    m = re.search(r"layers\.(\d+)\.", name)
                    if m and int(m.group(1)) in k_eq_v_layer_indices:
                        yield name, weight
                        yield name.replace("k_proj", "v_proj"), weight.clone()
                        continue

                yield name, weight

        # Skip multimodal weights — handled by the multimodal wrapper.
        # Also skip lm_head when weights are tied.
        skip = [
            "audio_tower.",
            "vision_tower.",
            "embed_audio.",
            "embed_vision.",
        ]
        if self.config.tie_word_embeddings:
            skip.append("lm_head.")

        loader = AutoWeightsLoader(self, skip_substrs=skip)
        return loader.load_weights(_weight_iterator())
