# SPDX-License-Identifier: Apache-2.0
# vLLM XPU port of MuseGlimmer (day0 model).
#
# Architecture (dense decoder, no MoE; vision skipped in this v1 port):
#   - GQA (num_heads=32, num_kv_heads=2, head_dim=128)
#   - iRoPE: NoPE every N layers (config.no_rope_layers, 1=RoPE 0=NoPE)
#   - Hybrid attention pattern: 3 sliding-window (2048) + 1 full, via
#     config.layer_types = "sliding_attention" | "full_attention"
#     (sliding layers are the RoPE layers; full layers are the NoPE layers)
#   - QK-norm: parameterless RMSNorm on head_dim, then Q scaled by
#     qk_scale_factor / sqrt(head_dim). vLLM Attention receives scale=1.0
#     (already folded into q), and K is un-scaled.
#   - Attention output gate: out = sigmoid(og_proj(x)) * attn_out
#   - Norms:
#       MuseGlimmerRMSNorm       (offset from 1: w+1) -> reuse GemmaRMSNorm
#       MuseGlimmerFinalRMSNorm  (weight is scale)     -> reuse RMSNorm(has_weight=True)
#       MuseGlimmerScalelessRMSNorm                    -> reuse RMSNorm(has_weight=False)
#   - normalize_tok_embeddings: RMSNorm(no weight) on embed output
#   - Final logits: temp * tanh(logits * output_multiplier / temp)
#     -> LogitsProcessor(soft_cap = temp / output_multiplier, scale=1)
#     which produces  soft_cap * tanh(logits / soft_cap)
#     = (temp/mul) * tanh(logits * mul / temp). To match MuseGlimmer, we must first
#     scale hidden_states so `lm_head(h)` corresponds to `logits * mul`; instead
#     we set output_multiplier as a post-hoc scale on the output of soft_cap:
#         soft_cap_temp * tanh( logits * output_multiplier / soft_cap_temp )
#     which is exactly what vLLM's LogitsProcessor(soft_cap=T/mul) computes if
#     we first scale weights by `mul` -- simpler path: apply output_multiplier
#     as a preprocessing step on hidden_states before lm_head (see compute_logits).

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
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
from vllm.sequence import IntermediateTensors

from .interfaces import EagleModelMixin, SupportsEagle3, SupportsPP
from .utils import (
    AutoWeightsLoader,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)


class MuseGlimmerMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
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
        self.act_fn = SiluAndMul()

        # ESIMD FP8 dense-MLP fast path (decode / small batch). Mirrors the
        # gemma4/qwen3_next opt-in pattern: bypass Linear.forward and drive
        # esimd_gemm_fp8_pert directly with pre-allocated output buffers.
        # Default ON for fp8 (opt out via DISABLE_ESIMD_DENSE=1). The
        # MuseGlimmer-specific DISABLE_MUSE_GLIMMER_MLP_ESIMD=1 gate selects native FP8
        # GEMM for this MLP only. Verified byte-identical to the generic
        # dispatch on TP=2 image chat + gsm8k.
        # down_proj is RowParallel with reduce_results=True; the bypass
        # skips that, so TP>1 needs a manual all_reduce.
        _qname = quant_config.get_name() if quant_config is not None else ""
        self._dense_quant = _qname
        try:
            from vllm.model_executor.layers.layernorm import ESIMD_AVAILABLE
        except ImportError:
            ESIMD_AVAILABLE = False
        self._dense_esimd_enabled = (
            ESIMD_AVAILABLE
            and _qname == "fp8"
            and os.environ.get("DISABLE_ESIMD_DENSE", "0") != "1"
            and os.environ.get("DISABLE_MUSE_GLIMMER_MLP_ESIMD", "0") != "1"
        )
        self._dense_native_enabled = (
            _qname == "fp8"
            and os.environ.get("DISABLE_MUSE_GLIMMER_MLP_ESIMD", "0") == "1"
        )
        if self._dense_native_enabled:
            # Keep the MLP fallback local to MuseGlimmer instead of disabling ESIMD
            # GEMM globally for attention and other model components.
            self.gate_up_proj._force_native_fp8 = True
            self.down_proj._force_native_fp8 = True
        self._dense_esimd_ready = None  # lazy probe on first forward
        self._dense_max_bsz = int(os.environ.get("MAX_DECODE_BSZ", "64"))

    def _probe_dense_esimd(self) -> bool:
        try:
            gu_w = self.gate_up_proj.weight
            gu_s = self.gate_up_proj.weight_scale
            dn_w = self.down_proj.weight
            dn_s = self.down_proj.weight_scale
        except AttributeError:
            return False
        fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
        if gu_w.dtype not in fp8_dtypes or dn_w.dtype not in fp8_dtypes:
            return False
        # esimd_gemm_fp8_pert contract: per-tensor scale, K%128==0.
        if gu_s.numel() != 1 or dn_s.numel() != 1:
            return False
        if gu_w.shape[1] % 128 != 0 or dn_w.shape[1] % 128 != 0:
            return False
        try:
            from custom_esimd_kernels_vllm import esimd_gemm_fp8_pert
        except ImportError:
            return False
        self._dense_op = esimd_gemm_fp8_pert
        dev = gu_w.device
        mb = self._dense_max_bsz
        self._m_gate_up = torch.empty(
            mb, gu_w.shape[0], dtype=torch.float16, device=dev
        )
        self._m_down = torch.empty(
            mb, dn_w.shape[0], dtype=torch.float16, device=dev
        )
        self._gu_w, self._gu_s = gu_w, gu_s
        self._dn_w, self._dn_s = dn_w, dn_s
        self._dense_tp = get_tensor_model_parallel_world_size()
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._dense_esimd_enabled:
            if self._dense_esimd_ready is None:
                self._dense_esimd_ready = self._probe_dense_esimd()
            n_tokens = x.shape[0]
            if (
                self._dense_esimd_ready
                and x.is_contiguous()
                and x.dtype == torch.float16
                and 1 <= n_tokens <= self._dense_max_bsz
            ):
                gate_up = self._m_gate_up[:n_tokens]
                down = self._m_down[:n_tokens]
                self._dense_op(x, self._gu_w, self._gu_s, gate_up)
                act = self.act_fn(gate_up)
                self._dense_op(act, self._dn_w, self._dn_s, down)
                if self._dense_tp > 1:
                    from vllm.distributed import (
                        tensor_model_parallel_all_reduce,
                    )
                    down = tensor_model_parallel_all_reduce(down)
                return down
        gate_up, _ = self.gate_up_proj(x)
        return self.down_proj(self.act_fn(gate_up))[0]


class MuseGlimmerAttention(nn.Module):
    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = extract_layer_index(prefix)
        self.hidden_size = hidden_size

        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size

        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # iRoPE: 1 -> RoPE (sliding-window), 0 -> NoPE (full attention)
        self.use_rope = config.no_rope_layers[self.layer_idx] == 1
        self.use_qk_norm = config.use_qk_norm
        # HF reference:
        #   q = qk_norm(q) * (qk_scale_factor / sqrt(head_dim))
        #   attn = F.scaled_dot_product_attention(q, k, v)   # default scale = 1/sqrt(head_dim)
        # So the effective attention softmax argument is
        #   q^T k * (qk_scale_factor / sqrt(head_dim)) / sqrt(head_dim)
        #     = q^T k * qk_scale_factor / head_dim
        # We pre-multiply Q by (qk_scale_factor / sqrt(head_dim)) and let vLLM's
        # Attention layer apply its own 1/sqrt(head_dim), matching HF bit-for-bit.
        if self.use_qk_norm:
            self.q_scale_factor = config.qk_scale_factor / math.sqrt(self.head_dim)
            self.attn_scale = self.head_dim**-0.5
        else:
            self.q_scale_factor = 1.0
            self.attn_scale = self.head_dim**-0.5

        self.use_output_gate = config.use_attn_output_gate

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        if self.use_output_gate:
            self.output_gate_proj = ColumnParallelLinear(
                hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.output_gate_proj",
            )

        if self.use_qk_norm:
            # parameterless RMSNorm on the head_dim, fp32 like the HF reference
            self.qk_norm = RMSNorm(
                hidden_size=self.head_dim,
                eps=config.rms_norm_eps,
                has_weight=False,
                dtype=torch.float32,
            )
        else:
            self.qk_norm = None

        if self.use_rope:
            self.rotary_emb = get_rope(
                self.head_dim,
                max_position=max_position_embeddings,
                rope_parameters={"rope_theta": float(config.rope_theta)},
                is_neox_style=False,  # MuseGlimmer uses complex/pairwise RoPE (not neox)
            )
        else:
            self.rotary_emb = None

        # sliding window: RoPE layers have the local window, NoPE layers are full
        sliding_window = (
            config.sliding_window
            if config.layer_types[self.layer_idx] == "sliding_attention"
            else None
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.attn_scale,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )

        # ESIMD fp8 qkv/o/output_gate GEMM fast paths. All three replace
        # the Linear.forward call with a pre-allocated esimd_gemm_fp8_pert.
        # qkv_proj and output_gate_proj are column-parallel (no all_reduce);
        # o_proj is row-parallel (needs manual all_reduce under TP>1).
        # Default ON for fp8 (opt out via DISABLE_ESIMD_QKV_PROJ=1).
        _qn = quant_config.get_name() if quant_config is not None else ""
        self._qkv_quant = _qn
        try:
            from vllm.model_executor.layers.layernorm import ESIMD_AVAILABLE
        except ImportError:
            ESIMD_AVAILABLE = False
        self._qkv_proj_esimd_enabled = (
            ESIMD_AVAILABLE
            and _qn == "fp8"
            and os.environ.get("DISABLE_ESIMD_QKV_PROJ", "0") != "1"
        )
        self._qkv_proj_esimd_ready = None
        self._qkv_proj_max_bsz = int(os.environ.get("MAX_DECODE_BSZ", "64"))

    def _probe_qkv_proj_esimd(self) -> bool:
        try:
            from custom_esimd_kernels_vllm import esimd_gemm_fp8_pert
        except ImportError:
            return False
        try:
            from custom_esimd_kernels_vllm import (
                esimd_gemv_fp8_pert_fused2,
            )
            self._qkv_op_fused2 = esimd_gemv_fp8_pert_fused2
        except ImportError:
            self._qkv_op_fused2 = None

        def _grab(mod):
            try:
                w = mod.weight
                s = mod.weight_scale
            except AttributeError:
                return None
            if w.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                return None
            if s.numel() != 1 or w.shape[1] % 128 != 0:
                return None
            return w, s

        qkv = _grab(self.qkv_proj)
        oproj = _grab(self.o_proj)
        if qkv is None or oproj is None:
            return False
        self._qkv_op = esimd_gemm_fp8_pert
        dev = qkv[0].device
        mb = self._qkv_proj_max_bsz
        self._qkv_w, self._qkv_s = qkv
        self._o_w, self._o_s = oproj
        self._m_qkv = torch.empty(
            mb, self._qkv_w.shape[0], dtype=torch.float16, device=dev
        )
        self._m_oproj = torch.empty(
            mb, self._o_w.shape[0], dtype=torch.float16, device=dev
        )
        if self.use_output_gate:
            og = _grab(self.output_gate_proj)
            if og is None:
                # Fast path off if output_gate can't join (would produce
                # sigmoid(og) * attn on esimd-o buffer with wrong shape).
                return False
            self._og_w, self._og_s = og
            self._m_og = torch.empty(
                mb, self._og_w.shape[0], dtype=torch.float16, device=dev
            )
        self._qkv_tp = get_tensor_model_parallel_world_size()
        return True

    def _prepare_fused_rope_positions(
        self, positions: torch.Tensor
    ) -> torch.Tensor:
        pos_i32 = getattr(self, "_fqkn_pos_i32", None)
        if (
            pos_i32 is None
            or pos_i32.shape != positions.shape
            or pos_i32.device != positions.device
        ):
            pos_i32 = torch.empty(
                positions.shape,
                dtype=torch.int32,
                device=positions.device,
            )
            self._fqkn_pos_i32 = pos_i32
        pos_i32.copy_(positions)
        return pos_i32

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # ESIMD fp8 qkv/output_gate fast path (decode / small batch): bypass
        # qkv_proj (and output_gate_proj) Linear.forward, keep the rest of
        # the attention pipeline unchanged (qk_norm / rope / attn / o_proj).
        _fast_qkv = False
        if self._qkv_proj_esimd_enabled:
            if self._qkv_proj_esimd_ready is None:
                self._qkv_proj_esimd_ready = self._probe_qkv_proj_esimd()
            _n = hidden_states.shape[0]
            if (
                self._qkv_proj_esimd_ready
                and hidden_states.is_contiguous()
                and hidden_states.dtype == torch.float16
                and 1 <= _n <= self._qkv_proj_max_bsz
            ):
                _fast_qkv = True
                # MuseGlimmer-A: for decode M==1, fuse qkv + output_gate into a
                # single esimd_gemv_fp8_pert_fused2 call (one input load,
                # two independent weight matrices). Bit-exact vs two
                # separate esimd_gemm_fp8_pert calls (verified maxabs=0).
                # Env gate DISABLE_MUSE_GLIMMER_FUSED_QKV_GATE=1 falls back to the
                # two-GEMM path for A/B.
                _use_fused2 = (
                    self._qkv_op_fused2 is not None
                    and self.use_output_gate
                    and _n == 1
                    and os.environ.get(
                        "DISABLE_MUSE_GLIMMER_FUSED_QKV_GATE", "0"
                    ) != "1"
                )
                if _use_fused2:
                    qkv = self._m_qkv[:1]
                    og = self._m_og[:1]
                    self._qkv_op_fused2(
                        hidden_states,
                        self._qkv_w, self._qkv_s, qkv,
                        self._og_w, self._og_s, og,
                    )
                else:
                    qkv = self._m_qkv[:_n]
                    self._qkv_op(hidden_states, self._qkv_w, self._qkv_s, qkv)
                    if self.use_output_gate:
                        og = self._m_og[:_n]
                        self._qkv_op(hidden_states, self._og_w, self._og_s, og)
        if not _fast_qkv:
            qkv, _ = self.qkv_proj(hidden_states)

        # MuseGlimmer-B: fuse qkv-split + parameterless qk_norm + q_scale + interleaved-pair RoPE
        # into one esimd_qkv_split_norm_rope_muse_glimmer call. Only for the RoPE+qk_norm layers
        # (sliding attn); NoPE full-attn layers keep the Python path.
        # Requires head_dim=128 and fp16 qkv. Gate: DISABLE_MUSE_GLIMMER_FUSED_QK_NORM_ROPE=1.
        _use_fused_qkn_rope = (
            self.qk_norm is not None
            and self.rotary_emb is not None
            and qkv.is_xpu
            and qkv.dtype == torch.float16
            and qkv.is_contiguous()
            and self.head_dim == 128
            and os.environ.get("DISABLE_MUSE_GLIMMER_FUSED_QK_NORM_ROPE", "0") != "1"
        )
        if _use_fused_qkn_rope:
            try:
                from custom_esimd_kernels_vllm import (
                    esimd_qkv_split_norm_rope_muse_glimmer,
                )
            except ImportError:
                _use_fused_qkn_rope = False
        if _use_fused_qkn_rope:
            _n = qkv.shape[0]
            # allocate persistent output buffers per Attention module
            if not hasattr(self, "_fqkn_q_buf") or self._fqkn_q_buf.shape[0] < _n:
                dev = qkv.device
                mb = max(_n, getattr(self, "_qkv_proj_max_bsz", 64))
                self._fqkn_q_buf = torch.empty(mb, self.q_size, dtype=torch.float16, device=dev)
                self._fqkn_k_buf = torch.empty(mb, self.kv_size, dtype=torch.float16, device=dev)
                self._fqkn_v_buf = torch.empty(mb, self.kv_size, dtype=torch.float16, device=dev)
            # cos_sin_cache: build once and cache in the right dtype/device
            csc = self.rotary_emb.cos_sin_cache
            if csc.dtype != torch.float16 or csc.device != qkv.device:
                csc = csc.to(dtype=torch.float16, device=qkv.device)
                self.rotary_emb.cos_sin_cache = csc
            pos_i32 = self._prepare_fused_rope_positions(positions)
            q = self._fqkn_q_buf[:_n]
            k = self._fqkn_k_buf[:_n]
            v = self._fqkn_v_buf[:_n]
            esimd_qkv_split_norm_rope_muse_glimmer(
                qkv, q, k, v, pos_i32,
                self.num_heads, self.num_kv_heads,
                float(self.q_scale_factor), csc,
            )
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            if self.qk_norm is not None:
                # per-head normalisation in fp32
                q = q.reshape(-1, self.head_dim)
                q = self.qk_norm(q.float()).reshape(-1, self.q_size).to(qkv.dtype)
                q = q * self.q_scale_factor
                k = k.reshape(-1, self.head_dim)
                k = self.qk_norm(k.float()).reshape(-1, self.kv_size).to(qkv.dtype)
            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)

        # Force q/k/v to match the Attention layer's kv-cache dtype.
        # (Some warm-up / dummy paths inject fp16 into the model while the KV
        # cache remains model_config.dtype (bf16), which causes varlen_fwd to
        # abort with "query and key must have the same dtype".)
        attn_dtype = self.attn.dtype
        if q.dtype != attn_dtype:
            q = q.to(attn_dtype)
        if k.dtype != attn_dtype:
            k = k.to(attn_dtype)
        if v.dtype != attn_dtype:
            v = v.to(attn_dtype)

        attn_output = self.attn(q, k, v)

        if self.use_output_gate:
            if _fast_qkv:
                # og already computed via esimd above (shape [_n, q_size]).
                attn_output = torch.sigmoid(og) * attn_output
            else:
                og_out, _ = self.output_gate_proj(hidden_states)
                attn_output = torch.sigmoid(og_out) * attn_output

        if _fast_qkv and attn_output.is_contiguous() and attn_output.dtype == torch.float16:
            _n = attn_output.shape[0]
            output = self._m_oproj[:_n]
            self._qkv_op(attn_output, self._o_w, self._o_s, output)
            if self._qkv_tp > 1:
                from vllm.distributed import tensor_model_parallel_all_reduce
                output = tensor_model_parallel_all_reduce(output)
        else:
            output, _ = self.o_proj(attn_output)
        return output


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = MuseGlimmerAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = MuseGlimmerMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        # MuseGlimmerRMSNorm(w+1) == GemmaRMSNorm
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_norm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_ffn_norm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )
        # MuseGlimmer-C: fuse (post_attn_norm × w1 → add to residual → post_attention_layernorm × w2)
        # into one esimd_norm_add_norm call. Both are GemmaRMSNorm (w+1 offset)
        # so pre-fold `w+1` once and cache. Same pattern as gemma4 fused_attn_out.
        # Env gate: DISABLE_MUSE_GLIMMER_FUSED_RESID_NORM=1 for A/B.
        try:
            from vllm.model_executor.layers.layernorm import ESIMD_AVAILABLE as _EA
        except ImportError:
            _EA = False
        self._resid_norm_esimd_enabled = (
            _EA
            and os.environ.get("DISABLE_MUSE_GLIMMER_FUSED_RESID_NORM", "0") != "1"
        )
        self._resid_norm_ready = False
        self._batched_norm_enabled = (
            os.environ.get("VLLM_MUSE_GLIMMER_BATCHED_NORM", "0") == "1"
        )

    def _standalone_norm(
        self,
        hidden_states: torch.Tensor,
        norm: GemmaRMSNorm,
        weight_attr: str,
    ) -> torch.Tensor:
        if not (
            self._batched_norm_enabled
            and hidden_states.ndim == 2
            and 1 < hidden_states.shape[0] <= 128
            and hidden_states.is_contiguous()
            and hidden_states.dtype == torch.float16
            and norm.weight.dtype == torch.float16
        ):
            return norm(hidden_states)

        weight = getattr(self, weight_attr, None)
        if weight is None:
            weight = (norm.weight.data + 1.0).half().contiguous()
            setattr(self, weight_attr, weight)

        num_tokens = hidden_states.shape[0]
        output = getattr(self, "_batched_norm_buf", None)
        if (
            output is None
            or output.shape[0] < num_tokens
            or output.device != hidden_states.device
        ):
            old_capacity = output.shape[0] if output is not None else 0
            capacity = min(128, max(num_tokens, old_capacity * 2))
            output = torch.empty(
                (capacity, self.hidden_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._batched_norm_buf = output

        result = output[:num_tokens]
        ops.rms_norm(result, hidden_states, weight, norm.variance_epsilon)
        return result

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # HF reference (verbatim):
        #   residual = h
        #   h = input_ln(h)
        #   attn = self_attn(h)
        #   h = residual + post_attn_norm(attn)
        #   residual = h
        #   h = post_attention_ln(h)
        #   ffn = mlp(h)
        #   h = residual + post_ffn_norm(ffn)
        residual = hidden_states
        hidden_states = self._standalone_norm(
            hidden_states, self.input_layernorm, "_input_norm_weight"
        )
        attn_out = self.self_attn(positions=positions, hidden_states=hidden_states)

        # MuseGlimmer-C: fuse (post_attn_norm × w1 → add to residual → post_attention_layernorm × w2)
        # via esimd_norm_add_norm (M==1 decode only). Semantics:
        #   residual ← residual + rms_norm(attn_out) * w1        (in-place on residual)
        #   hidden_states ← rms_norm(residual_new) * w2          (into output buf)
        # GemmaRMSNorm is (w+1) form, so we pre-fold `w+1` once per layer.
        _fused_resid = (
            self._resid_norm_esimd_enabled
            and attn_out.shape[0] == 1
            and attn_out.is_contiguous()
            and residual.is_contiguous()
            and attn_out.dtype == torch.float16
            and self.post_attn_norm.weight.dtype == torch.float16
            and self.post_attention_layernorm.weight.dtype == torch.float16
        )
        if _fused_resid:
            from custom_esimd_kernels_vllm import esimd_norm_add_norm
            if not self._resid_norm_ready:
                self._post_attn_w1 = (
                    self.post_attn_norm.weight.data.to(torch.float16) + 1.0
                ).contiguous()
                self._pre_ffn_w2 = (
                    self.post_attention_layernorm.weight.data.to(torch.float16) + 1.0
                ).contiguous()
                self._resid_norm_ready = True
            if not hasattr(self, "_resid_norm_buf"):
                self._resid_norm_buf = torch.empty_like(attn_out)
            esimd_norm_add_norm(
                attn_out, residual,
                self._post_attn_w1,
                self._pre_ffn_w2,
                self._resid_norm_buf,
                self.post_attn_norm.variance_epsilon,
                self.post_attention_layernorm.variance_epsilon,
            )
            # residual is now (residual + norm(attn_out)*w1) in place
            hidden_states = self._resid_norm_buf
        else:
            hidden_states = residual + self._standalone_norm(
                attn_out, self.post_attn_norm, "_post_attn_norm_weight"
            )
            residual = hidden_states
            hidden_states = self._standalone_norm(
                hidden_states,
                self.post_attention_layernorm,
                "_post_attention_norm_weight",
            )

        ffn_out = self.mlp(hidden_states)
        hidden_states = residual + self._standalone_norm(
            ffn_out, self.post_ffn_norm, "_post_ffn_norm_weight"
        )
        return hidden_states


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": 0, "inputs_embeds": 0}
)
class MuseGlimmerModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self._permute_qk_weights = (
            os.environ.get("VLLM_MUSE_GLIMMER_PERMUTE_QK_WEIGHTS", "1") == "1"
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        if config.normalize_tok_embeddings:
            # scaleless RMSNorm on hidden_size (same as MuseGlimmerScalelessRMSNorm)
            self.embed_norm = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                has_weight=False,
                dtype=torch.float32,
            )
        else:
            self.embed_norm = None

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MuseGlimmerDecoderLayer(
                config, cache_config, quant_config, prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )
        # MuseGlimmerFinalRMSNorm: weight is scale (standard RMSNorm)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        if self.embed_norm is not None:
            h = self.embed_norm(h.float()).to(h.dtype)
        return h

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_input_ids(input_ids)

    @staticmethod
    def _permute_qk_weight(
        loaded_weight: torch.Tensor, num_heads: int
    ) -> torch.Tensor:
        out_features, in_features = loaded_weight.shape
        return (
            loaded_weight.view(
                num_heads,
                2,
                out_features // num_heads // 2,
                in_features,
            )
            .transpose(1, 2)
            .reshape(out_features, in_features)
        )

    def _maybe_add_hidden_state(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        previous_count = len(aux_hidden_states)
        super()._maybe_add_hidden_state(
            aux_hidden_states,
            layer_idx,
            hidden_states,
            residual,
        )
        if len(aux_hidden_states) != previous_count and hidden_states.shape[0] == 1:
            # The next layer's fused residual path mutates its input in place.
            aux_hidden_states[-1] = aux_hidden_states[-1].clone()
        return aux_hidden_states

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, None)
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            hidden_states = layer(positions, hidden_states)
            self._maybe_add_hidden_state(
                aux_hidden_states, self.start_layer + idx + 1, hidden_states, None
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states})

        hidden_states = self.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # Skip vision + rotary_emb.freqs (we recompute rope, and vision is off)
            if name.startswith("model.vision_") or name.startswith("model.perception_"):
                continue
            if name.endswith("rotary_emb.freqs"):
                continue

            # Strip a leading "model." if the base loader is called on the sub-model
            for param_name, shard_name, shard_id in stacked_params_mapping:
                if shard_name not in name:
                    continue
                if (
                    self._permute_qk_weights
                    and shard_name in ("q_proj", "k_proj")
                    and name.endswith(".weight")
                ):
                    num_heads = (
                        self.config.num_attention_heads
                        if shard_name == "q_proj"
                        else self.config.num_key_value_heads
                    )
                    loaded_weight = self._permute_qk_weight(
                        loaded_weight, num_heads
                    )
                name_stacked = name.replace(shard_name, param_name)
                if name_stacked.endswith(".bias") and name_stacked not in params_dict:
                    continue
                if is_pp_missing_parameter(name_stacked, self):
                    continue
                if name_stacked not in params_dict:
                    continue
                param = params_dict[name_stacked]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name_stacked)
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                name_remapped = maybe_remap_kv_scale_name(name, params_dict)
                if name_remapped is None:
                    continue
                if is_pp_missing_parameter(name_remapped, self):
                    continue
                if name_remapped not in params_dict:
                    continue
                param = params_dict[name_remapped]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name_remapped)
        return loaded_params


class MuseGlimmerForCausalLM(nn.Module, SupportsPP, SupportsEagle3):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config

        self.model = MuseGlimmerModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        # MuseGlimmer: logits = temp * tanh(logits * mul / temp) where temp=20, mul~0.196
        # LogitsProcessor(soft_cap=T, scale=s) computes: s * T * tanh(logits / T)
        # We need T*tanh(logits * mul / T) = (T/mul) * tanh(logits*mul/T) * mul
        # equivalently soft_cap=T/mul, scale=mul -> mul * (T/mul) * tanh(logits*mul/T)
        # = T*tanh(logits*mul/T). ✓
        temp = float(config.output_soft_cap_temp)
        mul = float(config.output_multiplier)
        self.logits_processor = LogitsProcessor(
            config.vocab_size,
            scale=mul,
            soft_cap=temp / mul,
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        # Ensure hidden_states dtype matches lm_head.weight dtype (bf16).
        hidden_states = hidden_states.to(self.lm_head.weight.dtype)
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(
                ["lm_head."] if self.config.tie_word_embeddings else None
            ),
        )
        return loader.load_weights(weights)
