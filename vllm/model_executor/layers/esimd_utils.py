# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared infrastructure for the XPU ESIMD decode fast paths (Feature 1a).

This module centralizes three things that the ESIMD fast paths scattered
across layernorm / scaled_mm / the Qwen3-Next & Qwen3.5 model files all need:

1. A single, import-safe handle on the external ``custom_esimd_kernels_vllm``
   package. On non-XPU machines (or when the kernels are not installed) the
   import fails gracefully and ``ESIMD_AVAILABLE`` is ``False`` -- callers must
   gate on it so the modules still import everywhere.

2. Per-feature ``DISABLE_<FEATURE>`` env switches, read once at import time and
   cached. Setting any of them to ``"1"`` must restore the upstream path 1:1
   (this is the basis of the toggle-equivalence acceptance check). Do NOT read
   ``os.environ`` inside ``forward``.

3. Quant-config gating helpers (``quant_is_fp8`` / ``quant_is_sym_int4``) keyed
   off ``quant_config.get_name()``. This is deliberate: ESIMD gating must use
   the quant config, NOT ``hasattr(layer, "weight_scale")`` -- the latter is
   always False before ``process_weights_after_loading`` runs (see #90).
"""

import os

# --------------------------------------------------------------------------- #
# 1. Import-safe handle on the external ESIMD kernel package.
# --------------------------------------------------------------------------- #
try:
    import custom_esimd_kernels_vllm as _esimd

    ESIMD_AVAILABLE = True
except ImportError:
    _esimd = None
    ESIMD_AVAILABLE = False


def has_esimd_moe_gemm_fp8_blockscale() -> bool:
    """Whether the installed ESIMD wheel provides the block-FP8 MoE op."""
    return ESIMD_AVAILABLE and hasattr(
        _esimd, "esimd_moe_gemm_fp8_blockscale"
    )


# Register fake/meta impls so the ESIMD ops can be traced by torch.compile
# (XPU graph mode, i.e. running without --enforce-eager). No-op if the package
# is missing. See esimd_fake_ops for the mutation-correctness caveat.
if ESIMD_AVAILABLE:
    from vllm.model_executor.layers.esimd_fake_ops import register_esimd_fakes

    register_esimd_fakes()


# --------------------------------------------------------------------------- #
# 2. Per-feature DISABLE_<FEATURE> switches (read once, cached).
# --------------------------------------------------------------------------- #
def _env_disabled(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


# FP8 M==1 GEMV short-circuit in the XPU scaled_mm kernel.
_DISABLE_ESIMD_GEMV = _env_disabled("DISABLE_ESIMD_GEMV")
# Fused RMSNorm / gated-RMSNorm decode fast path in layernorm.py.
_DISABLE_ESIMD_NORM = _env_disabled("DISABLE_ESIMD_NORM")
# FP8 M>1 GEMM short-circuit (BSZ 2-64 decode).
_DISABLE_ESIMD_GEMM = _env_disabled("DISABLE_ESIMD_GEMM")
# Fused RMSNormGated + out_proj GEMV decode fast path in the GDN attention
# (gdn_linear_attn.py) Part-3 output projection.
_DISABLE_ESIMD_GDN_OUTPROJ = _env_disabled("DISABLE_ESIMD_GDN_OUTPROJ")
# Fused QKV split + q/k RMSNorm + RoPE (+ sigmoid gate) in Qwen3NextAttention.
_DISABLE_ESIMD_QKV = _env_disabled("DISABLE_ESIMD_QKV")
# Fused conv1d + GDN delta-rule decode core in GatedDeltaNetAttention (Part 2).
_DISABLE_ESIMD_GDN_CONV = _env_disabled("DISABLE_ESIMD_GDN_CONV")
# Rollback-aware sequential GDN kernel for speculative verify.
_DISABLE_ESIMD_GDN_SPEC = _env_disabled("DISABLE_ESIMD_GDN_SPEC")
# Fused MoE decode (topk + up + down + finalize) in Qwen3NextSparseMoeBlock.
_DISABLE_ESIMD_MOE = _env_disabled("DISABLE_ESIMD_MOE")
# Fused residual-add + post_attn RMSNorm + router GEMV for MoE decode, in the
# Qwen3NextDecoderLayer (precomputes router logits for the SparseMoeBlock).
_DISABLE_ESIMD_MOE_NORM = _env_disabled("DISABLE_ESIMD_MOE_NORM")
# Fused dual-GEMV for GDN in_proj_qkvz + in_proj_ba (Part 1).
_DISABLE_ESIMD_GDN_PROJ = _env_disabled("DISABLE_ESIMD_GDN_PROJ")
# Fused residual-add + input RMSNorm + GDN in_proj dual-GEMV in the
# Qwen3NextDecoderLayer (folds input_layernorm into the GDN Part-1 dual-GEMV).
_DISABLE_ESIMD_GDN_INPUT_NORM = _env_disabled("DISABLE_ESIMD_GDN_INPUT_NORM")
# Fused residual-add + input RMSNorm + attention qkv_proj GEMV in the
# Qwen3NextDecoderLayer (folds input_layernorm into the full-attn qkv GEMV).
_DISABLE_ESIMD_ATTN_INPUT_NORM = _env_disabled("DISABLE_ESIMD_ATTN_INPUT_NORM")
# ESIMD paged-attention decode in flash_attn.py.
_DISABLE_ESIMD_PA = _env_disabled("DISABLE_ESIMD_PA")
# INT4 ESIMD GEMV for sym_int4 decode (M==1) in GDN/Attention projections.
_DISABLE_ESIMD_INT4 = _env_disabled("DISABLE_ESIMD_INT4")


def disable_esimd_gemv() -> bool:
    return _DISABLE_ESIMD_GEMV


def disable_esimd_norm() -> bool:
    return _DISABLE_ESIMD_NORM


def disable_esimd_gemm() -> bool:
    return _DISABLE_ESIMD_GEMM


def disable_esimd_gdn_outproj() -> bool:
    return _DISABLE_ESIMD_GDN_OUTPROJ


def disable_esimd_qkv() -> bool:
    return _DISABLE_ESIMD_QKV


def disable_esimd_gdn_conv() -> bool:
    return _DISABLE_ESIMD_GDN_CONV


def disable_esimd_gdn_spec() -> bool:
    return _DISABLE_ESIMD_GDN_SPEC


def disable_esimd_moe() -> bool:
    return _DISABLE_ESIMD_MOE


def disable_esimd_moe_norm() -> bool:
    return _DISABLE_ESIMD_MOE_NORM


def disable_esimd_gdn_proj() -> bool:
    return _DISABLE_ESIMD_GDN_PROJ


def disable_esimd_gdn_input_norm() -> bool:
    return _DISABLE_ESIMD_GDN_INPUT_NORM


def disable_esimd_attn_input_norm() -> bool:
    return _DISABLE_ESIMD_ATTN_INPUT_NORM


def disable_esimd_pa() -> bool:
    return _DISABLE_ESIMD_PA


def disable_esimd_int4() -> bool:
    return _DISABLE_ESIMD_INT4


# --------------------------------------------------------------------------- #
# 3. Quant-config gating helpers (#90: gate off quant_config, not weight attrs).
# --------------------------------------------------------------------------- #
def quant_is_fp8(quant_config) -> bool:
    return quant_config is not None and quant_config.get_name() == "fp8"


def quant_is_block_fp8(quant_config) -> bool:
    """True for DeepSeek-style 128x128 block FP8 (weight_block_size set).

    The per-tensor ESIMD fast paths (e.g. the fused MoE decode kernel
    moe_forward_full) read a scalar per-expert weight_scale. Block weights
    carry weight_scale_inv ([E, N/128, K/128]) instead and have no scalar
    weight_scale, so those fast paths must be disabled for block quant --
    block routes through the modular kernels (XPUExpertsFp8Block).
    """
    return quant_is_fp8(quant_config) and (
        getattr(quant_config, "weight_block_size", None) is not None
    )


def quant_is_sym_int4(quant_config) -> bool:
    return quant_config is not None and quant_config.get_name() == "sym_int4"


# --------------------------------------------------------------------------- #
# Re-exported kernels used by this round's fast paths. Callers import from here
# so the hard dependency on the external package lives in one place. These are
# ``None`` when the package is unavailable; callers must gate on
# ``ESIMD_AVAILABLE`` before using them.
# --------------------------------------------------------------------------- #
if ESIMD_AVAILABLE:
    # FP8 per-tensor decode GEMV. Expects weight in [out, in] (i.e. [N, K])
    # layout with a scalar fp32 scale -- which is how the XPU FP8 linear kernel
    # stores layer.weight (it skips the upstream transpose precisely so this
    # runs copy-free; see scaled_mm/xpu.py). A non-contiguous transposed view is
    # read incorrectly by the kernel, so weight must be passed as the contiguous
    # [out, in] tensor. (Calibrated vs fp8_gemm_w8a16 on XPU, rel_err ~1.9e-4.)
    esimd_gemv_fp8_pert = _esimd.esimd_gemv_fp8_pert
    esimd_gemv_fp16 = _esimd.esimd_gemv_fp16
    esimd_gemm_fp8_pert = _esimd.esimd_gemm_fp8_pert
    esimd_fused_add_rms_norm = _esimd.esimd_fused_add_rms_norm
    # Batched residual-add + RMSNorm(Gemma w+1), in place: residual += hidden,
    # hidden = rmsnorm(residual) * norm_w. The decode (M==1) norm v0.14.0 pairs
    # with a plain GEMV instead of folding norm into the GEMV -- profiled faster
    # than the esimd_resadd_norm_gemv* fused kernels at the large in_proj/qkv
    # output dims (the fusion regresses there).
    esimd_fused_add_rms_norm_batched = _esimd.esimd_fused_add_rms_norm_batched
    esimd_fused_scaled_add_rms_norm = _esimd.esimd_fused_scaled_add_rms_norm
    esimd_rms_norm = _esimd.esimd_rms_norm
    esimd_rms_norm_gated = _esimd.esimd_rms_norm_gated
    esimd_norm_gemv_norm_fp16 = _esimd.esimd_norm_gemv_norm_fp16
    # Fused RMSNormGated + per-tensor FP8 GEMV for the GDN out_proj decode tail.
    # x/z are [HV, V] fp16, gemv_weight is FP8 [N, K=HV*V], gemv_scale is a
    # scalar fp32, output is [1, N] fp16. Replaces the norm + rearrange +
    # out_proj.apply 3-step tail with one kernel.
    esimd_norm_gemv_fp8_pert = _esimd.esimd_norm_gemv_fp8_pert
    # Fused QKV split + q/k GemmaRMSNorm(weight+1, eps=1e-6) + NeoX partial RoPE
    # + sigmoid gate. headDim=256 only; reads rotary_emb.cos_sin_cache directly
    # ([max_pos, rotary_dim] fp16, [cos||sin] per row). Plain-RoPE only -- caller
    # must gate on positions.ndim == 1 (text); multimodal (3, n) needs the
    # upstream mRoPE section remap which this kernel cannot express.
    esimd_qkv_split_norm_rope = _esimd.esimd_qkv_split_norm_rope
    # Fused conv1d + GDN delta-rule decode core. One kernel replaces the
    # v0.21.0 decode path's causal_conv1d + gated_delta_rule (2 launches + 6
    # tensor allocs). Reads projected qkvz/ba directly, writes core_attn_out +
    # z_out. fp16 A_log/dt_bias/conv_weight/conv_bias expected; SD conv_state.
    # Two variants, SAME signature, differing only in the in_proj_qkvz packing
    # the kernel unpacks internally: ``esimd_gdn_conv_fused`` for the
    # interleaved-GQA layout (Qwen3-Next, gqa_interleaved_layout=True);
    # ``esimd_gdn_conv_fused_seq`` for the sequential [q|k|v|z] layout
    # (Qwen3.5/3.6, gqa_interleaved_layout=False).
    esimd_gdn_conv_fused = _esimd.esimd_gdn_conv_fused
    esimd_gdn_conv_fused_seq = _esimd.esimd_gdn_conv_fused_seq
    # Rollback-aware sequential GDN kernel for speculative tokens.
    esimd_gdn_conv_fused_seq_spec = getattr(
        _esimd, "esimd_gdn_conv_fused_seq_spec", None
    )
    # Fused MoE decode: topk + routed up/down + shared expert + finalize in one
    # call. moe_forward_full is the BSZ=1-optimal (down_finalize) path;
    # moe_forward_full_v2 is the BSZ>1 standalone-down path. Both dispatch e4m3/
    # e5m2 on the weight dtype (e4m3 finalize added for v0.21.0). Weights are
    # consumed in their native v0.21.0 layout (w13 [E,hidden,2*inter], w2
    # [E,inter,hidden], scale [E]) -- no transpose needed.
    moe_forward_full = _esimd.moe_forward_full
    moe_forward_full_v2 = _esimd.moe_ops.moe_forward_full_v2
    # Fused FP8 GEMV for two weight matrices sharing one input (per-tensor
    # scale). Used to fuse GDN's in_proj_qkvz + in_proj_ba into one launch.
    # Both weights [N, K] contiguous, scalar fp32 scale, separate outputs.
    esimd_gemv_fp8_pert_fused2 = _esimd.esimd_gemv_fp8_pert_fused2
    esimd_gemv_fp8_blockscale_fused2 = getattr(
        _esimd, "esimd_gemv_fp8_blockscale_fused2", None
    )
    esimd_gemv_fp8_blockscale_fp16_fused2 = getattr(
        _esimd, "esimd_gemv_fp8_blockscale_fp16_fused2", None
    )
    esimd_norm_gemv_fp8_blockscale = getattr(
        _esimd, "esimd_norm_gemv_fp8_blockscale", None
    )
    # Fused residual-add + RMSNorm(Gemma w+1) + 2-matrix per-tensor FP8 GEMV.
    # Folds the GDN layer's input_layernorm (residual-add + RMSNorm) into the
    # Part-1 dual input projection: residual += hidden (in-place), normed =
    # rmsnorm(residual)*norm_w, then two GEMVs (in_proj_qkvz, in_proj_ba) off
    # the normed hidden. norm_weight is [K] fp16 (w+1 pre-applied); w0/w1 are
    # FP8 [N,K] with scalar fp32 scales s0/s1; o0/o1 are [1,N*] fp16 outputs.
    esimd_resadd_norm_gemv2_fp8_pert = _esimd.esimd_resadd_norm_gemv2_fp8_pert
    # Fused residual-add + RMSNorm(Gemma w+1) + per-tensor FP8 GEMV. Folds the
    # MoE layer's post_attention_layernorm and the router (gate) GEMV into one
    # kernel: residual += hidden (in-place), normed = rmsnorm(residual)*norm_w,
    # output = normed @ dequant(gemv_weight^T)*scale, normed_out = normed.
    # hidden_states/residual/normed_out are [1, K] fp16, norm_weight is [K] fp16
    # (w+1 pre-applied), gemv_weight is FP8 [N, K] with scalar fp32 scale,
    # output is [1, N] fp16 router logits. Lets the SparseMoeBlock skip its
    # own gate GEMV (consumes the precomputed logits + normed hidden).
    esimd_resadd_norm_gemv_fp8_pert = _esimd.esimd_resadd_norm_gemv_fp8_pert
    # ESIMD paged-attention decode (head_dim=256, max_query_len==1). Signature
    # (9 args; the trailing k_scale/v_scale were added with fp8 KV support):
    # page_attn_decode(q, kv_cache, block_table, seqused_k, out, 1, max_seq_len,
    #                  k_scale, v_scale).
    # fp16 KV passes k_scale=v_scale=1.0; fp8 KV passes layer._k_scale/_v_scale
    # and a kv_cache reinterpreted to the writer's fp8 dtype. Requires GQA ratio
    # >= 4 (q heads per kv head); 2..3 needs padding to 4.
    page_attn_decode = _esimd.eagle_ops.page_attn_decode
    # INT4 per-group decode GEMV. weight is [N, K/2] uint8 (packed int4),
    # weight_scale is [N, K/128] fp16, input [1, K] fp16, output [1, N] fp16.
    esimd_gemv_int4 = _esimd.esimd_gemv_int4
    # Fused 2-matrix INT4 GEMV (shared input, two outputs). Saves one kernel
    # launch. Used for GDN in_proj_qkvz + in_proj_ba.
    esimd_gemv_int4_fused2 = _esimd.esimd_gemv_int4_fused2
    # INT4 GEMM for M>=2 (complements esimd_gemv_int4 for M=1).
    esimd_gemm_int4_pgrp = _esimd.esimd_gemm_int4_pgrp
    # Fused RMSNormGated + INT4 GEMV for GDN out_proj decode. INT4 analogue
    # of esimd_norm_gemv_fp8_pert. Weight is [N, K/8] int32, scale [N, K/128].
    esimd_norm_gemv_int4_pert = _esimd.esimd_norm_gemv_int4_pert
    # Fused residual-add + RMSNorm + INT4 GEMV. Combines post_attn_layernorm
    # + router/dense-MLP GEMV. Weight is [N, K/8] int32, scale [N, K/128].
    esimd_resadd_norm_gemv_int4_pert = _esimd.esimd_resadd_norm_gemv_int4_pert
    # FP8 block-scaled GEMM (DeepSeek 128x128 weight block scale, w8a16). Weight
    # is fp8_e4m3 [N, K] with fp32 weight_scale_inv [ceil(N/128), ceil(K/128)];
    # activation stays fp16 (no per-token-group quant). Used by the XPU block
    # FP8 linear kernel (scaled_mm/xpu_block.py).
    esimd_gemm_fp8_blockscale = _esimd.esimd_gemm_fp8_blockscale
else:
    esimd_gemv_fp8_pert = None
    esimd_gemv_fp16 = None
    esimd_gemm_fp8_pert = None
    esimd_fused_add_rms_norm = None
    esimd_fused_add_rms_norm_batched = None
    esimd_fused_scaled_add_rms_norm = None
    esimd_rms_norm = None
    esimd_rms_norm_gated = None
    esimd_norm_gemv_norm_fp16 = None
    esimd_norm_gemv_fp8_pert = None
    esimd_qkv_split_norm_rope = None
    esimd_gdn_conv_fused = None
    esimd_gdn_conv_fused_seq = None
    esimd_gdn_conv_fused_seq_spec = None
    moe_forward_full = None
    moe_forward_full_v2 = None
    esimd_gemv_fp8_pert_fused2 = None
    esimd_gemv_fp8_blockscale_fused2 = None
    esimd_gemv_fp8_blockscale_fp16_fused2 = None
    esimd_norm_gemv_fp8_blockscale = None
    esimd_resadd_norm_gemv2_fp8_pert = None
    esimd_resadd_norm_gemv_fp8_pert = None
    page_attn_decode = None
    esimd_gemv_int4 = None
    esimd_gemv_int4_fused2 = None
    esimd_gemm_int4_pgrp = None
    esimd_norm_gemv_int4_pert = None
    esimd_resadd_norm_gemv_int4_pert = None
    esimd_gemm_fp8_blockscale = None
