# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fake (meta) implementations for the external ``custom_esimd_kernels_vllm``
ops so they can be traced by ``torch.compile`` (XPU graph mode, i.e. running
*without* ``--enforce-eager``).

Background
----------
The ESIMD kernels are registered in C++ (TORCH_LIBRARY) with an XPU impl only.
``torch.compile`` traces the model graph with fake/meta tensors; an op with no
fake/meta kernel raises::

    NotImplementedError: custom_esimd_kernels_vllm::esimd_qkv_split_norm_rope_v:
    attempted to run this operator with Meta tensors, but there was no fake impl
    or Meta kernel registered.

Registering a fake (a pure-Python shape/dtype propagation function) lets dynamo
build the graph. This mirrors how vLLM registers fakes for its own XPU ops
(see ``vllm/_xpu_ops.py``) and the sglang approach.

⚠️ Mutation caveat (read before trusting output)
-------------------------------------------------
Most of these ops follow a "write into a preallocated output buffer, ignore the
return value" pattern (e.g. ``esimd_qkv_split_norm_rope_v`` writes q/k/v and the
caller reads those buffers). The C++ schemas declare those buffers as plain
``Tensor`` (no ``(a!)`` mutation annotation) and the void ops as ``-> ()``.
Under torch.compile functionalization, an op declared side-effect-free whose
result is unused is a candidate for dead-code elimination -- which would leave
the output buffers uninitialised (garbage / empty output).

Registering a fake is therefore necessary but NOT sufficient for correctness.
We additionally pin the op as having side effects via the fake returning the
buffer alias where the real kernel does, but the proper fix is to re-declare the
schemas with ``(a!)`` mutation annotations (requires a C++ rebuild) or wrap them
as Python custom ops with ``mutates_args``. Until then, VERIFY output end-to-end
(GSM8K / direct compare vs eager) -- do not assume graph mode is correct just
because it runs.

This module is import-safe and idempotent: it no-ops if the package is missing
and guards against double registration.
"""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_REGISTERED = False


def _try_register(qualname: str, fn) -> None:
    """Register a fake impl, tolerating ops that are absent (different kernel
    build) or already have a fake registered."""
    try:
        torch.library.register_fake(qualname, fn)
    except Exception as exc:  # noqa: BLE001 - best-effort, log and continue
        logger.debug("esimd fake registration skipped for %s: %s", qualname, exc)


def register_esimd_fakes() -> None:
    """Register fake/meta impls for the ESIMD ops reachable from the
    torch.compile'd model graph. Safe to call multiple times."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    NS = "custom_esimd_kernels_vllm"

    # --- Fused QKV split + RMSNorm + RoPE -----------------------------------
    # Mutates q_out/gate_out/k_out/v_out in place; void return (schema declares
    # (a!)..(d!) + -> ()). The fake just propagates nothing.
    def _qkv_split_norm_rope(qkv_state, q_out, gate_out, k_out, v_out,
                             norm_wq, norm_wk, positions,
                             q_heads, kv_heads, attn_output_gate,
                             rotary_dim, cos_sin_cache):
        return None

    def _qkv_split_norm_rope_v(qkv_state, q_out, gate_out, k_out, v_out,
                               norm_wq, norm_wk, norm_wv, positions,
                               q_heads, kv_heads, attn_output_gate,
                               rotary_dim, cos_sin_cache):
        return None

    _try_register(f"{NS}::esimd_qkv_split_norm_rope", _qkv_split_norm_rope)
    _try_register(f"{NS}::esimd_qkv_split_norm_rope_v", _qkv_split_norm_rope_v)

    def _qkv_split_norm_rope_muse_glimmer(qkv_state, q_out, k_out, v_out, positions,
                                  q_heads, kv_heads, q_scale, cos_sin_cache):
        return None

    _try_register(f"{NS}::esimd_qkv_split_norm_rope_muse_glimmer",
                  _qkv_split_norm_rope_muse_glimmer)

    # --- RMSNorm family ------------------------------------------------------
    # esimd_rms_norm(input, output, weight, eps) -> output
    _try_register(f"{NS}::esimd_rms_norm",
                  lambda input, output, weight, eps: torch.empty_like(output))
    # esimd_fused_add_rms_norm(hidden_states, residual, weight, eps)
    #   -> hidden_states (residual also updated in place)
    _try_register(f"{NS}::esimd_fused_add_rms_norm",
                  lambda hidden_states, residual, weight, eps:
                  torch.empty_like(hidden_states))
    _try_register(f"{NS}::esimd_fused_add_rms_norm_batched",
                  lambda hidden_states, residual, weight, eps:
                  torch.empty_like(hidden_states))
    # esimd_fused_scaled_add_rms_norm(h, r, w, eps, scalar) -> hidden_states
    _try_register(f"{NS}::esimd_fused_scaled_add_rms_norm",
                  lambda hidden_states, residual, weight, eps, scalar:
                  torch.empty_like(hidden_states))
    # esimd_rms_norm_gated(x, z, weight, output, eps) -> output
    _try_register(f"{NS}::esimd_rms_norm_gated",
                  lambda x, z, weight, output, eps: torch.empty_like(output))

    # --- Fused norm + GEMV combos (void: -> ()) ------------------------------
    # esimd_norm_gemv_norm_fp16(residual, scale_with_root, proj_w, pre_ff_w,
    #                           router_logits, moe_input, eps) -> ()
    _try_register(f"{NS}::esimd_norm_gemv_norm_fp16",
                  lambda residual, scale_with_root, proj_w, pre_ff_w,
                  router_logits, moe_input, eps: None)
    # esimd_norm_add_norm(h2_raw, h1, w1, w2, out, eps1, eps2) -> ()
    _try_register(f"{NS}::esimd_norm_add_norm",
                  lambda h2_raw, h1, w1, w2, out, eps1, eps2: None)

    # --- Decode GEMV / GEMM --------------------------------------------------
    # esimd_gemv_fp16(input, weight, output) -> output
    _try_register(f"{NS}::esimd_gemv_fp16",
                  lambda input, weight, output: torch.empty_like(output))
    _try_register(
        f"{NS}::esimd_gemv_fp16_gelu_mul",
        lambda input, weight, output: torch.empty_like(output),
    )
    # esimd_gemv_fp8_pert(input, weight, weight_scale, output) -> output
    _try_register(f"{NS}::esimd_gemv_fp8_pert",
                  lambda input, weight, weight_scale, output:
                  torch.empty_like(output))
    # esimd_gemm_fp8_pert(input, weight, weight_scale, output) -> output
    _try_register(f"{NS}::esimd_gemm_fp8_pert",
                  lambda input, weight, weight_scale, output:
                  torch.empty_like(output))
    # esimd_gemm_fp8_blockscale(input, weight, weight_scale, output,
    #                           block_n, block_k) -> output
    _try_register(f"{NS}::esimd_gemm_fp8_blockscale",
                  lambda input, weight, weight_scale, output, block_n, block_k:
                  torch.empty_like(output))
    # Mutates and returns output. Returning the same FakeTensor preserves the
    # alias declared by the external op schema.
    _try_register(
        f"{NS}::esimd_moe_gemm_fp8_blockscale",
        lambda input, weight, weight_scale, output, expert_idx,
        N, K, num_experts, block_n, block_k: output,
    )
    _try_register(f"{NS}::esimd_gemv_fp8_blockscale_fused2",
                  lambda input, w0, s0, o0, w1, s1, o1, block_n, block_k:
                  o0)
    _try_register(f"{NS}::esimd_gemv_fp8_blockscale_fp16_fused2",
                  lambda input, w0, s0, o0, w1, o1, block_n, block_k:
                  o0)
    _try_register(f"{NS}::esimd_norm_gemv_fp8_blockscale",
                  lambda x, z, norm_weight, gemv_weight, gemv_scale, output,
                  HV, V, eps: output)

    # --- MoE auxiliary -------------------------------------------------------
    # esimd_moe_topk(router_logits, top_values, top_indices, T) -> top_values
    _try_register(f"{NS}::esimd_moe_topk",
                  lambda router_logits, top_values, top_indices, T:
                  torch.empty_like(top_values))

    # --- moe_ops namespace (gemma4 fused MoE) --------------------------------
    # These are M==1 (decode) gated, so the M=256 diffusion canvas trace should
    # not hit them -- registered defensively so a future M==1 compiled path or
    # a different config does not crash tracing.
    MOE = "moe_ops"
    # moe_topk(logits, top_k, norm) -> (topk_idx int32, topk_weight fp16)
    def _moe_topk(logits, top_k, norm):
        n = logits.shape[0]
        idx = logits.new_empty((n, top_k), dtype=torch.int32)
        wts = logits.new_empty((n, top_k), dtype=torch.float16)
        return idx, wts
    _try_register(f"{MOE}::moe_topk", _moe_topk)

    # gelu_tanh fused forwards: out is [n_tokens, hidden] like x.
    _try_register(f"{MOE}::moe_forward_full_gelu_tanh_routed",
                  lambda x, topk_weights, topk_indices, gate_up_weight,
                  gate_up_scale, down_weight, down_scale, top_k,
                  n_routed_experts: torch.empty_like(x))
    _try_register(f"{MOE}::moe_forward_full_gelu_tanh_routed_decode",
                  lambda x, topk_weights, topk_indices, gate_up_weight,
                  gate_up_scale, down_weight, down_scale, top_k,
                  n_routed_experts: torch.empty_like(x))
    _try_register(f"{MOE}::moe_forward_full_gelu_tanh_decode",
                  lambda x, logits, gate_up_weight, gate_up_scale, down_weight,
                  down_scale, per_expert_scale, top_k, n_routed_experts:
                  torch.empty_like(x))
    _try_register(
        f"{MOE}::moe_forward_full_fp8_block",
        lambda x, logits, output, gate_up_weight, gate_up_scale,
        shared_gate_up_weight, shared_gate_up_scale, down_weight, down_scale,
        shared_down_weight, shared_down_scale, shared_expert_gate_weight,
        top_k, num_shared_experts, n_routed_experts: output)
    # moe_up_fp8_grouped -> [n_tokens*top_k, intermediate] (=gate_up_weight.size(1)//2)
    _try_register(
        f"{MOE}::moe_up_fp8_grouped",
        lambda x, gate_up_weight, gate_up_scale, expert_offsets, expert_tokens,
        top_k, n_routed_experts: x.new_empty(
            (x.shape[0] * top_k, gate_up_weight.shape[1] // 2)))
    # moe_down_fp8_grouped -> [n_tokens*top_k, hidden] (=down_weight.size(1))
    _try_register(
        f"{MOE}::moe_down_fp8_grouped",
        lambda intermediate, down_weight, down_scale, routing_weights,
        expert_offsets, expert_tokens, top_k, n_routed_experts:
        intermediate.new_empty((intermediate.shape[0], down_weight.shape[1])))
    _try_register(
        f"{MOE}::moe_forward_full_fp8_grouped",
        lambda x, gate_up_weight, gate_up_scale, down_weight, down_scale,
        routing_weights, expert_offsets, expert_tokens, top_k,
        n_routed_experts: torch.empty_like(x))

    logger.info_once("Registered fake impls for custom_esimd_kernels_vllm / "
                     "moe_ops ops (torch.compile / XPU graph support).")
