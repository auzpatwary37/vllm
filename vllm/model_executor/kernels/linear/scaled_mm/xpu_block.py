# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.esimd_utils import (
    ESIMD_AVAILABLE,
    esimd_gemm_fp8_blockscale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
)
from vllm.platforms import current_platform

from .BlockScaledMMLinearKernel import (
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from ..base import MMLinearKernel

# At and above this M, the ESIMD block GEMV (a K-split, bandwidth-bound decode
# kernel) stops being competitive because it never uses the XMX matrix engine.
# Qwen3.6-27B's five calibrated projection shapes cross over earlier at M=4;
# 35B-A3B projections do not. When the XPU extension has grouped-scale W8A16
# support, both oneDNN cases consume the checkpoint FP8 weight and exact
# 128x128 scales directly.
_ONEDNN_BLOCK_GEMM_MIN_M = 8
_ONEDNN_QWEN36_27B_MIN_M = 4
_ONEDNN_QWEN36_27B_SHAPES = {
    (7168, 5120),
    (5120, 3072),
    (17408, 5120),
    (5120, 8704),
    (8192, 5120),
}


class XPUFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    """FP8 block-scaled linear for Intel XPU (DeepSeek 128x128 weight blocks).

    Uses ESIMD ``esimd_gemm_fp8_blockscale`` below the grouped-oneDNN crossover
    and grouped oneDNN W8A16 at and above it. When grouped-scale W8A16 is
    available, both paths consume the fp8_e4m3 weight with its exact 128x128
    block scale (``weight_scale_inv``) while the activation remains fp16. For
    XPU extensions without that support, the oneDNN compatibility fallback
    dequantizes the weight to a temporary fp16 tensor for that invocation.
    Because the activation is not quantized, ``apply_input_quant`` is False --
    the base ``apply_weights`` passes the raw activation through as ``A`` and a
    dummy ``As``.

    Weight layout: the block branch of ``Fp8LinearMethod`` leaves the weight as
    ``[N, K]`` fp8 (row-major, no transpose) and the scale as
    ``[ceil(N/128), ceil(K/128)]`` fp32, which is exactly what the kernel reads.

    Decode fusion status: the RMSNorm+projection GEMV decode fusions in
    qwen3_next.py originally required ``weight_scale.numel()==1`` (per-tensor),
    so block weights (which carry ``weight_scale_inv``) fell back to a separate
    launch per norm/projection. The GDN and attention input-norm paths
    (``_fused_gdn_input_proj``, ``_fused_attn_input_proj``) now have block
    branches, and the post-attention RMSNorm + MoE router GEMV is folded into
    one launch for block as well (``_moe_norm_esimd_ok`` accepts
    ``_moe_block_esimd_ok``); the router gate is per-tensor FP8 in both cases,
    so the existing ``esimd_resadd_norm_gemv_fp8_pert`` kernel is reused.

    Remaining known gaps:

    - The fused post-attn norm + router kernel is M==1 only, so batch>1 decode
      still runs the unfused norm + gate GEMV. Extending it needs a multi-row
      variant of ``resadd_norm_gemv_fp8_pert_v2_host``.
    - ``VLLM_XPU_ENABLE_XPU_GRAPH=1`` (PIECEWISE) has measured *worse* block
      decode TPOT than eager in this configuration; it is not a substitute for
      reducing launch count.
    """

    # Activation stays fp16 -- no per-token-group quantization step.
    apply_input_quant = False

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        # Skip the base Fp8BlockScaledMMLinearKernel.__init__, which builds a
        # QuantFP8 CustomOp (needs a vLLM config context and dispatches a
        # forward). This kernel keeps the activation in fp16
        # (apply_input_quant=False), so quant_fp8 is never used -- only
        # weight_group_shape and use_triton are needed downstream.
        MMLinearKernel.__init__(self, config)
        self.weight_group_shape = config.weight_quant_key.scale.group_shape
        self.use_triton = False

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Apply the XPU W8A16 kernel without dynamic-quant bookkeeping.

        The generic block implementation builds an ``FP8BlockParams``
        dataclass and reads activation-quantization attributes on every linear
        invocation. This XPU kernel always consumes fp16 activations directly,
        so those objects and branches are dead work on the decode hot path.
        """
        weight = layer.weight
        weight_scale = getattr(layer, "weight_scale_inv", None)
        if weight_scale is None:
            weight_scale = layer.weight_scale

        input_2d = x.view(-1, x.shape[-1])
        output = self.apply_block_scaled_mm(
            A=input_2d,
            B=weight,
            # The W8A16 implementation does not consume activation scales.
            # Keep a concrete tensor for the abstract interface without
            # allocating a per-call placeholder.
            As=weight_scale,
            Bs=weight_scale,
        )
        if bias is not None:
            output = output + bias
        if output.dtype != self.config.out_dtype:
            output = output.to(dtype=self.config.out_dtype)
        return output.view(*x.shape[:-1], weight.shape[0])

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUFp8BlockScaledMM is only supported on XPU"
        if not ESIMD_AVAILABLE or esimd_gemm_fp8_blockscale is None:
            return (
                False,
                "custom_esimd_kernels_vllm (esimd_gemm_fp8_blockscale) unavailable",
            )
        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason

        act_group = config.activation_quant_key.scale.group_shape
        if act_group != GroupShape(1, 128):
            return (
                False,
                "Supports only dynamic per-token-group activation with "
                f"group_shape=(1,128); got {act_group}.",
            )

        weight_group = config.weight_quant_key.scale.group_shape
        if weight_group != GroupShape(128, 128):
            return (
                False,
                f"Supports only 128x128 weight block scale; got {weight_group}.",
            )

        if config.weight_quant_key.dtype != torch.float8_e4m3fn:
            return (
                False,
                "Supports only float8_e4m3fn weight dtype; got "
                f"{config.weight_quant_key.dtype}.",
            )
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # A: [M, K] activation (fp16/bf16, un-quantized -- apply_input_quant=False)
        # B: [N, K] fp8_e4m3 weight   Bs: [ceil(N/128), ceil(K/128)] fp32 block scale
        block_n, block_k = self.weight_group_shape
        block_n = int(block_n)
        block_k = int(block_k)

        # Decode activations already arrive as contiguous fp16 and checkpoint
        # block scales are already contiguous fp32. Avoid routing those common
        # cases through Tensor.to()/contiguous() on every projection: even
        # when they are no-ops, the XPU dispatcher performs allocation-property
        # queries and adds measurable host submission latency at small M.
        A16 = (
            A
            if A.dtype == torch.float16 and A.is_contiguous()
            else A.to(torch.float16).contiguous()
        )
        M = A16.shape[0]
        N, K = B.shape

        # Prefill / large-M path. Consume the checkpoint FP8 weight and its
        # exact 128x128 scale grid directly in oneDNN. B is stored as [N, K],
        # while oneDNN consumes its zero-copy [K, N] transpose. Runtime scales
        # must be row-major [K / block_k, N / block_n], so materialize only the
        # small transposed scale grid. No dequantized weight or persistent
        # transposed-scale tensor is created.
        use_onednn = M >= _ONEDNN_BLOCK_GEMM_MIN_M or (
            M >= _ONEDNN_QWEN36_27B_MIN_M
            and (N, K) in _ONEDNN_QWEN36_27B_SHAPES
        )
        if (
            use_onednn
            and N % block_n == 0
            and K % block_k == 0
        ):
            if (
                block_n == block_k
                and hasattr(torch.ops._xpu_C, "fp8_gemm_w8a16")
            ):
                return torch.ops._xpu_C.fp8_gemm_w8a16(
                    A16,
                    B.t(),
                    Bs.to(torch.float32).t().contiguous(),
                    None,
                    block_k,
                )

            # Compatibility fallback for kernels without two-dimensional
            # grouped-scale W8A16 support.
            Nb = N // block_n
            Kb = K // block_k
            # Dequant in fp16: w[n,k] = wq[n,k] * Bs[n//bn, k//bk]. Scale is
            # broadcast over each block_n x block_k tile.
            w16 = B.to(torch.float16).view(Nb, block_n, Kb, block_k)
            w16 = w16 * Bs.to(torch.float16).view(Nb, 1, Kb, 1)
            w16 = w16.view(N, K)
            return torch.matmul(A16, w16.t())

        # Decode / small-M path: fp8-in bandwidth-optimal ESIMD block GEMV.
        # The ESIMD kernel consumes fp16 activation + fp32 scale via bare
        # data_ptr reads, so make the layouts explicit and contiguous.
        Bs32 = (
            Bs
            if Bs.dtype == torch.float32 and Bs.is_contiguous()
            else Bs.to(torch.float32).contiguous()
        )
        out = torch.empty(M, N, dtype=torch.float16, device=A16.device)
        esimd_gemm_fp8_blockscale(A16, B, Bs32, out, block_n, block_k)
        return out
