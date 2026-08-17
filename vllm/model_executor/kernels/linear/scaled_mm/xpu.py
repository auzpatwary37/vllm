# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Sequence

import torch

from vllm.model_executor.kernels.linear import (  # noqa: E501
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.esimd_utils import (
    ESIMD_AVAILABLE,
    disable_esimd_gemm,
    disable_esimd_gemv,
    esimd_gemm_fp8_pert,
    esimd_gemv_fp8_pert,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

# Upper bound on the decode batch (M) that takes the ESIMD GEMM fast path. The
# kernel becomes disproportionately slow above 64 tokens on XPU, so larger
# batches use the native FP8 GEMM fallback; prefill stays on the native path.
_ESIMD_GEMM_MAX_M = 64
# ESIMD remains faster for some small-M production shapes, while native oneDNN
# wins for others. Preserve the existing ESIMD default until shape-aware routing
# can select between them, while allowing users to opt into native oneDNN.
_ENABLE_ESIMD_FP8_PER_TENSOR_GEMM = (
    os.environ.get("ENABLE_ESIMD_FP8_PER_TENSOR_GEMM", "1") == "1"
)
_FP8_FALLBACK_M9_SHAPES = {
    "gate_up": (17408, 5120),
    "down": (5120, 8704),
    "qkvz": (8192, 5120),
    "ba": (48, 5120),
    "out": (5120, 3072),
}


def _configured_fp8_fallback_shapes() -> frozenset[tuple[int, int]]:
    raw_names = os.environ.get("VLLM_XPU_FP8_FALLBACK_SHAPE", "")
    names = {name.strip() for name in raw_names.split(",") if name.strip()}
    unknown = names.difference(_FP8_FALLBACK_M9_SHAPES)
    if unknown:
        valid = ", ".join(sorted(_FP8_FALLBACK_M9_SHAPES))
        invalid = ", ".join(sorted(unknown))
        raise ValueError(
            f"Unknown VLLM_XPU_FP8_FALLBACK_SHAPE value(s): {invalid}. "
            f"Valid values: {valid}"
        )
    return frozenset(_FP8_FALLBACK_M9_SHAPES[name] for name in names)


class XPUFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUFP8ScaledMM only support on XPU"
        return True, None

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        if c.weight_quant_key not in {kFp8StaticChannelSym, kFp8StaticTensorSym}:
            return (
                False,
                "XPUFP8ScaledMM only support per-channel and per-tensor quantization",
            )
        if c.weight_quant_key.dtype not in {torch.float8_e5m2, torch.float8_e4m3fn}:
            return False, "XPUFP8ScaledMM only support FP8 weight dtype"
        return True, None

    def __init__(
        self, c: FP8ScaledMMLinearLayerConfig, layer_param_names: Sequence[str]
    ) -> None:
        assert self.can_implement(c)[0]
        assert self.is_supported()[0]
        self.config = c
        self.layer_param_names = layer_param_names

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Store weight as [out, in]. This kernel's process_weights runs only on
        # the offline (pre-quantized checkpoint) path, where the outer
        # Fp8LinearMethod has already transposed once ([out,in] -> [in,out]);
        # this second .t() brings it back to [out, in]. The online path
        # (Fp8OnlineLinearMethod) stores scaled_fp8_quant's native [out, in]
        # directly and never calls this. Both paths therefore converge on
        # [out, in], which the ESIMD GEMV consumes copy-free and the gemm path
        # takes via weight.t().
        replace_parameter(layer, "weight", layer.weight.data.t())

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight  # [out, in]
        weight_scale = layer.weight_scale

        if getattr(layer, "_force_native_fp8", False):
            return torch.ops._xpu_C.fp8_gemm_w8a16(
                x, weight.t(), weight_scale, bias
            )

        fallback_shapes = _configured_fp8_fallback_shapes()
        if (
            fallback_shapes
            and x.shape[0] in (8, 9, 17)
            and tuple(weight.shape) in fallback_shapes
        ):
            return torch.ops._xpu_C.fp8_gemm_w8a16(
                x, weight.t(), weight_scale, bias
            )

        # ESIMD GEMV decode fast path (M == 1, per-tensor, no bias). The kernel
        # has no bias term, so only take it when bias is None. Everything else
        # (M > 1, or ESIMD off via DISABLE_ESIMD_GEMV) falls through to the gemm.
        if (
            ESIMD_AVAILABLE
            and not disable_esimd_gemv()
            and bias is None
            and x.shape[0] == 1
        ):
            # weight is [out, in] contiguous -- exactly what esimd_gemv_fp8_pert
            # wants (it reads via a bare data_ptr, no stride handling), so no
            # transpose/copy. All FP8 weights in this version are per-tensor
            # (scalar scale) -- assert so a future per-channel checkpoint fails
            # loudly rather than feeding the wrong layout to the per-tensor
            # kernel. Calibrated vs fp8_gemm_w8a16 on XPU (rel_err ~1.9e-4).
            assert weight_scale.numel() == 1, (
                "ESIMD FP8 GEMV expects per-tensor (scalar) weight_scale; "
                f"got {weight_scale.numel()} elements"
            )
            N = weight.shape[0]
            out = torch.empty(1, N, dtype=torch.float16, device=x.device)
            esimd_gemv_fp8_pert(x, weight, weight_scale, out)
            return out

        # ESIMD GEMM decode fast path (2 <= M <= 64, per-tensor, no bias).
        # Same [out, in] contiguous weight + scalar scale as the GEMV path, so it
        # too runs copy-free. K must be a multiple of 128: the kernel has no tail
        # handling, so non-aligned K (e.g. gemma4's 1056/704) would read garbage
        # -- gate it out and let those fall through to onednn. Covers every M>1
        # FP8 proj (qkv/o/in_proj_qkvz/in_proj_ba/MoE shared-expert/dense-MLP),
        # since v0.21.0 routes all of them through this one Linear kernel.
        # x must be fp16 (the kernel's only supported activation dtype).
        if (
            ESIMD_AVAILABLE
            and _ENABLE_ESIMD_FP8_PER_TENSOR_GEMM
            and not disable_esimd_gemm()
            and bias is None
            and 2 <= x.shape[0] <= _ESIMD_GEMM_MAX_M
            and x.dtype == torch.float16
            and weight_scale.numel() == 1
            and weight.shape[1] % 128 == 0
        ):
            M = x.shape[0]
            N = weight.shape[0]
            out = torch.empty(M, N, dtype=torch.float16, device=x.device)
            esimd_gemm_fp8_pert(x, weight, weight_scale, out)
            return out

        # gemm wants [in, out]; weight is [out, in] -> zero-copy transposed view.
        return torch.ops._xpu_C.fp8_gemm_w8a16(x, weight.t(), weight_scale, bias)

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        pass
