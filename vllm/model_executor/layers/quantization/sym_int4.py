# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SYM_INT4 weight-only quantization for XPU.

BF16/FP16 weights are quantized on the fly to GGML Q4_0 layout
(``qweight [N, K/8] int32`` + ``scale [N, K/group] fp16``, group size 32, with a
symmetric zero-point of 8) and executed through the vllm-xpu-kernels oneDNN
INT4 GEMM — the same IPEX-free backend the upstream ``gptq.py`` XPU path uses
(``transpose_onednn_woq_format`` + ``torch.ops._xpu_C.int4_gemm_w4a16``).

This is the downstream XPU ``sym_int4`` scheme, rebuilt on the v0.21.0 quant
API. It is structurally modeled on this repo's ``fp8.py`` (config dispatch +
streaming loader helpers); the GGML Q4_0 weight quantizer is kept because
vllm-xpu-kernels only ships activation quant + format conversion, not a weight
RTN-to-Q4_0 quantizer.

Scope of this module right now: the **Linear** and **FusedMoE** paths on the
legacy ``VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT=1`` load (full BF16 buffered on CPU,
then quantized in ``process_weights_after_loading``). The FusedMoE path runs
through vllm-xpu-kernels ``xpu_fused_moe(is_int4=True)`` (cutlass grouped INT4
GEMM). The meta-device streaming loader is added in a follow-up PR (Feature 2a);
until then both paths require ``VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT=1``.
"""

import ctypes
import os
from typing import Any, Optional

import torch
from torch.nn import Module
from torch.nn.parameter import Parameter

from vllm.envs import VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT, VLLM_QUANTIZE_Q40_LIB
from vllm.logger import init_logger
from vllm.model_executor.layers.esimd_utils import disable_esimd_int4
from vllm.model_executor.layers.fused_moe import (
    FusedMoE,
    FusedMoEConfig,
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.layer import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.fp8 import (
    CopyNumelCounter,
    _copy_missing_attrs,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import set_weight_attrs

logger = init_logger(__name__)

QK4_GROUP_SIZE: int = int(os.environ.get("VLLM_INT4_GROUP_SIZE", "128"))
QK4_PACK_FACTOR: int = 8


# ==============================================================================
#  GGML Q4_0 quantization kernel (CPU C library)
# ==============================================================================

_QLIB_CACHE = None


def _get_quant_lib():
    """Lazily load the Q4_0 quantization C library and set up argtypes.

    Singleton: the DLL is loaded once and reused for every layer.
    """
    global _QLIB_CACHE
    if _QLIB_CACHE is not None:
        return _QLIB_CACHE

    try:
        clib = ctypes.CDLL(VLLM_QUANTIZE_Q40_LIB)
    except OSError as e:
        raise RuntimeError(
            f"Failed to load required quantization lib at "
            f"{VLLM_QUANTIZE_Q40_LIB}: {e}"
        )

    # C signature:
    # (float *src, int32_t *qweight, ggml_fp16_t *scale,
    #  int out_features, int in_features, int block_size)
    clib.quantize_q4_0_to_qweight_and_scale.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    clib.quantize_q4_0_to_qweight_and_scale.restype = ctypes.c_size_t

    _QLIB_CACHE = clib
    return clib


def ggml_quantize_tensor(
    weight: torch.Tensor,
    out_qweight: torch.Tensor,
    out_scale: torch.Tensor,
    out_features: int,
    in_features: int,
    block_size: int = QK4_GROUP_SIZE,
    transpose: bool = True,
):
    """Quantize a 2D FP32 weight to GGML Q4_0 via the C library.

    Args:
        transpose: If True, transpose the outputs to column-major. The Linear
            method here passes ``transpose=False`` (keeping the row-major
            ``[out_features, ...]`` layout) and transposes explicitly afterward
            into the oneDNN ``[K/8, N]`` layout.
    """
    assert weight.dim() == 2
    assert out_qweight.shape == (out_features, in_features // QK4_PACK_FACTOR)
    assert out_scale.shape == (out_features, in_features // block_size)
    assert weight.dtype == torch.float32
    assert out_qweight.dtype == torch.int32
    assert out_scale.dtype == torch.float16
    assert out_qweight.is_contiguous()
    assert out_scale.is_contiguous()

    src = ctypes.cast(weight.data.data_ptr(), ctypes.POINTER(ctypes.c_float))
    qweight = ctypes.cast(
        out_qweight.data.data_ptr(), ctypes.POINTER(ctypes.c_int32)
    )
    scale = ctypes.cast(
        out_scale.data.data_ptr(), ctypes.POINTER(ctypes.c_uint16)
    )

    clib = _get_quant_lib()
    clib.quantize_q4_0_to_qweight_and_scale(
        src, qweight, scale, out_features, in_features, block_size
    )

    if transpose:
        out_qweight = out_qweight.transpose(0, 1).contiguous()
        out_scale = out_scale.transpose(0, 1).contiguous()

    return out_qweight, out_scale


# ==============================================================================
#  Config
# ==============================================================================


class SymInt4Config(QuantizationConfig):
    """Config for the XPU SYM_INT4 (GGML Q4_0 + oneDNN int4) scheme."""

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "sym_int4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SymInt4Config":
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional["QuantizeMethodBase"]:
        # The skip check is applied inside each layer-type branch so that
        # skipped layers get a type-correct unquantized method
        # (Linear vs FusedMoE), rather than always returning the Linear one.
        if isinstance(layer, LinearBase):
            if self._is_layer_skipped(prefix):
                return UnquantizedLinearMethod()
            return SymInt4LinearMethod(self)
        if isinstance(layer, FusedMoE):
            if self._is_layer_skipped(prefix):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            return XPUGPTQInt4LinearMoEMethod(self, layer.moe_config)
        return None

    @staticmethod
    def _is_layer_skipped(prefix: str) -> bool:
        # Vision / shared-expert branches stay in their original precision.
        # ``vision_experts`` is an explicit opt-back-in so MoE-style vision
        # towers are still quantized.
        modules_to_not_convert = [
            "visual",
            "vision",
            "vpm",
            "resampler",
            "shared_expert",
        ]
        modules_to_convert = ["vision_experts"]
        return any(key in prefix for key in modules_to_not_convert) and not any(
            key in prefix for key in modules_to_convert
        )


# ==============================================================================
#  Linear method
# ==============================================================================


class SymInt4LinearMethod(LinearMethodBase):
    """INT4 weight-only Linear method backed by the vllm-xpu-kernels oneDNN
    INT4 GEMM (IPEX-free, same backend as the upstream gptq.py XPU path).

    Currently supports the legacy ``VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT=1`` load:
    BF16 weights are buffered on CPU, moved onto XPU by ``device_loading_context``,
    quantized to GGML Q4_0, laid out for oneDNN (``transpose_onednn_woq_format``),
    and executed with ``torch.ops._xpu_C.int4_gemm_w4a16``.
    """

    def __init__(self, quant_config: SymInt4Config):
        self.quant_config = quant_config
        # Ensure the quantization lib is loadable as early as possible so a
        # misconfigured VLLM_QUANTIZE_Q40_LIB fails at setup, not mid-load.
        _get_quant_lib()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype

        if VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT:
            # Legacy path: buffer BF16 weights on CPU. They are moved onto XPU
            # by device_loading_context and quantized in
            # process_weights_after_loading.
            weight = ModelWeightParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition,
                    dtype=params_dtype,
                    device="cpu",
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("weight", weight)
            return

        # Streaming path (VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT=0): allocate the
        # weight on the meta device (zero real memory). A patched weight_loader
        # materializes it on the target device on the first shard, counts the
        # loaded elements, and quantizes in place once fully loaded -- releasing
        # the BF16 intermediate before the next layer starts loading.
        orig_weight_loader = weight_loader
        layer._load_device = torch.get_default_device()

        def patched_weight_loader(param, loaded_weight, *args, **kwargs):
            # First call: materialize the meta placeholder on the target device
            # and re-register the parameter so later loads write real storage.
            if not hasattr(layer, "_loaded_numel"):
                layer._loaded_numel = 0
                materialized = ModelWeightParameter(
                    data=torch.empty_like(
                        layer.weight, device=layer._load_device,
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=patched_weight_loader,
                )
                _copy_missing_attrs(layer.weight, materialized)
                materialized._streaming_patched = True
                layer.register_parameter("weight", materialized)

            # Refresh to the live parameter after potential re-registration.
            param = layer.weight

            # Detect tuple shard_id (GDN fused projections use
            # weight_loader_v2, which accepts tuple). The INT4 v1 weight_loader
            # cannot handle a tuple, so dispatch through weight_loader_v2.
            shard_id = kwargs.get("loaded_shard_id")
            if shard_id is None:
                shard_id = kwargs.get("shard_id")
            if shard_id is None and args:
                shard_id = args[0]

            copy_numel_counter = CopyNumelCounter()
            with copy_numel_counter:
                if (isinstance(shard_id, tuple)
                        and hasattr(layer, "weight_loader_v2")):
                    layer.weight_loader_v2(param, loaded_weight, shard_id)
                    res = None
                else:
                    res = orig_weight_loader(
                        param, loaded_weight, *args, **kwargs,
                    )
            layer._loaded_numel += copy_numel_counter.copied_numel

            # Fully loaded: quantize in place (this also sets the
            # _already_called_process_weights_after_loading flag) and release
            # the streaming bookkeeping before the next layer begins loading.
            if layer._loaded_numel >= layer.weight.numel():
                _quantize_linear_int4_inplace(layer)
                del layer._loaded_numel
                if hasattr(layer, "_load_device"):
                    del layer._load_device

            return res

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=params_dtype,
                device="meta",
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=patched_weight_loader,
        )
        weight._streaming_patched = True
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(
            layer, "_already_called_process_weights_after_loading", False
        ):
            return

        # Meta fallback: a layer whose streaming weight_loader never fired
        # (e.g. tied lm_head / skipped branch) still has its weight on meta.
        # Materialize zeros on the load device so the quantizer does not read
        # uninitialized / meta storage. No-op on the legacy CPU path.
        if (getattr(layer, "weight", None) is not None
                and layer.weight.device == torch.device("meta")):
            device = getattr(layer, "_load_device", torch.device("xpu"))
            wl = getattr(layer.weight, "weight_loader", None)
            materialized = ModelWeightParameter(
                data=torch.zeros_like(layer.weight, device=device),
                input_dim=1,
                output_dim=0,
                weight_loader=wl,
            )
            layer.register_parameter("weight", materialized)
            if hasattr(layer, "_load_device"):
                del layer._load_device

        _quantize_linear_int4_inplace(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # oneDNN INT4 GEMM (same op as gptq.py's XPU path). The bias is fused
        # by the kernel. qzeros holds the symmetric scalar 8 set up by
        # transpose_onednn_woq_format.
        reshaped_x = x.reshape(-1, x.shape[-1])
        # If the weight's K was zero-padded at quant time (in_features not a
        # multiple of QK4_GROUP_SIZE), zero-pad the activation to match so the
        # GEMM contracts over the same K; the padded weight cols are zero so
        # the extra K contributes nothing (math-exact).
        _k_pad = getattr(layer, "_int4_in_features_padded", None)
        if _k_pad is not None and reshaped_x.shape[-1] < _k_pad:
            reshaped_x = torch.nn.functional.pad(
                reshaped_x, (0, _k_pad - reshaped_x.shape[-1])
            )
        out = torch.ops._xpu_C.int4_gemm_w4a16(
            reshaped_x,
            layer.qweight,
            bias,
            layer.scales,
            layer.qzeros,
            QK4_GROUP_SIZE,
            None,
        )
        return out.reshape(x.shape[:-1] + (layer.qweight.shape[-1],))


def _register_linear_int4_layouts(
    layer: Module,
    qweight: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Register only the INT4 layouts enabled for linear execution."""
    # ESIMD views ([N, K/2] uint8) registered so ESIMD integration can reuse
    # the quantized weights without re-quantizing. When ESIMD INT4 is disabled,
    # avoid registering these params so the original N-major scale buffer can be
    # released after we materialize the oneDNN scale layout (different physical
    # order), reducing XPU memory usage.
    if not disable_esimd_int4():
        layer.weight_esimd = Parameter(qweight.view(torch.uint8), requires_grad=False)
        layer.scale_esimd = Parameter(scale, requires_grad=False)

    # oneDNN / gptq.py uses a logical [K/8, N] tensor whose K-packed
    # dimension is contiguous (stride 1). The transpose view already has the
    # required strides and the same N-major physical byte order ESIMD uses, so
    # keep it as an alias instead of allocating a duplicate weight tensor.
    layer.qweight = Parameter(qweight.t(), requires_grad=False)
    # Runtime scales are consumed by oneDNN in contiguous [K/group, N] order,
    # which differs physically from ESIMD's contiguous [N, K/group] order.
    layer.scales = Parameter(scale.t().contiguous(), requires_grad=False)


def _quantize_linear_int4_inplace(layer: Module) -> None:
    """Quantize a Linear layer's BF16/FP16 weight to INT4 for the oneDNN backend.

    The BF16 weight (on CPU, or temporarily moved to XPU by
    ``device_loading_context``) is upcast to FP32 on CPU and quantized to GGML
    Q4_0 via the C library. The int32 qweight + fp16 scales are moved onto XPU
    and registered in the gptq.py layout (``qweight [K/8, N]``,
    ``scales [K/group, N]``, plus a ``qzeros`` placeholder), then
    ``transpose_onednn_woq_format`` lays them out for the oneDNN int4 GEMM
    (symmetric => qzeros becomes the scalar 8 the kernel broadcasts).
    """
    from vllm_xpu_kernels.quantization._quantize_convert import (
        transpose_onednn_woq_format,
    )

    bf16 = layer.weight.data
    out_features = bf16.shape[0]
    in_features = bf16.shape[1]

    if bf16.device.type == "xpu":
        # Pull to CPU before the BF16->FP32 upcast so the FP32 temporary never
        # lives on XPU (``bf16.float().cpu()`` would briefly hold BF16 + FP32).
        bf16_cpu = bf16.cpu()
        layer.weight = None
        del bf16
        try:
            torch.xpu.empty_cache()
        except Exception:
            pass
        weight_cpu = bf16_cpu.float().contiguous()
        del bf16_cpu
    else:
        weight_cpu = bf16.float().contiguous()

    # GGML Q4_0 needs in_features (the GEMM K / reduction dim) to be a multiple
    # of QK4_GROUP_SIZE, else the C lib writes ceil(K/group) scale groups into a
    # floor-sized buffer -> heap corruption. Some down_proj layers (e.g.
    # DiffusionGemma mlp/self_conditioning in=2112, vision in=4304) violate this.
    # Zero-pad K to a multiple; the padded weight columns are zero so the int4
    # GEMM result is unchanged once apply() zero-pads x to the same K (extra
    # K contributes 0*x = 0). Stash orig/padded K so apply() can pad the input.
    in_features_orig = in_features
    in_features = ((in_features + QK4_GROUP_SIZE - 1) // QK4_GROUP_SIZE) * QK4_GROUP_SIZE
    if in_features != in_features_orig:
        weight_cpu = torch.nn.functional.pad(
            weight_cpu, (0, in_features - in_features_orig)
        ).contiguous()
    layer._int4_in_features_orig = in_features_orig
    layer._int4_in_features_padded = in_features

    qweight = torch.zeros(
        (out_features, in_features // QK4_PACK_FACTOR),
        dtype=torch.int32,
        device="cpu",
    )
    scale = torch.zeros(
        (out_features, in_features // QK4_GROUP_SIZE),
        dtype=torch.float16,
        device="cpu",
    )
    # transpose=False keeps the ggml [N, K/8] / [N, K/group] layout; we
    # transpose below to the [K/8, N] / [K/group, N] layout oneDNN expects.
    qweight, scale = ggml_quantize_tensor(
        weight_cpu,
        qweight,
        scale,
        out_features,
        in_features,
        block_size=QK4_GROUP_SIZE,
        transpose=False,
    )
    del weight_cpu

    qweight_xpu = qweight.to("xpu")
    scale_xpu = scale.to("xpu")
    del qweight, scale

    _register_linear_int4_layouts(layer, qweight_xpu, scale_xpu)
    # Symmetric qzeros placeholder; transpose_onednn_woq_format overwrites it
    # with the scalar 8 for the "gptq" symmetric case.
    layer.qzeros = Parameter(
        torch.zeros(
            in_features // QK4_GROUP_SIZE,
            out_features // QK4_PACK_FACTOR,
            dtype=torch.int32,
            device=qweight_xpu.device,
        ),
        requires_grad=False,
    )
    # Drop the now-quantized BF16 weight parameter.
    layer.weight = None

    transpose_onednn_woq_format(layer, "gptq", True)
    layer._already_called_process_weights_after_loading = True


# ==============================================================================
#  FusedMoE method
# ==============================================================================


def _quantize_moe_int4_side_inplace(layer: Module, which: str) -> None:
    """Quantize one MoE side (``w13`` or ``w2``) of a layer to GGML Q4_0.

    The BF16 weight ``[E, N, K]`` (on CPU, or moved to XPU by
    ``device_loading_context``) is quantized per expert to int32 qweight
    ``[E, N, K/8]`` + fp16 scales ``[E, N, K/group]``.

    The quantized result is stored under NEW names ``<which>_qweight`` /
    ``<which>_qscales`` and the original ``<which>_weight`` is cleared to None.
    This is deliberate: ``process_weights_after_loading`` runs inside
    ``device_loading_context``, which records every parameter that started on
    CPU and moves it BACK to CPU on exit (keyed by name). The BF16 buffers were
    created on CPU, so reusing the ``<which>_weight`` name for the quantized XPU
    tensor would get it dragged back to CPU — leaving weights on CPU while
    scales stay on XPU, and the cutlass int4 GEMM then crashes on the
    cross-device pointers. New names are not in that record, so they stay on XPU.
    The final modular-kernel weights must use the standard ``w13_weight`` /
    ``w2_weight`` names.  They are marked ``_vllm_keep_on_device`` when those
    names are restored below, so ``device_loading_context`` can distinguish
    permanent quantized inference weights from the original CPU staging
    parameters and avoid moving them back to CPU/UVA.
    """
    assert which in ("w13", "w2"), f"unknown side {which!r}"
    weight_name = f"{which}_weight"
    qweight_name = f"{which}_qweight"
    scale_name = f"{which}_qscales"

    src = getattr(layer, weight_name).data
    if src.dim() != 3:
        raise RuntimeError(
            f"expected 3D MoE weight for {weight_name}, got {tuple(src.shape)}"
        )
    # GGML Q4_0 quant (group_size=QK4_GROUP_SIZE) requires the reduction dim
    # (in_features) to be a multiple of the group size; the C lib writes
    # ceil(K/group) scale groups, so a non-multiple K overflows the scales
    # buffer -> heap corruption. Whether a given MoE shape violates this
    # depends on QK4_GROUP_SIZE (e.g. DiffusionGemma's intermediate=704 -> 352
    # per TP=2 rank: 352 % 128 = 96 needs padding, but 352 % 32 = 0 does not).
    # Keep this guard so any group size / shape combination stays safe.
    # Zero-pad the inter dim up to a multiple of QK4_GROUP_SIZE. Padding is
    # MATH-EXACT: w13's extra gate/up rows are zero (gemm1 -> act(0)*0 = 0 for
    # act-and-mul) and w2's extra columns are zero (down reduces 0*x = 0); the
    # kernel derives inter_size from the (padded) weight shape, so the internal
    # intermediate is padded consistently and no kernel change is needed. w13 is
    # [E, 2I, H] (pad the 2I out dim, per gate/up half); w2 is [E, H, I] (pad the
    # I in dim). H is already a multiple of the group size for current targets.
    if which == "w2":
        _I = src.shape[2]
        _I_pad = ((_I + QK4_GROUP_SIZE - 1) // QK4_GROUP_SIZE) * QK4_GROUP_SIZE
        if _I_pad != _I:
            src = torch.nn.functional.pad(src, (0, _I_pad - _I))  # pad last dim
    else:  # w13: [E, 2I, H] -> pad each of gate/up halves' I dim
        _twoI = src.shape[1]
        _I = _twoI // 2
        _I_pad = ((_I + QK4_GROUP_SIZE - 1) // QK4_GROUP_SIZE) * QK4_GROUP_SIZE
        if _I_pad != _I:
            E_, _, H_ = src.shape
            src = src.reshape(E_, 2, _I, H_)
            src = torch.nn.functional.pad(src, (0, 0, 0, _I_pad - _I))
            src = src.reshape(E_, 2 * _I_pad, H_).contiguous()
    E_all, out_features, in_features = src.shape
    num_loop = getattr(layer, "local_num_experts", E_all)

    # Pull BF16 to CPU once (BF16 is half of FP32) and release XPU storage
    # before allocating the quantized result, keeping XPU peak low.
    if src.device.type == "xpu":
        src_cpu = src.cpu().contiguous()
        setattr(layer, weight_name, None)
        del src
        try:
            torch.xpu.empty_cache()
        except Exception:
            pass
    else:
        src_cpu = src

    qweight = torch.zeros(
        E_all,
        out_features,
        in_features // QK4_PACK_FACTOR,
        dtype=torch.int32,
        device="cpu",
    )
    scales = torch.zeros(
        E_all,
        out_features,
        in_features // QK4_GROUP_SIZE,
        dtype=torch.float16,
        device="cpu",
    )
    # Experts outside [0, num_loop) are not local; their slices stay zero.
    # Quantize into the per-expert output slices directly: qweight[e]/scales[e]
    # are already contiguous with the expected [N, K/8] / [N, K/group] shape, so
    # no extra per-expert buffers + copies are needed. transpose=False keeps the
    # row-major layout the oneDNN / cutlass int4 path expects (verified against
    # the dequant reference).
    for e in range(num_loop):
        ggml_quantize_tensor(
            src_cpu[e].float().contiguous(),
            qweight[e],
            scales[e],
            out_features,
            in_features,
            block_size=QK4_GROUP_SIZE,
            transpose=False,
        )
    del src_cpu
    # Clear the original CPU-born BF16 parameter so device_loading_context does
    # not later move our XPU quantized weight back to CPU (see docstring).
    setattr(layer, weight_name, None)

    # Keep the same conversion path and XPU allocation layout as the original
    # XpuFusedMoe implementation.  It converts these packed two's-complement
    # nibbles to the signed-magnitude representation expected by CUTLASS once,
    # when the expert implementation is initialized.
    qweight_xpu = qweight.to("xpu").view(torch.uint8)
    scales_xpu = scales.to("xpu")
    del qweight, scales

    # Store under NEW names so device_loading_context leaves them on XPU.
    setattr(
        layer,
        qweight_name,
        torch.nn.Parameter(qweight_xpu, requires_grad=False),
    )
    setattr(
        layer,
        scale_name,
        torch.nn.Parameter(scales_xpu, requires_grad=False),
    )


class XPUGPTQInt4LinearMoEMethod(FusedMoEMethodBase):
    """INT4 FusedMoE method backed by vllm-xpu-kernels ``xpu_fused_moe``
    (``is_int4=True`` -> cutlass grouped INT4 GEMM, IPEX-free).

    Like the Linear method this currently supports the legacy
    ``VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT=1`` load only; the meta-device streaming
    loader is added in a follow-up PR.
    """

    def __init__(self, quant_config: SymInt4Config, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        # Ensure the quantization lib is loadable at setup, not mid-load.
        _get_quant_lib()

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> Optional[FusedMoEQuantConfig]:
        from vllm.model_executor.layers.fused_moe.config import (
            int4_w4a16_moe_quant_config,
        )

        return int4_w4a16_moe_quant_config(
            w1_scale=layer.w13_qscales,
            w2_scale=layer.w2_qscales,
            w1_zp=None,
            w2_zp=None,
            block_shape=[1, QK4_GROUP_SIZE],
        )

    def _setup_modular_kernel(self, layer: FusedMoE) -> None:
        from vllm.model_executor.layers.fused_moe.all2all_utils import (
            maybe_make_prepare_finalize,
        )
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
            XPUExpertsInt4,
        )
        from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare_finalize = maybe_make_prepare_finalize(
            moe=self.moe,
            quant_config=self.moe_quant_config,
            routing_tables=layer._maybe_init_expert_routing_tables(),
            allow_new_interface=True,
        )
        assert prepare_finalize is not None
        experts = XPUExpertsInt4(self.moe, self.moe_quant_config)
        self.moe_kernel = FusedMoEKernel(
            prepare_finalize,
            experts,
            shared_experts=layer.shared_experts,
            inplace=not self.moe.disable_inplace,
        )

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layer.num_experts = num_experts
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None
        # NOTE: hidden_size / intermediate_size_per_partition are read-only
        # @property on FusedMoE (backed by moe_config), so we cannot assign
        # them. Stash the create_weights args under private names for the
        # quantize helper instead.
        layer._int4_hidden_size = hidden_size
        layer._int4_intermediate_size = intermediate_size_per_partition

        # w13 is built as [E, 2I, H] (gate+up fused), which assumes an
        # act-and-mul activation (e.g. SiLU). All current sym_int4 targets
        # (qwen3_moe / qwen3_5_moe) are act-and-mul; the FP8 MoE path makes the
        # same assumption. Fail loud rather than silently allocating the wrong
        # shape for a non-act-and-mul MoE. (Applies to both load paths.)
        if not self.moe.is_act_and_mul:
            raise NotImplementedError(
                "sym_int4 MoE only supports act-and-mul activations "
                "(is_act_and_mul=True); got is_act_and_mul=False."
            )

        if VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT:
            # Legacy path: full BF16 buffers on CPU. device_loading_context
            # moves them onto XPU prior to process_weights_after_loading. w13
            # is [E, 2I, H]; w2 is [E, H, I].
            w13_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    2 * intermediate_size_per_partition,
                    hidden_size,
                    dtype=params_dtype,
                    device="cpu",
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight", w13_weight)
            set_weight_attrs(w13_weight, extra_weight_attrs)

            w2_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    dtype=params_dtype,
                    device="cpu",
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight", w2_weight)
            set_weight_attrs(w2_weight, extra_weight_attrs)
            return

        # Streaming path (VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT=0): allocate w13 /
        # w2 on the meta device and install a patched weight_loader that
        # materializes each side on the target device on its first shard,
        # counts loaded elements per side independently, and quantizes each
        # side in place the moment it is fully loaded -- releasing the BF16
        # intermediate before the next layer starts loading.
        layer._load_device = torch.get_default_device()
        orig_weight_loader = extra_weight_attrs.get("weight_loader")

        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=params_dtype,
                device="meta",
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=params_dtype,
                device="meta",
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)

        def patched_moe_weight_loader(param, loaded_weight, *args, **kwargs):
            shard_id = kwargs.get("shard_id")
            if shard_id is None and len(args) >= 2:
                shard_id = args[1]
            is_w13 = shard_id in ("w1", "w3")

            if is_w13 and not hasattr(layer, "_w13_materialized"):
                layer._w13_materialized = True
                layer._w13_loaded_numel = 0
                new_w13 = torch.nn.Parameter(
                    torch.empty_like(
                        layer.w13_weight, device=layer._load_device,
                    ),
                    requires_grad=False,
                )
                new_attrs = dict(extra_weight_attrs)
                new_attrs["weight_loader"] = patched_moe_weight_loader
                set_weight_attrs(new_w13, new_attrs)
                layer.register_parameter("w13_weight", new_w13)

            if (not is_w13) and not hasattr(layer, "_w2_materialized"):
                layer._w2_materialized = True
                layer._w2_loaded_numel = 0
                new_w2 = torch.nn.Parameter(
                    torch.empty_like(
                        layer.w2_weight, device=layer._load_device,
                    ),
                    requires_grad=False,
                )
                new_attrs = dict(extra_weight_attrs)
                new_attrs["weight_loader"] = patched_moe_weight_loader
                set_weight_attrs(new_w2, new_attrs)
                layer.register_parameter("w2_weight", new_w2)

            if (hasattr(layer, "_w13_materialized")
                    and hasattr(layer, "_w2_materialized")
                    and hasattr(layer, "_load_device")):
                del layer._load_device

            param = layer.w13_weight if is_w13 else layer.w2_weight

            copy_numel_counter = CopyNumelCounter()
            with copy_numel_counter:
                res = orig_weight_loader(
                    param, loaded_weight, *args, **kwargs,
                )

            if is_w13:
                layer._w13_loaded_numel += copy_numel_counter.copied_numel
                if layer._w13_loaded_numel >= layer.w13_weight.numel():
                    _quantize_moe_int4_side_inplace(layer, "w13")
                    del layer._w13_loaded_numel
            else:
                layer._w2_loaded_numel += copy_numel_counter.copied_numel
                if layer._w2_loaded_numel >= layer.w2_weight.numel():
                    _quantize_moe_int4_side_inplace(layer, "w2")
                    del layer._w2_loaded_numel

            # Both sides quantized: XpuFusedMoe is built lazily on first apply
            # (release version), so we just clear the cached impl and mark this
            # layer done so process_weights_after_loading short-circuits.
            if (not hasattr(layer, "_w13_loaded_numel")
                    and not hasattr(layer, "_w2_loaded_numel")
                    and getattr(layer, "_w13_materialized", False)
                    and getattr(layer, "_w2_materialized", False)):
                self._fused_moe_impl = None
                layer.w13_weight = torch.nn.Parameter(
                    layer.w13_qweight, requires_grad=False
                )
                layer.w2_weight = torch.nn.Parameter(
                    layer.w2_qweight, requires_grad=False
                )
                # These replace UVA staging parameters with the permanent
                # inference weights.  Keep them on XPU when the surrounding
                # device_loading_context restores the original parameters.
                layer.w13_weight._vllm_keep_on_device = True
                layer.w2_weight._vllm_keep_on_device = True
                layer.w13_qweight = None
                layer.w2_qweight = None
                self._setup_modular_kernel(layer)
                layer._already_called_process_weights_after_loading = True

            return res

        patched_attrs = dict(extra_weight_attrs)
        patched_attrs["weight_loader"] = patched_moe_weight_loader
        set_weight_attrs(w13_weight, patched_attrs)
        set_weight_attrs(w2_weight, patched_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(
            layer, "_already_called_process_weights_after_loading", False
        ):
            return
        # hidden_size is the reduction dim for w13 and must be a group multiple
        # (not padded here -- all current targets satisfy it). The intermediate
        # dim is zero-padded to a group multiple inside the quantize helper
        # (see _quantize_moe_int4_side_inplace), so it no longer needs to be a
        # multiple up front.
        assert layer._int4_hidden_size % QK4_GROUP_SIZE == 0, (
            f"sym_int4 MoE requires hidden_size % {QK4_GROUP_SIZE} == 0 "
            f"(got {layer._int4_hidden_size}); the intermediate dim is "
            f"zero-padded to a multiple automatically."
        )

        # Meta fallback for sides whose streaming weight_loader never fired
        # (skipped / tied branches). Materialize zeros so the quantizer does
        # not read meta storage. No-op on the legacy CPU path.
        for _name in ("w13_weight", "w2_weight"):
            _p = getattr(layer, _name, None)
            if _p is not None and _p.device == torch.device("meta"):
                _dev = getattr(layer, "_load_device", torch.device("xpu"))
                setattr(layer, _name, torch.nn.Parameter(
                    torch.zeros_like(_p, device=_dev), requires_grad=False,
                ))
        if hasattr(layer, "_load_device"):
            del layer._load_device

        _quantize_moe_int4_side_inplace(layer, "w13")
        _quantize_moe_int4_side_inplace(layer, "w2")
        # XpuFusedMoe is built lazily on first apply (it mutates the weights via
        # implement_zp and caches the impl on the method instance).
        self._fused_moe_impl = None
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_qweight, requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            layer.w2_qweight, requires_grad=False
        )
        # These replace UVA staging parameters with the permanent inference
        # weights.  Keep them on XPU when device_loading_context exits.
        layer.w13_weight._vllm_keep_on_device = True
        layer.w2_weight._vllm_keep_on_device = True
        layer.w13_qweight = None
        layer.w2_qweight = None
        self._setup_modular_kernel(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: FusedMoE,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert self.moe_kernel is not None, (
            "sym_int4 MoE modular kernel was not initialized after weight loading"
        )
        experts = self.moe_kernel.fused_experts
        # Keep base-model requests on the original XPU fused-MoE fast path.
        # The modular prepare/finalize path is needed only while routed-expert
        # LoRA is active; using it for ordinary requests adds appreciable
        # per-layer decode overhead without changing the computation.
        lora_context = getattr(experts, "_lora_context", None)
        if lora_context is None or lora_context.punica_wrapper.no_lora:
            from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

            if self._fused_moe_impl is None:
                self._fused_moe_impl = XpuFusedMoe(
                    w13=layer.w13_weight,
                    w13_scales=layer.w13_qscales,
                    w13_bias=None,
                    w2=layer.w2_weight,
                    w2_scales=layer.w2_qscales,
                    w2_bias=None,
                    n_experts_per_token=topk_ids.size(-1),
                    activation=layer.activation.value,
                    num_experts=layer.local_num_experts,
                    ep_rank=self.moe.ep_rank,
                    ep_size=self.moe.ep_size,
                    is_int4=True,
                )
            output = torch.empty_like(x)
            self._fused_moe_impl.apply(
                output=output,
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
            )
            return output

        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            expert_map=layer.expert_map,
            shared_experts_input=shared_experts_input,
        )
