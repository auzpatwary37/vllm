# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import statistics
import time
from dataclasses import dataclass

import torch
import vllm_xpu_kernels._xpu_C  # noqa: F401
from custom_esimd_kernels_vllm import esimd_gemm_fp8_pert


@dataclass(frozen=True)
class Shape:
    model: str
    projection: str
    n: int
    k: int


SHAPES = (
    Shape("gemma4-26b-a4b", "qkv", 4096, 2816),
    Shape("gemma4-31b", "qkv", 8192, 5376),
    Shape("gemma4-31b", "o_proj", 5376, 4096),
    Shape("gemma4-31b", "gate_up", 21504, 5376),
    Shape("gemma4-31b", "down", 5376, 10752),
    Shape("gemma4-31b", "gdn_in", 10240, 5376),
    Shape("gemma4-31b", "gdn_out", 5376, 8192),
    Shape("qwen3.6-27b", "qkv", 7168, 5120),
    Shape("qwen3.6-27b", "o_proj", 5120, 3072),
    Shape("qwen3.6-27b", "gate_up", 17408, 5120),
    Shape("qwen3.6-27b", "down", 5120, 8704),
    Shape("qwen3.6-27b", "gdn_in", 8192, 5120),
    Shape("qwen3.6-35b-a3b", "qkv", 4608, 2048),
)


def benchmark(
    fn,
    *,
    warmups: int,
    iterations: int,
    repeats: int,
) -> float:
    for _ in range(warmups):
        fn()
    torch.xpu.synchronize()

    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.xpu.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / iterations)
    return statistics.median(samples)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare XPU ESIMD and native oneDNN W8A16 FP8 GEMMs."
    )
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--m-values", default="64,65,96,128")
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output")
    parser.add_argument(
        "--max-esimd-over-native",
        type=float,
        help="Exit nonzero if any measured ratio exceeds this value.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.xpu.is_available():
        raise RuntimeError("This benchmark requires an Intel XPU")

    selected_shapes = [
        shape for shape in SHAPES if args.models is None or shape.model in args.models
    ]
    if not selected_shapes:
        raise ValueError("No shapes matched --models")

    m_values = [int(value) for value in args.m_values.split(",")]
    rows = [
        "\t".join(
            (
                "model",
                "projection",
                "M",
                "N",
                "K",
                "esimd_us",
                "native_us",
                "esimd_over_native",
                "max_abs_diff",
            )
        )
    ]
    threshold_failures = []

    for shape in selected_shapes:
        weight_fp16 = torch.randn(
            shape.n,
            shape.k,
            dtype=torch.float16,
            device="xpu",
        )
        weight = weight_fp16.to(torch.float8_e4m3fn)
        del weight_fp16
        scale = torch.ones(1, dtype=torch.float32, device="xpu")

        for m in m_values:
            inputs = torch.randn(
                m,
                shape.k,
                dtype=torch.float16,
                device="xpu",
            )
            correctness_output = torch.empty(
                m,
                shape.n,
                dtype=torch.float16,
                device="xpu",
            )

            def run_esimd(
                inputs=inputs,
                weight=weight,
                scale=scale,
            ):
                output = torch.empty(
                    inputs.shape[0],
                    weight.shape[0],
                    dtype=torch.float16,
                    device=inputs.device,
                )
                return esimd_gemm_fp8_pert(inputs, weight, scale, output)

            def run_native(inputs=inputs, weight=weight, scale=scale):
                return torch.ops._xpu_C.fp8_gemm_w8a16(
                    inputs,
                    weight.t(),
                    scale,
                    None,
                    0,
                )

            esimd_gemm_fp8_pert(inputs, weight, scale, correctness_output)
            native_output = run_native()
            torch.xpu.synchronize()
            max_abs_diff = (correctness_output - native_output).abs().max().item()

            esimd_us = benchmark(
                run_esimd,
                warmups=args.warmups,
                iterations=args.iterations,
                repeats=args.repeats,
            )
            native_us = benchmark(
                run_native,
                warmups=args.warmups,
                iterations=args.iterations,
                repeats=args.repeats,
            )
            ratio = esimd_us / native_us
            row = (
                f"{shape.model}\t{shape.projection}\t{m}\t{shape.n}\t"
                f"{shape.k}\t{esimd_us:.2f}\t{native_us:.2f}\t"
                f"{ratio:.2f}\t{max_abs_diff:.6f}"
            )
            rows.append(row)
            print(row, flush=True)

            if (
                args.max_esimd_over_native is not None
                and ratio > args.max_esimd_over_native
            ):
                threshold_failures.append(row)

        del weight, scale
        torch.xpu.empty_cache()

    if args.output:
        with open(args.output, "w", encoding="ascii") as output_file:
            output_file.write("\n".join(rows) + "\n")

    if threshold_failures:
        raise RuntimeError(
            "ESIMD/native threshold exceeded:\n" + "\n".join(threshold_failures)
        )


if __name__ == "__main__":
    main()
