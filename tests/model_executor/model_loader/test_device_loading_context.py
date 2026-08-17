# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm.model_executor.model_loader.utils import device_loading_context
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_replaced_parameter_can_remain_on_device() -> None:
    module = torch.nn.Linear(16, 16, bias=False, device="cpu")

    with device_loading_context(module, torch.device("xpu")):
        weight = torch.nn.Parameter(
            torch.ones_like(module.weight, device="xpu"), requires_grad=False
        )
        weight._vllm_keep_on_device = True
        module.weight = weight

    assert module.weight.device.type == "xpu"
    assert module.weight._vllm_keep_on_device


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_unmarked_parameter_is_restored_to_original_device() -> None:
    module = torch.nn.Linear(16, 16, bias=False, device="cpu")

    with device_loading_context(module, torch.device("xpu")):
        assert module.weight.device.type == "xpu"

    assert module.weight.device.type == "cpu"


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_replaced_uva_parameter_can_remain_on_device() -> None:
    module = torch.nn.Linear(16, 16, bias=False, device="cpu")
    cpu_weight = module.weight.detach().pin_memory()
    uva_weight = torch.nn.Parameter(
        get_accelerator_view_from_cpu_tensor(cpu_weight), requires_grad=False
    )
    uva_weight._vllm_is_uva_offloaded = True
    module.weight = uva_weight

    with device_loading_context(module, torch.device("xpu")):
        weight = torch.nn.Parameter(
            torch.ones_like(module.weight, device="xpu"), requires_grad=False
        )
        weight._vllm_keep_on_device = True
        module.weight = weight

    assert module.weight.device.type == "xpu"
    assert module.weight._vllm_keep_on_device
    assert not getattr(module.weight, "_vllm_is_uva_offloaded", False)
