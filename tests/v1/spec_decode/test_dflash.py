# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.spec_decode.dflash import DFlashProposer


def _make_proposer() -> DFlashProposer:
    proposer = object.__new__(DFlashProposer)
    proposer.device = torch.device("cpu")
    proposer.dtype = torch.float16
    proposer.max_num_tokens = 8
    proposer._packed_target_hidden_states = None
    return proposer


def test_pack_aux_hidden_states_reuses_matching_layout():
    proposer = _make_proposer()
    aux_hidden_states = (
        torch.arange(12, dtype=torch.float32).reshape(3, 4),
        torch.arange(6, dtype=torch.float32).reshape(3, 2),
    )

    packed = proposer.pack_aux_hidden_states(aux_hidden_states, num_tokens=3)
    original_buffer = proposer._packed_target_hidden_states
    expected = torch.cat(aux_hidden_states, dim=-1).to(proposer.dtype)

    torch.testing.assert_close(packed, expected)
    assert original_buffer is not None

    packed = proposer.pack_aux_hidden_states(aux_hidden_states, num_tokens=2)

    assert proposer._packed_target_hidden_states is original_buffer
    torch.testing.assert_close(packed, expected[:2])


def test_pack_aux_hidden_states_uses_model_dtype():
    proposer = _make_proposer()

    for dtype in (torch.float16, torch.float32, torch.float16, torch.float32):
        aux_hidden_states = (
            torch.ones((2, 4), dtype=dtype),
            torch.full((2, 2), 2, dtype=dtype),
        )
        packed = proposer.pack_aux_hidden_states(aux_hidden_states, num_tokens=2)
        buffer = proposer._packed_target_hidden_states

        assert buffer is not None
        assert buffer.shape == (2, 6)
        assert buffer.dtype == proposer.dtype
        torch.testing.assert_close(
            packed,
            torch.cat(aux_hidden_states, dim=-1).to(proposer.dtype),
        )


def test_pack_aux_hidden_states_caps_growth_at_max_num_tokens():
    proposer = _make_proposer()
    hidden_states = (torch.ones((8, 4), dtype=torch.float16),)

    proposer.pack_aux_hidden_states(hidden_states, num_tokens=5)
    proposer.pack_aux_hidden_states(hidden_states, num_tokens=8)

    buffer = proposer._packed_target_hidden_states
    assert buffer is not None
    assert buffer.shape == (8, 4)


def test_pack_aux_hidden_states_with_token_indices():
    proposer = _make_proposer()
    aux_hidden_states = (
        torch.arange(20, dtype=torch.float32).reshape(5, 4),
        torch.arange(10, dtype=torch.float32).reshape(5, 2),
    )
    token_indices = torch.tensor([4, 1, 3])

    packed = proposer.pack_aux_hidden_states(
        aux_hidden_states,
        num_tokens=3,
        token_indices=token_indices,
    )
    expected = torch.cat(
        [hidden_state[token_indices] for hidden_state in aux_hidden_states],
        dim=-1,
    ).to(proposer.dtype)

    torch.testing.assert_close(packed, expected)
