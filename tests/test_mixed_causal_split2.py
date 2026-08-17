"""Edge-case sweep for _xpu_split_mixed_causal_varlen vs per-request reference.
Covers: all-causal, all-bidirectional, single request, many small reqs,
interleaved flags, and a decode-like shape (q_len==canvas chunk)."""
import torch
from vllm._xpu_ops import xpu_ops
from vllm.v1.attention.backends.flash_attn import _xpu_split_mixed_causal_varlen

fa = xpu_ops.flash_attn_varlen_func
dev = "xpu"
NH, NKV, HD = 16, 8, 256
BLOCK = 64
dtype = torch.float16
scale = HD ** -0.5


def run_case(name, reqs, seed=0):
    torch.manual_seed(seed)
    q_lens = [r[0] for r in reqs]
    kv_lens = [r[1] for r in reqs]
    causal_flags = [r[2] for r in reqs]
    num_reqs = len(reqs)
    total_q = sum(q_lens)

    blocks_per_req = [(kv + BLOCK - 1) // BLOCK for kv in kv_lens]
    max_blocks = max(blocks_per_req)
    num_blocks_total = sum(blocks_per_req) + 1
    key_cache = torch.randn(num_blocks_total, BLOCK, NKV, HD, device=dev, dtype=dtype) * 0.1
    value_cache = torch.randn(num_blocks_total, BLOCK, NKV, HD, device=dev, dtype=dtype) * 0.1

    block_table = torch.zeros(num_reqs, max_blocks, dtype=torch.int32, device=dev)
    nxt = 1
    for i, nb in enumerate(blocks_per_req):
        block_table[i, :nb] = torch.arange(nxt, nxt + nb, dtype=torch.int32, device=dev)
        nxt += nb

    q = torch.randn(total_q, NH, HD, device=dev, dtype=dtype) * 0.1
    cu = torch.zeros(num_reqs + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.cumsum(torch.tensor(q_lens, dtype=torch.int32, device=dev), 0)
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
    causal_per_req = torch.tensor(causal_flags, dtype=torch.bool, device=dev)

    ref = torch.empty(total_q, NH, HD, device=dev, dtype=dtype)
    for i in range(num_reqs):
        s, e = int(cu[i]), int(cu[i + 1])
        out_i = torch.empty(q_lens[i], NH, HD, device=dev, dtype=dtype)
        fa(q=q[s:e].contiguous(), k=key_cache, v=value_cache, out=out_i,
           cu_seqlens_q=torch.tensor([0, q_lens[i]], dtype=torch.int32, device=dev),
           max_seqlen_q=q_lens[i], seqused_k=seqused_k[i:i + 1], max_seqlen_k=kv_lens[i],
           softmax_scale=scale, causal=causal_flags[i], block_table=block_table[i:i + 1])
        ref[s:e] = out_i

    got = torch.empty(total_q, NH, HD, device=dev, dtype=dtype)
    _xpu_split_mixed_causal_varlen(
        fa, query=q, key_cache=key_cache, value_cache=value_cache, output=got,
        cu_seqlens_q=cu, seqused_k=seqused_k, max_seqlen_q=max(q_lens),
        max_seqlen_k=max(kv_lens), softmax_scale=scale, causal_per_req=causal_per_req,
        alibi_slopes=None, window_size=None, block_table=block_table, softcap=0.0,
        fa_version=2, q_descale=None, k_descale=None, v_descale=None,
        num_splits=0, s_aux=None)
    torch.xpu.synchronize()

    d = float((got.float() - ref.float()).abs().max())
    status = "PASS" if d < 5e-3 else "FAIL"
    print(f"[{status}] {name}: max diff {d:.6f}")
    return d < 5e-3


ok = True
ok &= run_case("all-causal", [(4, 10, True), (6, 6, True), (3, 8, True)])
ok &= run_case("all-bidirectional", [(4, 4, False), (6, 6, False), (5, 5, False)])
ok &= run_case("single-causal", [(7, 12, True)])
ok &= run_case("single-bidir", [(7, 7, False)])
ok &= run_case("interleaved-8", [(2, 5, i % 2 == 0) for i in range(8)])
ok &= run_case("decode-canvas-like", [(16, 16, False), (16, 32, True), (16, 16, False)])
ok &= run_case("bidir-first", [(5, 5, False), (4, 10, True)])
print("ALL PASS" if ok else "SOME FAILED")
