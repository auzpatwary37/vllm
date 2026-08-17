"""Unit test: _xpu_split_mixed_causal_varlen must equal per-request scalar-causal
varlen runs concatenated.

Builds a packed paged-KV batch with a mix of causal (encoder-phase) and
bidirectional (denoise-phase) requests, then checks:
  A) helper run once with a per-request causal tensor
  B) reference: each request run alone with its scalar causal flag, outputs
     stitched back in token order
A and B must match within fp16 tolerance.
"""
import torch
from vllm._xpu_ops import xpu_ops
from vllm.v1.attention.backends.flash_attn import _xpu_split_mixed_causal_varlen

fa = xpu_ops.flash_attn_varlen_func
dev = "xpu"
torch.manual_seed(0)

NH, NKV, HD = 16, 8, 256
BLOCK = 64
dtype = torch.float16
scale = HD ** -0.5

# Per-request (query_len, kv_len, causal)
reqs = [
    (4, 10, True),    # encoder-phase, causal
    (6, 6, False),    # denoise-phase, bidirectional
    (3, 20, True),    # causal, kv spans 1 block boundary-ish
    (5, 5, False),    # bidirectional
]
num_reqs = len(reqs)
q_lens = [r[0] for r in reqs]
kv_lens = [r[1] for r in reqs]
causal_flags = [r[2] for r in reqs]
total_q = sum(q_lens)

# Shared paged KV cache. Give each request its own contiguous block range so
# the reference (single-request) and helper (batched) runs read identical KV.
blocks_per_req = [(kv + BLOCK - 1) // BLOCK for kv in kv_lens]
max_blocks = max(blocks_per_req)
num_blocks_total = sum(blocks_per_req) + 1  # +1 spare
key_cache = torch.randn(num_blocks_total, BLOCK, NKV, HD, device=dev, dtype=dtype) * 0.1
value_cache = torch.randn(num_blocks_total, BLOCK, NKV, HD, device=dev, dtype=dtype) * 0.1

# Assign block ids per request (contiguous, distinct), padded with 0.
block_table = torch.zeros(num_reqs, max_blocks, dtype=torch.int32, device=dev)
nxt = 1
for i, nb in enumerate(blocks_per_req):
    block_table[i, :nb] = torch.arange(nxt, nxt + nb, dtype=torch.int32, device=dev)
    nxt += nb

q = torch.randn(total_q, NH, HD, device=dev, dtype=dtype) * 0.1
cu_seqlens_q = torch.zeros(num_reqs + 1, dtype=torch.int32, device=dev)
cu_seqlens_q[1:] = torch.cumsum(torch.tensor(q_lens, dtype=torch.int32, device=dev), 0)
seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
max_seqlen_q = max(q_lens)
max_seqlen_k = max(kv_lens)
causal_per_req = torch.tensor(causal_flags, dtype=torch.bool, device=dev)

# ---- B) reference: per-request scalar-causal runs ----
ref = torch.empty(total_q, NH, HD, device=dev, dtype=dtype)
for i in range(num_reqs):
    s = int(cu_seqlens_q[i].item())
    e = int(cu_seqlens_q[i + 1].item())
    q_i = q[s:e].contiguous()
    out_i = torch.empty(q_lens[i], NH, HD, device=dev, dtype=dtype)
    fa(
        q=q_i,
        k=key_cache,
        v=value_cache,
        out=out_i,
        cu_seqlens_q=torch.tensor([0, q_lens[i]], dtype=torch.int32, device=dev),
        max_seqlen_q=q_lens[i],
        seqused_k=seqused_k[i:i + 1],
        max_seqlen_k=kv_lens[i],
        softmax_scale=scale,
        causal=causal_flags[i],
        block_table=block_table[i:i + 1],
    )
    ref[s:e] = out_i
torch.xpu.synchronize()

# ---- A) helper: single batched call with per-request causal tensor ----
got = torch.empty(total_q, NH, HD, device=dev, dtype=dtype)
_xpu_split_mixed_causal_varlen(
    fa,
    query=q,
    key_cache=key_cache,
    value_cache=value_cache,
    output=got,
    cu_seqlens_q=cu_seqlens_q,
    seqused_k=seqused_k,
    max_seqlen_q=max_seqlen_q,
    max_seqlen_k=max_seqlen_k,
    softmax_scale=scale,
    causal_per_req=causal_per_req,
    alibi_slopes=None,
    window_size=None,
    block_table=block_table,
    softcap=0.0,
    fa_version=2,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    num_splits=0,
    s_aux=None,
)
torch.xpu.synchronize()

diff = (got.float() - ref.float()).abs()
print("max abs diff:", float(diff.max()))
print("mean abs diff:", float(diff.mean()))
print("ref norm:", float(ref.float().norm()), "got norm:", float(got.float().norm()))
# Per-request breakdown
for i in range(num_reqs):
    s = int(cu_seqlens_q[i].item()); e = int(cu_seqlens_q[i + 1].item())
    d = (got[s:e].float() - ref[s:e].float()).abs().max()
    print(f"  req{i} qlen={q_lens[i]} kv={kv_lens[i]} causal={causal_flags[i]}: max diff {float(d):.6f}")

tol = 5e-3
if float(diff.max()) < tol:
    print(f"PASS (max diff < {tol})")
else:
    print(f"FAIL (max diff {float(diff.max())} >= {tol})")
