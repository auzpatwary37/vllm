"""Kernel-level regression test for the TRITON per-seq-causal port (PR #45163).

Verifies the ported `unified_attention(causal=<tensor>)` path against a naive
torch reference, for a packed 2-sequence batch that mixes:
  - seq 0: causal (encoder)        -> key j attends iff j <= i
  - seq 1: non-causal (denoise)    -> bidirectional within sliding window

Two layer kinds are checked, mirroring DiffusionGemma's 30 layers:
  - full attention (no sliding window)
  - sliding window (so the bidirectional [i-W, i+W] symmetrization actually
    bites; this is the q_len>window case test_bidir_attn.py missed).

The kernel reads window_size[0] (left) only and constructs the symmetric
non-causal window in-kernel, so we pass window=(W-1, 0) exactly as the triton
backend's __init__ stores it for a decoder sliding layer.
"""
import torch
from vllm.v1.attention.ops.triton_unified_attention import unified_attention

dev = "xpu"
torch.manual_seed(0)

NH, NKV, HD = 16, 8, 256
BLOCK = 64
dtype = torch.float16
scale = HD ** -0.5
GQA = NH // NKV

# Two sequences packed in one batch (prefill-shaped, max_seqlen_q > 1).
LENS = [16, 16]                       # q_len == kv_len per seq (fresh prefill)
N = len(LENS)
total = sum(LENS)
cu_q = torch.tensor([0, 16, 32], dtype=torch.int32, device=dev)
seqused_k = torch.tensor(LENS, dtype=torch.int32, device=dev)

# Per-seq causal flags: seq0 causal, seq1 bidirectional.
causal_t = torch.tensor([True, False], dtype=torch.bool, device=dev)

# Block table: one block per seq.
block_table = torch.tensor([[0], [1]], dtype=torch.int32, device=dev)
nblk = N + 1
key_cache = torch.zeros(nblk, BLOCK, NKV, HD, device=dev, dtype=dtype)
value_cache = torch.zeros(nblk, BLOCK, NKV, HD, device=dev, dtype=dtype)

q = torch.randn(total, NH, HD, device=dev, dtype=dtype) * 0.1
k_real, v_real = [], []
off = 0
for si, L in enumerate(LENS):
    k = torch.randn(L, NKV, HD, device=dev, dtype=dtype) * 0.1
    v = torch.randn(L, NKV, HD, device=dev, dtype=dtype) * 0.1
    for t in range(L):
        key_cache[si, t] = k[t]
        value_cache[si, t] = v[t]
    k_real.append(k)
    v_real.append(v)
    off += L


def run_triton(window):
    out = torch.empty(total, NH, HD, device=dev, dtype=dtype)
    unified_attention(
        q=q, k=key_cache, v=value_cache, out=out,
        cu_seqlens_q=cu_q, max_seqlen_q=16, seqused_k=seqused_k, max_seqlen_k=16,
        softmax_scale=scale, causal=causal_t, window_size=window,
        block_table=block_table, softcap=0.0,
        q_descale=None, k_descale=None, v_descale=None,
    )
    torch.xpu.synchronize()
    return out


def torch_ref(window):
    """Naive per-seq attention. window=(left,0) as stored; for non-causal seqs
    the kernel symmetrizes to [i-left, i+left]."""
    left = window[0]
    outs = []
    off = 0
    for si, L in enumerate(LENS):
        qf = q[off:off + L].float()
        kf = k_real[si].float().repeat_interleave(GQA, dim=1)
        vf = v_real[si].float().repeat_interleave(GQA, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qf, kf) * scale
        qi = torch.arange(L, device=dev).view(1, L, 1)
        ki = torch.arange(L, device=dev).view(1, 1, L)
        if causal_t[si]:
            mask = (ki <= qi)
            if left >= 0:
                mask = mask & ((qi - ki) <= left)
        else:
            # bidirectional symmetric window
            if left >= 0:
                mask = (ki - qi >= -left) & (ki - qi <= left)
            else:
                mask = torch.ones(1, L, L, dtype=torch.bool, device=dev)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", attn, vf))
        off += L
    return torch.cat(outs, dim=0)


def check(name, window):
    out = run_triton(window)
    ref = torch_ref(window)
    d = (out.float() - ref).abs().max().item()
    ok = d < 5e-3
    print(f"{name}: max diff {d:.6f}  {'PASS' if ok else 'FAIL'}")
    return ok


# full attention: window=(-1,-1) -> SLIDING_WINDOW disabled
ok_full = check("full   (causal seq0 + bidir seq1, no window)", [-1, -1])
# sliding window: decoder stores (W-1, 0); kernel symmetrizes non-causal seq
ok_sw = check("sliding(causal seq0 + bidir seq1, W=4)", [3, 0])

print("ALL PASS" if (ok_full and ok_sw) else "SOME FAILED")
