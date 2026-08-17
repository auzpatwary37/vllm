"""Regression test for the mixed-causal-split SLIDING-WINDOW bug.

Root cause: decoder sliding layers store the causal window as (left, 0). In the
XPU mixed-causal split helper, the denoise group runs causal=False but, before
the fix, passed (left, 0) unchanged -> each canvas token could not attend to
tokens on its RIGHT -> broken bidirectional block denoising -> repetition.

Fix: in the non-causal (denoise) group, symmetrize (left, 0) -> (left, left).

This test (which test_bidir_attn.py did NOT cover) exercises q_len > window so
the window actually masks, and checks:
  A) buggy window (left, 0) + causal=False  != true symmetric-window bidir attn
  B) fixed window (left, left) + causal=False == true symmetric-window bidir attn
"""
import torch
from vllm._xpu_ops import xpu_ops

fa = xpu_ops.flash_attn_varlen_func
dev = "xpu"
torch.manual_seed(0)

NH, NKV, HD = 16, 8, 256
BLOCK = 64
dtype = torch.float16
scale = HD ** -0.5
GQA = NH // NKV

# q_len/kv_len LARGER than window so the window genuinely masks.
LEFT = 4                      # small window to make masking bite
q_len = kv_len = 16

q = torch.randn(q_len, NH, HD, device=dev, dtype=dtype) * 0.1
nblk = (kv_len + BLOCK - 1) // BLOCK
key_cache = torch.zeros(nblk + 1, BLOCK, NKV, HD, device=dev, dtype=dtype)
value_cache = torch.zeros(nblk + 1, BLOCK, NKV, HD, device=dev, dtype=dtype)
k_real = torch.randn(kv_len, NKV, HD, device=dev, dtype=dtype) * 0.1
v_real = torch.randn(kv_len, NKV, HD, device=dev, dtype=dtype) * 0.1
for t in range(kv_len):
    key_cache[0, t] = k_real[t]
    value_cache[0, t] = v_real[t]

cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
seqused_k = torch.tensor([kv_len], dtype=torch.int32, device=dev)
block_table = torch.tensor([[0]], dtype=torch.int32, device=dev)


def run_fa(window):
    out = torch.empty(q_len, NH, HD, device=dev, dtype=dtype)
    fa(q=q, k=key_cache, v=value_cache, out=out, cu_seqlens_q=cu_q,
       max_seqlen_q=q_len, seqused_k=seqused_k, max_seqlen_k=kv_len,
       softmax_scale=scale, causal=False, window_size=window, block_table=block_table)
    torch.xpu.synchronize()
    return out


def torch_ref(left, right):
    """Naive bidirectional attention with window [i-left, i+right]."""
    qf = q.float()
    kf = k_real.float().repeat_interleave(GQA, dim=1)
    vf = v_real.float().repeat_interleave(GQA, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qf, kf) * scale   # [NH, q, k]
    qi = torch.arange(q_len, device=dev).view(1, q_len, 1)
    ki = torch.arange(kv_len, device=dev).view(1, 1, kv_len)
    # FA window convention: key j attends if -left <= (j - i) <= right
    mask = (ki - qi >= -left) & (ki - qi <= right)
    scores = scores.masked_fill(~mask, float("-inf"))
    attn = scores.softmax(dim=-1)
    return torch.einsum("hqk,khd->qhd", attn, vf)


# A) buggy: (LEFT, 0) — single-sided left window under causal=False
out_buggy = run_fa([LEFT, 0])
ref_left_only = torch_ref(LEFT, 0)          # what (LEFT,0) actually computes
ref_symmetric = torch_ref(LEFT, LEFT)        # what bidirectional SHOULD compute

# B) fixed: (LEFT, LEFT) — symmetric window
out_fixed = run_fa([LEFT, LEFT])

d_buggy_vs_sym = (out_buggy.float() - ref_symmetric).abs().max().item()
d_buggy_vs_leftonly = (out_buggy.float() - ref_left_only).abs().max().item()
d_fixed_vs_sym = (out_fixed.float() - ref_symmetric).abs().max().item()

print(f"buggy(LEFT,0)  vs symmetric-ref : max diff {d_buggy_vs_sym:.5f}  (should be LARGE — bug)")
print(f"buggy(LEFT,0)  vs left-only-ref : max diff {d_buggy_vs_leftonly:.5f}  (should be ~0 — confirms it's left-only)")
print(f"fixed(LEFT,LEFT) vs symmetric-ref: max diff {d_fixed_vs_sym:.5f}  (should be ~0 — fix correct)")

ok = (d_buggy_vs_sym > 0.05) and (d_buggy_vs_leftonly < 5e-3) and (d_fixed_vs_sym < 5e-3)
print("PASS" if ok else "FAIL",
      "— bug reproduced (left-only != bidirectional) AND symmetrization fixes it" if ok else "— unexpected")
