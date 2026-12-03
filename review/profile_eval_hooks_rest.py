"""Team 9 review of the rest of v5/eval/eval_hooks.py: one speed profile and the dtype audit, CPU only, synthetic data (no corpus, no model).
Run from the repository root:  PYTHONPATH=. python review/profile_eval_hooks_rest.py
Speed: token counts over 32M ids (vocab 131,072), what each step costs, original vs reviewed code; stable_rank on Q / FFN-down / expert-sized matrices.
Dtype: bucket_of decade edges in float64, stable_rank fp32 vs fp64, the bf16 noise floor of residual_flow's ratio."""
import math
import os
import platform
import sys
import tempfile
import time

import numpy as np
import torch

from v5.eval import eval_hooks as H

torch.manual_seed(0)
RNG = np.random.default_rng(0)
VOCAB = 131072


def best(f, n=3):
    t = []
    for _ in range(n):
        a = time.perf_counter(); r = f(); t.append(time.perf_counter() - a)
    return min(t), r


# the original functions (main f3a2c25), for the comparison
def orig_counts_from_file(path, vocab, dtype=np.uint32, chunk=1 << 26):
    mm = np.memmap(path, dtype=dtype, mode="r")
    out = np.zeros(vocab, dtype=np.int64)
    for a in range(0, len(mm), chunk):
        out += np.bincount(np.asarray(mm[a:a + chunk], dtype=np.int64), minlength=vocab)[:vocab]
    return out


@torch.no_grad()
def orig_stable_rank(w):
    w = w.float()
    if w.ndim == 3:
        return float(torch.stack([torch.tensor(orig_stable_rank(x)) for x in w]).mean())
    s = torch.linalg.svdvals(w)
    return float((s ** 2).sum() / (s[0] ** 2))


print(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, torch threads {torch.get_num_threads()}")
print(f"python {sys.version.split()[0]}, numpy {np.__version__}, torch {torch.__version__}")

# ------------------------------------------------------------------ speed 1: token counts
N = 32 * 2**20
print(f"\n== Speed 1: token_counts_from_file, {N:,} uint32 ids ({N * 4 / 2**20:.0f} MB file), vocab {VOCAB:,}, best of 3")
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    path = os.path.join(d, "ids.bin")
    ids = RNG.integers(0, VOCAB, size=N, dtype=np.uint32)
    ids.tofile(path)
    t_old, c_old = best(lambda: orig_counts_from_file(path, VOCAB))
    t_new, c_new = best(lambda: H.token_counts_from_file(path, VOCAB))
    print(f"original: {t_old:.3f} s ({N / t_old / 1e6:.0f} M ids/s)   reviewed: {t_new:.3f} s ({N / t_new / 1e6:.0f} M ids/s)   same counts: {np.array_equal(c_old, c_new)}")
    mm = np.memmap(path, dtype=np.uint32, mode="r")
    t_read, _ = best(lambda: np.array(mm))
    x = np.asarray(ids, dtype=np.int64)
    t_cast, _ = best(lambda: np.asarray(ids, dtype=np.int64))
    t_max, _ = best(lambda: int(x.max()))
    t_bin, _ = best(lambda: np.bincount(x, minlength=VOCAB))
    del mm
    tot = t_read + t_cast + t_max + t_bin
    print(f"steps: read from file {t_read:.3f} s ({t_read / tot:.0%}) | cast to int64 {t_cast:.3f} s ({t_cast / tot:.0%}) | "
          f"max check (new) {t_max:.3f} s ({t_max / tot:.0%}) | bincount {t_bin:.3f} s ({t_bin / tot:.0%})")
    print(f"peak extra memory per chunk of 2^26 ids: int64 copy {2**26 * 8 / 2**20:.0f} MB (same in both); token_counts_from_shards now works in the same chunks "
          f"(it copied a whole shard: 8 bytes per token)")

# ------------------------------------------------------------------ speed 2: stable_rank
print("\n== Speed 2: stable_rank, fp32, best of 3")
for name, shape in [("Q 1024x1024", (1024, 1024)), ("FFN down 1024x4096", (1024, 4096)), ("experts 8x512x2048", (8, 512, 2048)), ("experts 32x256x1024", (32, 256, 1024))]:
    w = torch.randn(*shape) / math.sqrt(shape[-1])
    t_old, r_old = best(lambda: orig_stable_rank(w))
    t_new, r_new = best(lambda: H.stable_rank(w))
    t_fro, _ = best(lambda: float(w.float().pow(2).sum()))
    print(f"{name:22s} original {t_old * 1e3:8.1f} ms   reviewed {t_new * 1e3:8.1f} ms   Frobenius part alone {t_fro * 1e3:6.2f} ms   "
          f"value {r_new:.4f} (original {r_old:.4f})")
print("the SVD is the whole cost (the Frobenius part is under 1%); one batched SVD for experts is not faster on CPU than the loop: same cost within noise")
w = torch.randn(1024, 4096) / 64
s = torch.linalg.svdvals(w.double())
print(f"why the full SVD stays: at random init sigma_2 / sigma_max = {float(s[1] / s[0]):.4f} for 1024x4096, so power iteration for sigma_max alone converges very slowly")

# ------------------------------------------------------------------ dtype audit
print("\n== Dtype")
edges = [10**k for k in range(1, 16)] + [10**k - 1 for k in range(1, 16)]
bad = [c for c in edges if int(H.bucket_of(np.array([c]))[0]) != min(len(str(c)), 7)]
print(f"bucket_of: int64 counts, float64 log10; decade edges 9/10 ... 10^15-1/10^15 all in the right bucket: {not bad} (buckets cap at 7 = 1M+)")
print("token counts: int64 accumulators (no overflow below 9.2e18); file ids uint32 cast to int64 before bincount")
for name, shape in [("1024x4096", (1024, 4096)), ("experts 8x512x2048", (8, 512, 2048))]:
    w = torch.randn(*shape) / math.sqrt(shape[-1])
    a = H.stable_rank(w)
    s64 = torch.linalg.svdvals(w.double())
    b = float(((s64 / s64[..., :1]) ** 2).sum(-1).mean())                         # the same formula in fp64 (stable_rank itself casts to fp32)
    wb = w.bfloat16()
    print(f"stable_rank {name}: fp32 {a:.6f} vs fp64 {b:.6f} (relative {abs(a - b) / b:.1e}); bf16 weights: cast to fp32 is exact "
          f"{torch.equal(wb.float().bfloat16(), wb)}, value {H.stable_rank(wb):.6f}")
print("InputScaleWatch: Python float (fp64); e_rms comes from residual_flow as an fp32 mean")
e = torch.randn(4, 512, 1024)
for r in (1e-1, 1e-2, 1e-3, 1e-4):
    o = e + r * torch.randn_like(e)
    true = float(((o - e).flatten(1).norm(dim=1) / e.flatten(1).norm(dim=1)).mean())
    o16 = o.bfloat16().float()
    meas = float(((o16 - e).flatten(1).norm(dim=1) / e.flatten(1).norm(dim=1)).mean())
    print(f"residual_flow ratio {true:.1e} with the block output in bf16 (autocast): measured {meas:.1e}")
print("so under bf16 autocast a flow ratio below about 2e-3 is rounding noise; the ratios in the docstring (1.9 to 178) are far above it")
