"""Speed profile of v5/eval/metric_v1.py without a model (CPU): Python overhead and padding waste of its batching.
score_fn is replaced by a stub that only records batch shapes, so the time measured is metric_v1's own (shard reading, windowing,
padding); the model's share is the rest of a real run. Padding: metric_v1 fills each batch of 16 windows in document order and pads
to the longest; Team 5's evaluate (used by #1051) sorts windows by length first (_length_batches).
  PYTHONPATH=. python review/profile_metric_v1.py --shards <corpus-v1 validation shards> --window 2048 --batch 16
      [--max-docs-per-shard N] (all documents if left out)"""
import argparse, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v5.data import corpus_v1 as C
from v5.eval import metric_v1 as M

ap = argparse.ArgumentParser(); ap.add_argument("--shards", required=True); ap.add_argument("--max-docs-per-shard", type=int)
ap.add_argument("--batch", type=int, required=True); ap.add_argument("--window", type=int, required=True); a = ap.parse_args()
shapes = []; lens = []
def stub(inp, tgt, valid):
    shapes.append(inp.shape); lens.extend(valid.sum(1).tolist()); return np.zeros(inp.shape)
t = time.time(); r = M.metric_v1(stub, C.read_manifests(a.shards), window=a.window, batch=a.batch, max_docs_per_shard=a.max_docs_per_shard)
dt = time.time() - t
valid = sum(lens); padded = sum(n * L for n, L in shapes)
srt = sorted(lens); sorted_padded = sum(len(srt[i:i + a.batch]) * max(srt[i:i + a.batch]) for i in range(0, len(srt), a.batch))
print(f"docs {sum(r['docs'].values()):,}, windows {len(lens):,}, scored tokens {valid:,}")
print(f"metric_v1's own time (no model): {dt:.1f} s = {valid / dt:,.0f} tokens/s")
print(f"positions sent to the model: document order {padded:,} ({padded / valid:.2f}x the scored tokens); "
      f"sorted by length {sorted_padded:,} ({sorted_padded / valid:.2f}x)")
