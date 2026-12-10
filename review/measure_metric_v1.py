"""Team 9 review of v5/eval/metric_v1.py: what the EOS and start-token choices change, measured on real data.

Scores the same corpus-v1 validation documents with dry run 2's step-1,221 checkpoint (the lab's only trained model) through:
  A  metric_v1 as shipped                                   -- the file at --original
  B  this PR, defaults: production rule (TSAI, 3 Dec): EOS start, final EOS scored   -- must equal A exactly
  C  this PR, score_final_eos=False, EOS start                 -- the final EOS's share alone
  D  this PR, score_final_eos=False, start_token=BOS 130725    -- #971's lab rule and Team 9's shard scorer (era-v5-lab #1051)
and prints pooled and per-lane bpb with tokens and bytes. On the same documents D must equal val_bpb.py --shards (#1051).

The model is Team 5's train_week2 LanguageModel (era-v5-lab teams/05-architecture/harness/week2 at 85b4f529, the code of dry run 2), loaded
strictly from checkpoint.pt, refused unless Team 5's model_hash equals summary.json final_model_sha256. The score function runs the model the way
Team 5's evaluate() does (hidden on the valid positions, head in chunks, cross entropy in float32; CPU fp32).

  PYTHONPATH=. python review/measure_metric_v1.py --lab <era-v5-lab checkout at 85b4f529> --run <folder with checkpoint.pt, manifest.json,
      summary.json> --tokenizer <p1536 tokenizer.json> --shards <corpus-v1 validation shards> --original <metric_v1.py as shipped>
      --max-docs-per-shard 2 --window 2048 --batch 16 --out review/measure_metric_v1.json
"""
from __future__ import annotations
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v5.data import corpus_v1 as C                       # noqa: E402
from v5.eval import metric_v1 as FIXED                   # noqa: E402

BOS = 130725


def load_model(lab: Path, run: Path, tokenizer: Path):
    sys.path.insert(0, str(lab / "teams/05-architecture/harness"))
    from week2.artifacts import Artifacts, TOKENIZER_RELEASES
    from week2.model import LanguageModel
    from week2.evaluation import token_nll, EVAL_HEAD_TOKENS
    from train_week2 import model_hash
    m = json.loads((run / "manifest.json").read_text())["config"]["model"]
    want = json.loads((run / "summary.json").read_text())["final_model_sha256"]
    art = Artifacts(tokenizer, lab / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz",
                    expected_tokenizer_sha=TOKENIZER_RELEASES["frozen-p1536"])
    model = LanguageModel(m, art.bytes, art.lengths)
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(state["model"], strict=True); del state
    got = model_hash(model)
    if got != want:
        sys.exit(f"weights hash {got[:16]} != final_model_sha256 {want[:16]}")
    model.eval()
    pad = int(json.loads((run / "manifest.json").read_text())["artifacts"]["pad_id"])

    @torch.no_grad()
    def score(inp, tgt, valid):
        v = torch.as_tensor(valid, dtype=torch.bool)
        x = torch.as_tensor(np.where(valid, inp, pad), dtype=torch.long)
        y = torch.as_tensor(tgt, dtype=torch.long)[v]
        h = model.hidden(x, v)[v]
        nll = torch.cat([token_nll(model.head(a), b) for a, b in zip(h.split(EVAL_HEAD_TOKENS), y.split(EVAL_HEAD_TOKENS))])
        out = np.zeros(valid.shape, dtype=np.float64)
        out[np.asarray(valid)] = nll.double().numpy()
        return out
    return score, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", type=Path, required=True); ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True); ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--original", type=Path, required=True); ap.add_argument("--max-docs-per-shard", type=int, required=True)
    ap.add_argument("--window", type=int, required=True); ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("metric_v1_original", a.original)
    ORIG = importlib.util.module_from_spec(spec); spec.loader.exec_module(ORIG)
    score, mh = load_model(a.lab, a.run, a.tokenizer)
    ms = C.read_manifests(str(a.shards))
    kw = dict(window=a.window, batch=a.batch, max_docs_per_shard=a.max_docs_per_shard)
    runs = {"A_shipped": lambda: ORIG.metric_v1(score, ms, **kw),
            "B_pr_default_production_rule": lambda: FIXED.metric_v1(score, ms, **kw),
            "C_final_eos_not_scored_eos_start": lambda: FIXED.metric_v1(score, ms, score_final_eos=False, **kw),
            "D_lab_rule_971_bos_start": lambda: FIXED.metric_v1(score, ms, score_final_eos=False, start_token=BOS, **kw)}
    out = {"model_hash": mh, "shards": len(ms), "max_docs_per_shard": a.max_docs_per_shard, "window": a.window, "device": "cpu", "dtype": "float32"}
    for name, fn in runs.items():
        t = time.time(); r = fn(); r["seconds"] = round(time.time() - t, 1)
        out[name] = r
        print(f"{name}: bpb {r['bpb']:.6f}  tokens {sum(r['tokens'].values()):,}  bytes {sum(r['bytes'].values()):,}  "
              f"docs {sum(r['docs'].values()):,}  ({r['seconds']} s)", flush=True)
    A, B, Cc, D = (out[k] for k in runs)
    print(f"\nB - A (this PR's default vs shipped):     {B['bpb'] - A['bpb']:+.2e} bpb")
    print(f"B - C (scoring the final EOS):            {B['bpb'] - Cc['bpb']:+.6f} bpb")
    print(f"C - D (EOS vs BOS as start token):        {Cc['bpb'] - D['bpb']:+.6f} bpb")
    print(f"B - D (production rule vs #971 lab rule): {B['bpb'] - D['bpb']:+.6f} bpb")
    print("\n| lane | B production rule | D #971 lab rule | final EOS (B - C) | start token (C - D) |\n|---|---:|---:|---:|---:|")
    for l in sorted(D["per_lane"]):
        print(f"| {l} | {B['per_lane'][l]:.6f} | {D['per_lane'][l]:.6f} | {B['per_lane'][l] - Cc['per_lane'][l]:+.6f} | "
              f"{Cc['per_lane'][l] - D['per_lane'][l]:+.6f} |")
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {a.out.name}")


if __name__ == "__main__":
    main()
