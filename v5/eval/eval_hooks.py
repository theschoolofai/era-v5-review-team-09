"""V5 evaluation hooks: bits per byte, per token-frequency bucket and per lane.  [v5prod/v5/eval/eval_hooks.py]

SOURCE: lab `evaluation.py` and V4 `evaluation.py` (bpb = total NLL in bits / bytes of the target tokens; the KAS byte length of a token is its UTF-8 length) + the lead X30 request (29 Nov,
from arXiv 2601.22040 'Leviathan': gains concentrate in rare tokens): report next to the total bpb
  (a) bpb per TRAINING-FREQUENCY bucket of the target token: decades 0 | 1-9 | 10-99 | 100-999 | 1k-9k | 10k-99k | 100k-999k | 1M+ (counts of the token in the training data:
      `token_counts_from_shards` over the corpus-v1 train shards when they exist, `token_counts_from_file` over the proxy training file otherwise), with the share of eval bytes in each bucket;
  (b) bpb per LANE (English, code, math, each Indic language: the loader group of the row).
Bucket bpb uses the bytes of the tokens that fall in the bucket, so  sum_b bytes_b * bpb_b = total bits  exactly (gate: test_eval_hooks.py).
Evaluation is under no_grad, model.eval(), with the SAME softcap and head as training (per-token NLL = logsumexp(softcap(l)) - softcap(l)[target]); the mean over tokens equals the training
ntp loss on the same batch (gate). MTP losses are not part of bpb.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

LABELS = ["0", "1-9", "10-99", "100-999", "1k-9k", "10k-99k", "100k-999k", "1M+"]


def bucket_of(counts: np.ndarray) -> np.ndarray:
    """token id -> bucket index 0..7 from its training count."""
    c = np.asarray(counts, dtype=np.int64)
    b = np.zeros(c.shape, dtype=np.int64)
    pos = c > 0
    b[pos] = np.minimum(np.floor(np.log10(c[pos])).astype(np.int64) + 1, 7)
    return b


def _write_atomic(path: str, write) -> None:
    """write(f) into a temporary file next to `path`, then rename it onto `path`: a killed job or a second process never sees half a file."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _add_counts(out: np.ndarray, ids, where: str) -> None:
    x = np.asarray(ids, dtype=np.int64)
    if x.size and int(x.max()) >= len(out):
        raise ValueError(f"{where}: token id {int(x.max())} >= vocab {len(out)} (wrong vocab, tokenizer or dtype?)")
    out += np.bincount(x, minlength=len(out))


def token_counts_from_file(path: str, vocab: int, dtype=np.uint32, chunk: int = 1 << 26) -> np.ndarray:
    """Count of every token id 0..vocab-1 in a flat file of `dtype` ids (no header), `chunk` ids at a time. An empty file gives zeros (np.memmap cannot map it);
    an id >= vocab raises: the file, the vocab or the dtype disagree (such ids used to be dropped without a word, and a huge id made bincount allocate max id + 1 counts)."""
    out = np.zeros(vocab, dtype=np.int64)
    if os.path.getsize(path) == 0:
        return out
    mm = np.memmap(path, dtype=dtype, mode="r")
    for a in range(0, len(mm), chunk):
        _add_counts(out, mm[a:a + chunk], path)
    return out


def token_counts_from_shards(shards: Sequence, vocab: int, chunk: int = 1 << 26) -> np.ndarray:
    """Count of every token id over the shards whose split is "train" (a shard without a split counts as train), `chunk` ids at a time; an id >= vocab raises."""
    out = np.zeros(vocab, dtype=np.int64)
    for s in shards:
        if getattr(s, "split", "train") == "train":
            for a in range(0, len(s.tokens), chunk):
                _add_counts(out, s.tokens[a:a + chunk], f"shard {getattr(s, 'id', '?')}")
    return out


@torch.no_grad()
def per_token_nll(model, tokens: torch.Tensor, ctx=None, chunk: int = 2048, return_last: bool = False):
    """NLL in nats of every next-token target. tokens [B, T + 1 + D] as the model forward takes them; returns [B, T] for targets tokens[:, 1:T+1]."""
    from v5.model.context import BatchContext
    ctx = ctx or BatchContext()
    D = model.cfg.mtp_depths
    T = tokens.shape[1] - 1 - D
    h, _ = model.hidden(tokens[:, :T], ctx)
    h = h.reshape(-1, h.shape[-1])
    y = tokens[:, 1:T + 1].reshape(-1)
    cap = float(model.cfg.softcap)
    out = torch.empty(h.shape[0], dtype=torch.float32, device=h.device)
    for s in range(0, h.shape[0], chunk):
        lg = model.kas.head(h[s:s + chunk]).float()
        if cap > 0:
            lg = cap * torch.tanh(lg / cap)
        out[s:s + chunk] = torch.logsumexp(lg, -1) - lg.gather(1, y[s:s + chunk, None])[:, 0]
    out = out.view(tokens.shape[0], T)
    if return_last:
        return out, h.view(tokens.shape[0], T, -1)[:, -1]
    return out


EOS_ID = 130822   # p1536 <|endoftext|>: ends every corpus-v1 document; its KAS byte-table row is 13 bytes ('<|endoftext|>'), which are not stored text.
                  # Callers should pass the manifest's eos_token_id, so a tokenizer change cannot silently pick the wrong id.


class BpbAccumulator:
    def __init__(self, counts: np.ndarray, token_bytes: np.ndarray, lanes: Sequence[str] = (), zero_byte_ids: Sequence[int] = (EOS_ID,),
                 exclude_ids: Sequence[int] = ()):
        """zero_byte_ids (default the EOS): scored targets that are not text; their bits count, their bytes are 0 (production rule, TSAI 3 Dec:
        the final EOS is a scored target and adds no bytes). exclude_ids: targets that add neither bits nor bytes (#971's lab rule: pass the EOS).
        The rest of this accumulator still differs from metric_v1: packed loader rows (not one document per window) and token bytes (n_bytes,
        after the tokenizer normalizer, not n_raw_bytes)."""
        self.zero_bytes = torch.as_tensor(list(zero_byte_ids), dtype=torch.long)
        self.exclude = torch.as_tensor(list(exclude_ids), dtype=torch.long)
        self.bucket = torch.from_numpy(bucket_of(counts))
        self.tb = torch.as_tensor(np.asarray(token_bytes), dtype=torch.float64)
        self.nll = np.zeros(len(LABELS)); self.bytes = np.zeros(len(LABELS)); self.ntok = np.zeros(len(LABELS), dtype=np.int64)
        self.lane_nll: Dict[str, float] = {}; self.lane_bytes: Dict[str, float] = {}

    def add(self, nll: torch.Tensor, targets: torch.Tensor, lane: Sequence[str], mask: Optional[torch.Tensor] = None) -> None:
        """nll, targets, mask [B, T]; lane [B] (one label per row)."""
        nll = nll.double().cpu(); tg = targets.cpu()
        by = self.tb[tg]
        keep = torch.ones(tg.shape, dtype=torch.bool) if mask is None else mask.cpu().bool()
        if self.exclude.numel():
            keep = keep & ~torch.isin(tg, self.exclude)                  # no bits, no bytes (#971's EOS rule)
        if self.zero_bytes.numel():
            by = by * ~torch.isin(tg, self.zero_bytes)                    # bits count, bytes 0 (production EOS rule)
        by = by * keep; nll = nll * keep
        bk = self.bucket[tg]
        for k in range(len(LABELS)):
            sel = (bk == k)
            self.nll[k] += float((nll * sel).sum()); self.bytes[k] += float((by * sel).sum())
            self.ntok[k] += int((sel & (by > 0)).sum())
        for r, name in enumerate(lane):
            self.lane_nll[name] = self.lane_nll.get(name, 0.0) + float(nll[r].sum()); self.lane_bytes[name] = self.lane_bytes.get(name, 0.0) + float(by[r].sum())

    def result(self) -> dict:
        ln2 = math.log(2.0)
        tot_b = self.bytes.sum()
        return {"bpb": float(self.nll.sum() / ln2 / tot_b),
                "bucket_bpb": {LABELS[k]: (float(self.nll[k] / ln2 / self.bytes[k]) if self.bytes[k] else None) for k in range(len(LABELS))},
                "bucket_byte_share": {LABELS[k]: float(self.bytes[k] / tot_b) for k in range(len(LABELS))},
                "bucket_tokens": {LABELS[k]: int(self.ntok[k]) for k in range(len(LABELS))},
                "lane_bpb": {n: float(self.lane_nll[n] / ln2 / self.lane_bytes[n]) for n in sorted(self.lane_nll) if self.lane_bytes[n]},
                "lane_bytes": {n: float(self.lane_bytes[n]) for n in sorted(self.lane_bytes)}}


def evaluate(model, batches: Iterable, counts: np.ndarray, token_bytes: np.ndarray, device="cpu", autocast: Optional[torch.dtype] = None, mode: str = "no_carry") -> dict:
    """batches: iterable of loader.Batch (numpy tokens/doc_ids/mask, group per row), in loader order. Returns BpbAccumulator.result() plus the mode.
    mode (red-team M12, the lead R16): "no_carry" = every chunk starts without Memory Stream state (what eval did before); "carry" = the memory of the previous chunk of the same stream is
    passed in through prev_slot, as in training (batches must be consecutive loader batches). Report both: evaluate_both()."""
    if mode not in ("no_carry", "carry"):
        raise ValueError("mode in {no_carry, carry}")
    from v5.model.context import BatchContext
    was = model.training
    model.eval()
    acc = BpbAccumulator(counts, token_bytes)
    prev_mem = None
    D = model.cfg.mtp_depths
    try:
        for b in batches:
            tk = torch.as_tensor(b.tokens, device=device)
            T = tk.shape[1] - 1 - D
            ctx = BatchContext(doc_ids=torch.as_tensor(b.doc_ids[:, :T], device=device).long(), attention_mask=torch.as_tensor(b.mask[:, :T], device=device))
            if mode == "carry" and prev_mem is not None:
                ps = torch.as_tensor(b.prev_slot, dtype=torch.long)
                ctx.memory_state = torch.where((ps >= 0).unsqueeze(-1), prev_mem[ps.clamp(min=0)], torch.zeros_like(prev_mem[:1]).expand(len(ps), -1)).to(device)
            with torch.autocast(device_type=torch.device(device).type, dtype=autocast, enabled=autocast is not None):
                nll, last = per_token_nll(model, tk, ctx, return_last=True)
            prev_mem = last.detach().float().cpu()
            acc.add(nll, tk[:, 1:T + 1], list(b.group), torch.as_tensor(b.mask[:, 1:T + 1], device=device))
    finally:
        model.train(was)
    out = acc.result(); out["mode"] = mode
    return out


def evaluate_both(model, make_batches, counts, token_bytes, **kw) -> dict:
    """make_batches(): a fresh iterable of the same consecutive eval batches. Returns {"no_carry": ..., "carry": ..., "carry_minus_no_carry_bpb": ...}."""
    a = evaluate(model, make_batches(), counts, token_bytes, mode="no_carry", **kw)
    b = evaluate(model, make_batches(), counts, token_bytes, mode="carry", **kw)
    return {"no_carry": a, "carry": b, "carry_minus_no_carry_bpb": b["bpb"] - a["bpb"]}


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# X24 diagnostics (arXiv 2606.17945: small init changes how much the residual stream moves, how low-rank the projections are and how much attention goes to sinks)
@torch.no_grad()
def residual_flow(model, tokens: torch.Tensor, ctx=None) -> dict:
    """||h_l - e|| / ||e|| after every block, where e = embed_norm(KAS input) is the stream the first block reads and h_l the stream-mean after block l. A small ratio at the
    end means the blocks barely move the residual stream. Midpoint stacks (item 3, 30 Nov): h_l is the integrator's current state p_cur after block l (stack._trace).
    NOTE (the lead 30 Nov, X36a KAS input residual default on): in the bench harness, where the input is NOT normalised, the input residual lowered this ratio about 10x
    (x36a_g 18.1 vs 178 at the end of a 6-layer stack, 1.9 vs 22.4 after block 0) because e itself grew; that is expected and is not a sign of dead blocks. In v5prod e
    is embed_norm(KAS input + residual), so e's scale is held by the norm's gain and the drop should be much smaller. Also returned: e_rms (RMS of e, the stream the
    first block reads) and input_rms_pre_norm (RMS of the KAS input incl. the residual, before embed_norm); InputScaleWatch warns when e_rms grows > 3x."""
    from v5.model.context import BatchContext
    ctx = ctx or BatchContext()
    D = model.cfg.mtp_depths
    T = tokens.shape[1] - 1 - D
    ids = tokens[:, :T]
    outs = []
    mid = model.cfg.stack_mode.startswith("midpoint")      # item 3: the midpoint stacks report the integrator state p_cur after every block (stack._trace)
    hooks = [] if mid else [b.register_forward_hook(lambda m, a, o: outs.append(o[0].float().mean(2))) for b in model.blocks]
    try:
        was = model.training; model.eval()
        e = model.embed_norm(model.kas.input(ids)).float()
        if mid: model.stack._trace = []
        model.hidden(ids, ctx)
        if mid: outs = [t.float().mean(2) for t in model.stack._trace]
    finally:
        for h in hooks:
            h.remove()
        if mid: model.stack._trace = None
        model.train(was)
    en = e.flatten(1).norm(dim=1)
    ratios = [float(((o - e).flatten(1).norm(dim=1) / en).mean()) for o in outs[-len(model.blocks):]]
    with torch.no_grad():
        was = model.training; model.eval()
        raw = model.kas.input(ids).float()
        model.train(was)
    return {"flow_ratio_per_block": ratios, "flow_ratio_final": ratios[-1], "e_rms": float(e.pow(2).mean().sqrt()), "input_rms_pre_norm": float(raw.pow(2).mean().sqrt())}


class InputScaleWatch:
    """the lead 30 Nov: track e_rms (residual_flow) per eval; the reference is the first eval at step >= ref_step (1000); warn when e_rms > factor (3) x the reference:
    a fast-growing input would crowd out the blocks at depth. The reference is kept in `path` (JSON, written once) so a restart on the same disk keeps it; when
    the file is gone (a new spot node), the first eval after the restart becomes the reference and the result says ref_rebased True.
    ref_rebased is True only when this process started past ref_step (a resumed run) and had to take a new reference; a fresh run whose eval steps skip ref_step
    (evals every 300: the first at or past 1000 is 1200) is not rebased. A file that cannot be read (a job killed while writing it) counts as gone, and the file is
    written under a temporary name and renamed. A NaN, inf or 0 e_rms is never taken as the reference (the next good eval is), and a NaN or inf e_rms always warns
    (e_rms_ratio None): a NaN reference made every later ratio NaN, so the watch never warned again, and a 0 reference raised ZeroDivisionError."""
    def __init__(self, ref_step: int = 1000, factor: float = 3.0, path=None):
        self.ref_step, self.factor, self.path, self.ref, self.ref_at, self.rebased = int(ref_step), float(factor), path, None, None, False
        self.first_step = None
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                ref, at = float(d["e_rms_ref"]), int(d["step"])
            except (OSError, ValueError, KeyError, TypeError):
                ref, at = None, None
            if ref is not None and math.isfinite(ref) and ref > 0:
                self.ref, self.ref_at = ref, at

    def update(self, step: int, e_rms: float) -> dict:
        e = float(e_rms)
        if self.first_step is None:
            self.first_step = int(step)
        if self.ref is None and step >= self.ref_step and math.isfinite(e) and e > 0:
            self.ref, self.ref_at = e, int(step)
            self.rebased = self.path is not None and self.first_step > self.ref_step
            if self.path:
                text = json.dumps({"e_rms_ref": self.ref, "step": self.ref_at})
                _write_atomic(self.path, lambda f: f.write(text.encode("utf-8")))
        ratio = None if self.ref is None or not math.isfinite(e) else e / self.ref
        warn = not math.isfinite(e) or (ratio is not None and ratio > self.factor)
        return {"e_rms": float(e_rms), "e_rms_ref": self.ref, "e_rms_ref_step": self.ref_at, "e_rms_ratio": ratio, "e_rms_warn": bool(warn), "e_rms_ref_rebased": self.rebased}


@torch.no_grad()
def stable_rank(w: torch.Tensor) -> float:
    """||W||_F^2 / sigma_max^2 (1 for a rank-one matrix, n for an orthogonal n x n one); 3-D tensors (experts) = mean over the leading dim, in one batched SVD.
    A zero or empty matrix gives 0.0 (no direction): it was NaN (a zero-initialised projection at step 0; one zero expert made the mean of all experts NaN) or IndexError.
    The SVD runs in fp32 (bf16 weights are cast exactly)."""
    w = w.float()
    if w.numel() == 0:
        return 0.0
    s = torch.linalg.svdvals(w)                                                   # [..., k], largest first
    top = s[..., :1].clamp_min(torch.finfo(s.dtype).tiny)
    return float(((s / top) ** 2).sum(-1).mean())


def stable_ranks(model, patterns=("q_proj.weight", "W_q.weight", "W_down", "down_proj.weight")) -> dict:
    """Stable rank of every parameter whose name ends with / contains one of the patterns (default: attention Q and the FFN down projections), keyed by name."""
    return {n: stable_rank(p.detach()) for n, p in model.named_parameters() if p.ndim in (2, 3) and any(pt in n for pt in patterns)}


@torch.no_grad()
def gsa_sink_score(model, tokens: torch.Tensor, ctx=None) -> dict:
    """Mean attention mass the GSA layers put on their document-start sink keys (queries beyond the sinks only), per GSA layer, torch reference path."""
    from v5.model.context import BatchContext
    from v5.model.gsa import GatedSparseAttention
    ctx = ctx or BatchContext()
    D = model.cfg.mtp_depths
    T = tokens.shape[1] - 1 - D
    layers = {i: b.attn_block.sublayer.layer for i, b in enumerate(model.blocks) if isinstance(b.attn_block.sublayer.layer, GatedSparseAttention)}
    for l in layers.values():
        l.collect_stats = True; l.last_stats = None
    try:
        was = model.training; model.eval(); model.hidden(tokens[:, :T], ctx)
    finally:
        for l in layers.values():
            l.collect_stats = False
        model.train(was)
    return {f"gsa_layer_{i}": {"sink_mass": l.last_stats["sink_mass"], "out_gate_mean": l.last_stats["out_gate_mean"]} for i, l in layers.items() if l.last_stats is not None}


def model_score_fn(model, device="cpu", autocast=None):
    """metric_v1 scorer (v5/eval/metric_v1.py): score_fn(inp, tgt, valid) -> nats [n, L] from per_token_nll (the training head and softcap). The windows are contiguous
    (inp[:, 1:] == tgt[:, :-1]), so the model input is [inp[:, :1], tgt, D pad] in its T + 1 + D layout and its targets are exactly tgt."""
    D = model.cfg.mtp_depths
    def score(inp, tgt, valid):
        t = torch.as_tensor(np.concatenate([inp[:, :1], tgt, np.zeros((len(tgt), D), dtype=np.int64)], 1), device=device)
        was = model.training; model.eval()
        try:
            with torch.autocast(device_type=torch.device(device).type, dtype=autocast, enabled=autocast is not None):
                nll = per_token_nll(model, t)
        finally:
            model.train(was)
        return np.where(valid, nll.double().cpu().numpy(), 0.0)
    return score


def token_counts_corpus_v1(vocab: int = 131072, cache: Optional[str] = None) -> np.ndarray:
    """Counts of every token id over the corpus-v1 TRAIN shards (frequency buckets), computed once and cached (the shards are only read).
    cache: default $V5_ROOT/cache/token_counts_corpus_v1_train.npy, read when the function is called (it was expanded once at import: an unset V5_ROOT made a folder
    literally named "$V5_ROOT" in the working folder, and a V5_ROOT set later was ignored); V5_ROOT unset and no cache given: nothing is cached.
    <cache>.json names the vocab and the train shards (id, token count, hashes) the counts came from; the cache is used only when both still match, so a new vocab or a new
    corpus is counted again (it used to be read forever). Both files are written under a temporary name and renamed; a cache that cannot be read is counted again.
    No train shards found (V5_CORPUS_V1 unset or wrong) raises: the counts were all zeros, every token in bucket "0", and the zeros were cached."""
    from v5.data import corpus_v1 as C
    if cache is None and os.environ.get("V5_ROOT"):
        cache = os.path.join(os.environ["V5_ROOT"], "cache", "token_counts_corpus_v1_train.npy")
    rows = sorted(([m["shard_id"], int(m["token_count"]), m.get("hashes")] for m in C.read_manifests() if m["split"] == "train"), key=lambda r: r[0])
    if not rows:
        raise ValueError(f"no corpus-v1 train shards under {C.CORPUS_V1} (set V5_CORPUS_V1)")
    key = json.dumps({"vocab": int(vocab), "train_shards": rows}, sort_keys=True)
    if cache and os.path.exists(cache) and os.path.exists(cache + ".json"):
        try:
            with open(cache + ".json", encoding="utf-8") as f:
                same = f.read() == key
            out = np.load(cache) if same else None
            if out is not None and out.shape == (int(vocab),) and out.dtype == np.int64:
                return out
        except (OSError, ValueError, EOFError):
            pass
    out = token_counts_from_shards(C.load_shards(split="train"), vocab)
    if cache:
        _write_atomic(cache, lambda f: np.save(f, out))
        _write_atomic(cache + ".json", lambda f: f.write(key.encode("utf-8")))
    return out
