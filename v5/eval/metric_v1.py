"""metric_v1 bits per byte on the corpus-v1 VALIDATION split, per lane (the lead 30 Nov; definition accepted in principle in #971).  [v5prod/v5/eval/metric_v1.py]
New file. Definition (#971): bytes as stored before the tokenizer normalizer (n_raw_bytes of docs.parquet; the stored text stays NFC), pooled bits over pooled bytes; a lane's
score pools its documents; the overall score pools all lanes.
Scoring, production rule (TSAI, 3 Dec): every document is scored on its own with ONE leading EOS 130822 as context (corpus-v1 has no BOS; in the packed training stream
the previous document's EOS is the start token), and its final EOS is a scored target, so each of its n_tokens tokens is predicted exactly once. The EOS adds bits and no
bytes. The lab definition (#971) and Team 9's shard scorer (#1051) differ in both: BOS 130725 as start token and the final EOS not scored (n_tokens - 1 targets);
`start_token=130725, score_final_eos=False` gives that rule exactly. A document longer than the window is cut into consecutive windows of `window` targets; a later window keeps one
token of context, the last target of the window before it (Team 5's DocumentWindows rule), and nothing crosses documents.
score_fn(inp [n, L] int64, tgt [n, L] int64, valid [n, L] bool) -> nats per position [n, L] (float64); `valid` marks the positions that count."""
from __future__ import annotations
import math
from typing import Callable, Dict, List, Optional
import numpy as np
from v5.data import corpus_v1 as C

LN2 = math.log(2.0)


def windows_of(tokens: np.ndarray, start: int, window: int):
    """Windows of `window` targets over `start` + tokens; a later window's input begins with the previous window's last target."""
    seq = np.concatenate([[start], np.asarray(tokens, dtype=np.int64)])
    for a in range(0, len(seq) - 1, window):
        b = min(a + window, len(seq) - 1)
        yield seq[a:b], seq[a + 1:b + 1]


def metric_v1(score_fn: Callable, manifests: Optional[List[dict]] = None, window: int = 2048, batch: int = 16, max_docs_per_shard: Optional[int] = None,
              lanes: Optional[List[str]] = None, start_token: Optional[int] = None, score_final_eos: bool = True) -> dict:
    ms = [m for m in (manifests or C.read_manifests()) if m["split"] == "validation" and (lanes is None or m["capability_lane"] in lanes)]
    bits: Dict[str, float] = {}; byts: Dict[str, int] = {}; ntok: Dict[str, int] = {}; ndoc: Dict[str, int] = {}
    pbits: Dict[str, float] = {}; pbyts: Dict[str, int] = {}; plane: Dict[str, str] = {}
    pend: List[tuple] = []
    def flush():
        if not pend: return
        L = max(len(i) for _, i, _ in pend)
        inp = np.zeros((len(pend), L), dtype=np.int64); tgt = np.zeros_like(inp); val = np.zeros(inp.shape, dtype=bool)
        for k, (_, i, t) in enumerate(pend): inp[k, :len(i)] = i; tgt[k, :len(t)] = t; val[k, :len(t)] = True
        nats = np.asarray(score_fn(inp, tgt, val), dtype=np.float64)
        for k, (key, _, _) in enumerate(pend):
            b = float(nats[k][val[k]].sum()) / LN2; lane, pack = key
            bits[lane] = bits.get(lane, 0.0) + b; pbits[pack] = pbits.get(pack, 0.0) + b
        pend.clear()
    for m in ms:
        sh = C.load_shard(m); rb = C.raw_bytes(m); lane = m["capability_lane"]; pack = m["pack_id"]; eos = int(m["eos_token_id"])
        start = eos if start_token is None else int(start_token); plane[pack] = lane
        idx = np.concatenate([sh.doc_starts, [len(sh.tokens)]])
        nd = len(sh.doc_starts) if max_docs_per_shard is None else min(len(sh.doc_starts), max_docs_per_shard)
        for d in range(nd):
            toks = sh.tokens[idx[d]:idx[d + 1]]
            if int(toks[-1]) != eos: raise ValueError(f"{m['shard_id']} doc {d} does not end with EOS")
            doc = toks if score_final_eos else toks[:-1]                    # production: the final EOS is a target; #971: it is not
            for i, t in windows_of(doc, start, window):
                pend.append(((lane, pack), i, t))
                if len(pend) >= batch: flush()
            byts[lane] = byts.get(lane, 0) + int(rb[d]); ntok[lane] = ntok.get(lane, 0) + len(doc); ndoc[lane] = ndoc.get(lane, 0) + 1
            pbyts[pack] = pbyts.get(pack, 0) + int(rb[d])
    flush()
    if not sum(byts.values()):
        raise ValueError("metric_v1: no validation bytes scored (empty shard set or only EOS-only documents)")
    per_lane = {l: bits[l] / byts[l] for l in bits if byts[l]}
    per_pack = {p: {"lane": plane[p], "bpb": pbits[p] / pbyts[p], "bits": pbits[p], "bytes": pbyts[p]} for p in pbits if pbyts[p]}
    lane_pack_mean = {l: float(np.mean([v["bpb"] for v in per_pack.values() if v["lane"] == l])) for l in per_lane}
    return {"bpb": sum(bits.values()) / sum(byts.values()), "per_lane": per_lane, "per_pack": per_pack, "lane_pack_mean": lane_pack_mean,
            "bits": bits, "bytes": byts, "tokens": ntok, "docs": ndoc,
            "definition": "metric_v1: pooled bits / pooled n_raw_bytes, validation split, final EOS " + ("scored" if score_final_eos else "not scored")
                          + ", one leading " + ("EOS" if start_token is None else f"token {int(start_token)}") + " per document, window " + str(window)}
