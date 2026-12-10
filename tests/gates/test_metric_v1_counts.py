"""Gate for what v5/eval/metric_v1.py scores on a real shard-v1 layout (CPU, a 2-document synthetic shard written to a temp folder).

Production rule (TSAI, 3 Dec): one leading EOS as context, and the final EOS is a scored target that adds no bytes. The lab definition
(#971, teams/09-evaluation/metric_v1.md on era-v5-lab main) and Team 9's shard scorer (#1051) start with BOS and never score the final EOS
(corpus-v1 validation: 37,438,072 tokens, 37,397,114 scored); `start_token=130725, score_final_eos=False` gives that rule.
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_metric_v1_counts.py"""
import json, math, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.data import corpus_v1 as C
from v5.eval import metric_v1 as M

EOS = 130822
WINDOW, BATCH = 2048, 16                                       # stage values are passed explicitly (no default in metric_v1)
DOCS = [[11, 12, 13, EOS], [21, 22, 23, 24, 25, 26, EOS]]          # two documents, 4 and 7 tokens, each ends with EOS
RAW_BYTES = [9, 17]                                                 # n_raw_bytes of the two documents


def write_shard(root, docs=DOCS, raw=RAW_BYTES, lane="english", pack="en-test", split="validation", sid="en-test-validation-000000"):
    pq = pytest.importorskip("pyarrow.parquet"); pa = pytest.importorskip("pyarrow")
    toks = np.array([t for d in docs for t in d], dtype="<u4")
    hdr = np.zeros(256, dtype="<i4"); hdr[:3] = [C.MAGIC, C.VERSION, len(toks)]
    with open(os.path.join(root, sid + ".bin"), "wb") as f:
        f.write(hdr.tobytes()); f.write(toks.tobytes())
    starts = np.cumsum([0] + [len(d) for d in docs]).astype(np.int64)
    np.save(os.path.join(root, sid + ".idx.npy"), starts)
    pq.write_table(pa.table({"doc_id": [f"d{i}" for i in range(len(docs))], "n_tokens": [len(d) for d in docs],
                             "n_raw_bytes": list(raw)}), os.path.join(root, sid + ".docs.parquet"))
    m = {"schema_version": "shard-v1", "shard_id": sid, "pack_id": pack, "capability_lane": lane, "split": split,
         "token_count": int(len(toks)), "doc_count": len(docs), "eos_token_id": EOS,
         "payload_uri": sid + ".bin", "index_uri": sid + ".idx.npy", "sample_metadata_uri": sid + ".docs.parquet"}
    json.dump(m, open(os.path.join(root, sid + ".json"), "w"))


def one_nat(inp, tgt, valid):
    """A model that puts exactly 1 nat on every scored target, and records the targets it was asked about."""
    one_nat.seen.extend(int(t) for t, v in zip(np.ravel(tgt), np.ravel(valid)) if v)
    return np.where(valid, 1.0, 0.0)


def run(tmp_path, window=WINDOW, **kw):
    write_shard(str(tmp_path))
    one_nat.seen = []
    return M.metric_v1(one_nat, manifests=C.read_manifests(str(tmp_path)), window=window, batch=BATCH, **kw)


def test_production_default_scores_every_token_including_the_final_eos(tmp_path):
    r = run(tmp_path)
    assert one_nat.seen == [x for d in DOCS for x in d]                        # 4 + 7 tokens, each once, final EOS included
    assert r["tokens"]["english"] == sum(len(d) for d in DOCS)
    assert r["bytes"]["english"] == sum(RAW_BYTES)                              # the EOS adds bits, no bytes
    assert math.isclose(r["bits"]["english"], 11 / math.log(2.0), rel_tol=1e-12)


def test_lab_rule_does_not_score_the_final_eos(tmp_path):
    r = run(tmp_path, score_final_eos=False)
    assert EOS not in one_nat.seen and one_nat.seen == [x for d in DOCS for x in d[:-1]]
    assert r["tokens"]["english"] == sum(len(d) - 1 for d in DOCS)
    assert "not scored" in r["definition"]


def test_bytes_and_pooling(tmp_path):
    r = run(tmp_path)
    assert r["bytes"]["english"] == sum(RAW_BYTES)                              # n_raw_bytes, pooled
    assert math.isclose(r["bpb"], r["bits"]["english"] / sum(RAW_BYTES), rel_tol=1e-12)


def test_every_token_once_with_small_windows(tmp_path):
    for window in (1, 2, 3, 64):
        run(tmp_path, window=window)
        assert one_nat.seen == [x for d in DOCS for x in d], window              # production: each token once, in order
        run(tmp_path, window=window, score_final_eos=False)
        assert one_nat.seen == [x for d in DOCS for x in d[:-1]], window         # lab rule: each text token once


def test_start_token_is_the_first_context(tmp_path):
    seen_first = []
    def first(inp, tgt, valid):
        seen_first.extend(int(r[0]) for r, v in zip(inp, valid) if v[0])
        return np.where(valid, 1.0, 0.0)
    write_shard(str(tmp_path)); ms = C.read_manifests(str(tmp_path))
    M.metric_v1(first, manifests=ms, window=WINDOW, batch=BATCH)                                            # production: EOS as start token (documents are shorter than a window)
    assert seen_first == [EOS, EOS]
    seen_first.clear()
    M.metric_v1(first, manifests=ms, window=WINDOW, batch=BATCH, start_token=130725)                        # #971 / Team 5's trainer: BOS
    assert seen_first == [130725, 130725]


def test_per_pack_and_lane_pack_mean(tmp_path):
    write_shard(str(tmp_path))
    write_shard(str(tmp_path), docs=[[31, 32, EOS]], raw=[5], pack="en-other", sid="en-other-validation-000000")
    one_nat.seen = []
    r = M.metric_v1(one_nat, manifests=C.read_manifests(str(tmp_path)), window=WINDOW, batch=BATCH)
    assert set(r["per_pack"]) == {"en-test", "en-other"}
    assert all(v["lane"] == "english" for v in r["per_pack"].values())
    assert math.isclose(r["per_pack"]["en-other"]["bpb"], 3 / math.log(2.0) / 5, rel_tol=1e-12)
    assert math.isclose(r["per_lane"]["english"], (11 + 3) / math.log(2.0) / (26 + 5), rel_tol=1e-12)   # lane = pooled, not the pack mean
    assert math.isclose(r["lane_pack_mean"]["english"], np.mean([v["bpb"] for v in r["per_pack"].values()]), rel_tol=1e-12)


def test_eos_only_document(tmp_path):
    write_shard(str(tmp_path), docs=[[EOS], [41, EOS]], raw=[0, 3])
    ms = C.read_manifests(str(tmp_path))
    one_nat.seen = []; r = M.metric_v1(one_nat, manifests=ms, window=WINDOW, batch=BATCH)
    assert one_nat.seen == [EOS, 41, EOS] and r["tokens"]["english"] == 3 and r["docs"]["english"] == 2
    one_nat.seen = []; r = M.metric_v1(one_nat, manifests=ms, window=WINDOW, batch=BATCH, score_final_eos=False)
    assert one_nat.seen == [41] and r["tokens"]["english"] == 1


def test_empty_set_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="no validation bytes"):
        M.metric_v1(one_nat, manifests=[], window=WINDOW, batch=BATCH)


def test_window_and_batch_are_required(tmp_path):
    write_shard(str(tmp_path)); ms = C.read_manifests(str(tmp_path))
    with pytest.raises(TypeError, match="window"):
        M.metric_v1(one_nat, manifests=ms, batch=BATCH)
    with pytest.raises(TypeError, match="batch"):
        M.metric_v1(one_nat, manifests=ms, window=WINDOW)
