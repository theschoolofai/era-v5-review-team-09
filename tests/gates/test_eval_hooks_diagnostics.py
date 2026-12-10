"""Team 9 review of the rest of v5/eval/eval_hooks.py: bucket_of, token_counts_from_file, token_counts_from_shards, token_counts_corpus_v1, InputScaleWatch,
stable_rank. CPU only, no corpus and no model needed (the corpus reader is replaced by small fakes).
Edge cases asked for in the review brief: empty input, length one, the largest id, a second process.
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_eval_hooks_diagnostics.py"""
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from v5.data import corpus_v1 as C
from v5.eval import eval_hooks as H

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------- bucket_of
def test_bucket_of_decade_edges():
    counts = np.array([0, 1, 9, 10, 99, 100, 999, 1000, 9999, 10_000, 99_999, 100_000, 999_999, 1_000_000, 10**7, 10**12])
    want = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7]
    assert H.bucket_of(counts).tolist() == want
    assert H.bucket_of(np.array([], dtype=np.int64)).tolist() == []          # empty input


# ---------------------------------------------------------------- token_counts_from_file
def _write_ids(path, ids, dtype=np.uint32):
    np.asarray(ids, dtype=dtype).tofile(path)
    return str(path)


def test_counts_from_file_empty_file_gives_zeros(tmp_path):
    p = _write_ids(tmp_path / "empty.bin", [])
    assert H.token_counts_from_file(p, vocab=5).tolist() == [0, 0, 0, 0, 0]


def test_counts_from_file_length_one_and_largest_id(tmp_path):
    assert H.token_counts_from_file(_write_ids(tmp_path / "one.bin", [4]), vocab=5).tolist() == [0, 0, 0, 0, 1]


def test_counts_from_file_rejects_an_id_past_the_vocab(tmp_path):
    # id 5 with vocab 5: the file and the vocab (or the dtype) disagree. It used to be dropped without a word.
    p = _write_ids(tmp_path / "big.bin", [1, 5, 2])
    with pytest.raises(ValueError, match="vocab"):
        H.token_counts_from_file(p, vocab=5)


def test_counts_from_file_wrong_dtype_is_a_clear_error(tmp_path):
    # a uint16 file read as uint32 pairs two ids into one huge id: it must stop with a clear error, not drop the ids or allocate a huge array
    p = _write_ids(tmp_path / "u16.bin", [1, 2, 3, 4], dtype=np.uint16)
    with pytest.raises(ValueError, match="vocab"):
        H.token_counts_from_file(p, vocab=131072)


def test_counts_from_file_chunk_edges_match_numpy(tmp_path):
    ids = np.random.default_rng(0).integers(0, 50, size=1001)
    p = _write_ids(tmp_path / "r.bin", ids)
    got = H.token_counts_from_file(p, vocab=50, chunk=7)
    assert got.tolist() == np.bincount(ids, minlength=50).tolist()


# ---------------------------------------------------------------- token_counts_from_shards
def _shard(ids, split="train"):
    return SimpleNamespace(tokens=np.asarray(ids, dtype=np.uint32), split=split)


def test_counts_from_shards_train_only_and_length_one():
    shards = [_shard([0, 1, 1]), _shard([2], split="validation"), _shard([3]), _shard([])]
    assert H.token_counts_from_shards(shards, vocab=4).tolist() == [1, 2, 0, 1]


def test_counts_from_shards_rejects_an_id_past_the_vocab():
    with pytest.raises(ValueError, match="vocab"):
        H.token_counts_from_shards([_shard([0, 4])], vocab=4)


# ---------------------------------------------------------------- token_counts_corpus_v1 (corpus reader replaced by fakes)
def _fake_corpus(monkeypatch, train):
    """train: {shard_id: list of ids}. Also one held-out shard that must never be counted."""
    mans = [{"shard_id": k, "split": "train", "token_count": len(v), "hashes": {"bin": "h-" + k}} for k, v in train.items()]
    mans.append({"shard_id": "held", "split": "validation", "token_count": 1, "hashes": {"bin": "h-held"}})
    shards = {k: _shard(v) for k, v in train.items()}
    monkeypatch.setattr(C, "read_manifests", lambda root=C.CORPUS_V1: [dict(m) for m in mans])
    monkeypatch.setattr(C, "load_shards", lambda root=C.CORPUS_V1, split=None: [shards[k] for k in train] + ([] if split == "train" else [_shard([0], "validation")]))


def test_corpus_v1_counts_with_v5_root_unset_make_no_dollar_folder(tmp_path, monkeypatch):
    # The default cache path was expanded once, at import. With V5_ROOT unset it stayed "$V5_ROOT/cache/..." and a folder named "$V5_ROOT" appeared in the working folder.
    monkeypatch.delenv("V5_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    _fake_corpus(monkeypatch, {"a": [0, 1, 1]})
    assert H.token_counts_corpus_v1(vocab=3).tolist() == [1, 2, 0]
    assert not (tmp_path / "$V5_ROOT").exists()
    assert os.listdir(tmp_path) == []


def test_corpus_v1_counts_read_v5_root_when_called(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("V5_ROOT", str(tmp_path / "root"))
    _fake_corpus(monkeypatch, {"a": [0, 1, 1]})
    H.token_counts_corpus_v1(vocab=3)
    assert (tmp_path / "root" / "cache" / "token_counts_corpus_v1_train.npy").exists()


def test_corpus_v1_cache_follows_vocab_and_shards(tmp_path, monkeypatch):
    cache = str(tmp_path / "c" / "counts.npy")
    _fake_corpus(monkeypatch, {"a": [0, 1, 1]})
    assert H.token_counts_corpus_v1(vocab=3, cache=cache).tolist() == [1, 2, 0]
    assert H.token_counts_corpus_v1(vocab=4, cache=cache).tolist() == [1, 2, 0, 0]          # new vocab: counted again
    _fake_corpus(monkeypatch, {"a": [0, 1, 1], "b": [2, 2]})                                 # new corpus (a shard added): counted again
    assert H.token_counts_corpus_v1(vocab=4, cache=cache).tolist() == [1, 2, 2, 0]
    _fake_corpus(monkeypatch, {"a": [0, 1, 1], "b": [2, 2]})
    monkeypatch.setattr(C, "load_shards", lambda *a, **k: pytest.fail("the cache should have been used"))
    assert H.token_counts_corpus_v1(vocab=4, cache=cache).tolist() == [1, 2, 2, 0]          # same vocab and shards: read from the cache


def test_corpus_v1_no_train_shards_is_an_error_not_zeros(tmp_path, monkeypatch):
    # V5_CORPUS_V1 unset or wrong: the reader finds no shards. The counts were all zeros (every token in bucket "0") and those zeros were cached.
    cache = str(tmp_path / "counts.npy")
    _fake_corpus(monkeypatch, {})
    with pytest.raises(ValueError, match="no corpus-v1 train shards"):
        H.token_counts_corpus_v1(vocab=3, cache=cache)
    assert not os.path.exists(cache)


def test_corpus_v1_crash_while_saving_leaves_no_half_file(tmp_path, monkeypatch):
    cache = str(tmp_path / "counts.npy")
    _fake_corpus(monkeypatch, {"a": [0, 1, 1]})
    real_save = np.save

    def crash(file, arr, *a, **k):                                                         # write a few bytes, then die (a killed job, a full disk)
        if isinstance(file, (str, os.PathLike)):
            with open(file, "wb") as f:
                f.write(b"\x93NUMPY")
        else:
            file.write(b"\x93NUMPY")
            file.flush()
        raise OSError("killed while saving")
    monkeypatch.setattr(np, "save", crash)
    with pytest.raises(OSError):
        H.token_counts_corpus_v1(vocab=3, cache=cache)
    monkeypatch.setattr(np, "save", real_save)
    assert H.token_counts_corpus_v1(vocab=3, cache=cache).tolist() == [1, 2, 0]             # the next run counts again instead of failing on half a file


# ---------------------------------------------------------------- InputScaleWatch
def test_watch_fresh_run_is_not_rebased(tmp_path):
    # Evals every 300 steps: the first eval at or past step 1000 is step 1200. Nothing restarted, so ref_rebased must be False.
    w = H.InputScaleWatch(path=str(tmp_path / "ref.json"))
    for step in (0, 300, 600, 900):
        assert w.update(step, 1.0)["e_rms_ref"] is None
    r = w.update(1200, 1.0)
    assert (r["e_rms_ref"], r["e_rms_ref_step"], r["e_rms_ref_rebased"]) == (1.0, 1200, False)


def test_watch_restart_without_the_file_is_rebased(tmp_path):
    w = H.InputScaleWatch(path=str(tmp_path / "ref.json"))                                  # a new node: the file is gone, the run resumes at step 5000
    r = w.update(5000, 2.0)
    assert (r["e_rms_ref"], r["e_rms_ref_step"], r["e_rms_ref_rebased"]) == (2.0, 5000, True)


def test_watch_second_process_keeps_the_reference(tmp_path):
    # A second process (the restarted job) reads the reference that the first process wrote.
    path = str(tmp_path / "ref.json")
    code = ("from v5.eval.eval_hooks import InputScaleWatch as W; import sys; w = W(path=sys.argv[1]); w.update(900, 1.0); print(w.update(1000, 2.0)['e_rms_ref'])")
    env = dict(os.environ, PYTHONPATH=REPO)
    out = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True, env=env, cwd=REPO, check=True).stdout.strip()
    assert out == "2.0"
    r = H.InputScaleWatch(path=path).update(3000, 7.0)
    assert (r["e_rms_ref"], r["e_rms_ref_step"], r["e_rms_ratio"], r["e_rms_warn"], r["e_rms_ref_rebased"]) == (2.0, 1000, 3.5, True, False)


@pytest.mark.parametrize("text", ["", '{"e_rms_ref": 1.', "not json", '{"step": 1000}'])
def test_watch_survives_a_broken_reference_file(tmp_path, text):
    # A job killed while writing the file left it empty or cut off. The restart crashed in __init__ (JSONDecodeError / KeyError).
    path = tmp_path / "ref.json"
    path.write_text(text)
    r = H.InputScaleWatch(path=str(path)).update(5000, 2.0)
    assert (r["e_rms_ref"], r["e_rms_ref_rebased"]) == (2.0, True)
    assert json.loads(path.read_text()) == {"e_rms_ref": 2.0, "step": 5000}


def test_watch_warns_on_nan_and_never_takes_nan_as_reference(tmp_path):
    w = H.InputScaleWatch(path=str(tmp_path / "ref.json"))
    r = w.update(1000, float("nan"))
    assert r["e_rms_warn"] is True and r["e_rms_ref"] is None                               # a NaN stream is the worst case: warn, and do not keep it
    assert not (tmp_path / "ref.json").exists()
    assert w.update(1100, 1.0)["e_rms_ref"] == 1.0
    assert w.update(1200, float("inf"))["e_rms_warn"] is True
    assert w.update(1300, float("nan"))["e_rms_warn"] is True
    assert w.update(1400, 5.0)["e_rms_warn"] is True
    assert w.update(1500, 2.0)["e_rms_warn"] is False


def test_watch_zero_is_not_a_reference():
    w = H.InputScaleWatch()
    r = w.update(1000, 0.0)                                                                 # used to raise ZeroDivisionError on this line
    assert r["e_rms_ref"] is None and r["e_rms_warn"] is False
    assert w.update(1100, 2.0)["e_rms_ref"] == 2.0


# ---------------------------------------------------------------- stable_rank
def test_stable_rank_known_values():
    assert H.stable_rank(torch.eye(6)) == pytest.approx(6.0, rel=1e-6)                     # orthogonal n x n: n
    assert H.stable_rank(torch.outer(torch.arange(1., 5.), torch.arange(1., 4.))) == pytest.approx(1.0, rel=1e-6)   # rank one: 1
    assert H.stable_rank(torch.tensor([[3.0]])) == pytest.approx(1.0)                      # length one
    assert H.stable_rank(torch.diag(torch.tensor([2.0, 1.0]))) == pytest.approx(1.25, rel=1e-6)
    assert H.stable_rank(torch.eye(4, dtype=torch.bfloat16)) == pytest.approx(4.0, rel=1e-6)


def test_stable_rank_experts_equal_the_mean_of_each():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(5, 16, 24, generator=g)
    one_by_one = sum(H.stable_rank(x) for x in w) / len(w)
    assert H.stable_rank(w) == pytest.approx(one_by_one, rel=1e-5)


def test_stable_rank_zero_and_empty_are_zero_not_nan():
    # zero-init projections at step 0 gave NaN, and one zero expert made the mean of all experts NaN
    assert H.stable_rank(torch.zeros(4, 4)) == 0.0
    w = torch.stack([torch.eye(4), torch.zeros(4, 4)])
    assert H.stable_rank(w) == pytest.approx(2.0, rel=1e-6)
    assert H.stable_rank(torch.zeros(0, 4)) == 0.0                                          # empty input: used to raise IndexError
    assert not math.isnan(H.stable_rank(torch.zeros(3, 4, 4)))
