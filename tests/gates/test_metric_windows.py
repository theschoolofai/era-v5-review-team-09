"""Gate for the window logic of v5/eval/metric_v1.py (CPU, no shard needed). Run: PYTHONPATH=. python -m pytest -q tests/gates/test_metric_windows.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.eval import metric_v1 as M

EOS = 130822


def test_every_token_is_predicted_exactly_once_with_one_leading_eos():
    toks = np.arange(1, 11, dtype=np.int64)                         # a 10-token document (the real ones end with EOS; the logic is the same)
    for window in (3, 4, 10, 64):
        got = [(i.tolist(), t.tolist()) for i, t in M.windows_of(toks, EOS, window)]
        targets = [x for _, t in got for x in t]
        assert targets == toks.tolist()                              # each token is a target once, in order
        assert got[0][0][0] == EOS                                   # the first window starts with the EOS context
        assert all(len(i) == len(t) <= window for i, t in got)      # inputs and targets line up and never exceed the window


def test_later_windows_keep_one_token_of_context():
    toks = np.arange(1, 8, dtype=np.int64)
    w = list(M.windows_of(toks, EOS, 3))
    assert [i.tolist() for i, _ in w] == [[EOS, 1, 2], [3, 4, 5], [6]]   # window 2 predicts 4 from 3, the last target of window 1 (Team 5's rule)


def test_single_token_document_and_ln2():
    w = list(M.windows_of(np.array([5], dtype=np.int64), EOS, 8))
    assert len(w) == 1 and w[0][0].tolist() == [EOS] and w[0][1].tolist() == [5]
    assert abs(M.LN2 - 0.6931471805599453) < 1e-15
