"""Gate for the EOS in v5/eval/eval_hooks.py BpbAccumulator (CPU, no model).
Production rule (TSAI, 3 Dec): the final EOS is a scored target and adds no bytes. In the p1536 KAS byte table the EOS row is 13 bytes
('<|endoftext|>'), so a token_bytes taken from that table would add 13 bytes per document that are not stored text.
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_bpb_accumulator_eos.py"""
import math, os, sys
import numpy as np
import pytest
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.eval import eval_hooks as E

V = 131072
EOS = 130822
LN2 = math.log(2.0)


def run(**kw):
    tb = np.full(V, 2.0); tb[EOS] = 13.0                      # every text token 2 bytes; EOS 13, as in the KAS table
    acc = E.BpbAccumulator(np.ones(V, dtype=np.int64), tb, **kw)
    tg = torch.tensor([[11, 12, 13, EOS], [21, 22, EOS, 0]])  # two rows, each ends a document; the last position of row 2 is padding
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    acc.add(torch.ones(tg.shape), tg, ["english", "indic"], mask)
    return acc.result()


def test_eos_scored_with_zero_bytes_by_default():
    r = run()                                                  # 7 targets scored (5 text + 2 EOS), 10 bytes of text
    assert math.isclose(r["bpb"], 7 / LN2 / 10.0, rel_tol=1e-12)
    assert math.isclose(r["lane_bytes"]["english"], 6.0) and math.isclose(r["lane_bytes"]["indic"], 4.0)


def test_lab_rule_excludes_the_eos():
    r = run(exclude_ids=(EOS,))                                # #971: no bits, no bytes
    assert math.isclose(r["bpb"], 5 / LN2 / 10.0, rel_tol=1e-12)
    assert sum(r["bucket_tokens"].values()) == 5


def test_shipped_behaviour_when_both_are_off():
    r = run(zero_byte_ids=())                                  # as shipped: EOS bits and its 13 KAS bytes
    assert math.isclose(r["bpb"], 7 / LN2 / (10.0 + 26.0), rel_tol=1e-12)
