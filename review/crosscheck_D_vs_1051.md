# Cross-check: metric_v1 with this PR at #971's lab rule (score_final_eos=False, start_token=130725) vs Team 9's val_bpb.py --shards (#1051)

Same checkpoint (step 1,221), same 66 documents (first 2 of each of the 33 corpus-v1 validation shards), CPU fp32.

| | metric_v1 D | val_bpb.py | difference | tokens D / 1051 | bytes D / 1051 |
|---|---:|---:|---:|---|---|
| ALL | 2.298342727 | 2.298342727 | -4.4e-16 | 77,016 / 77,016 | 483,095 / 483,095 |
| lane code | 3.543527338 | 3.543527338 | +4.4e-16 | 18,049 / 18,049 | 65,285 / 65,285 |
| lane code-adjacent | 2.771510319 | 2.771510319 | +0.0e+00 | 7,665 / 7,665 | 28,749 / 28,749 |
| lane english | 1.761823260 | 1.761823260 | +2.2e-16 | 3,360 / 3,360 | 14,769 / 14,769 |
| lane indic | 2.055995440 | 2.055995440 | -4.4e-16 | 44,507 / 44,507 | 362,485 / 362,485 |
| lane math | 3.016595282 | 3.016595282 | +0.0e+00 | 2,194 / 2,194 | 6,078 / 6,078 |
| lane science | 1.689266252 | 1.689266252 | +0.0e+00 | 1,241 / 1,241 | 5,729 / 5,729 |

33 packs compared too (not listed): largest bpb difference over all rows 8.9e-16; token or byte count mismatches: 0
Lane pack means: code 3.677176 / 3.677176, code-adjacent 2.765257 / 2.765257, english 1.761823 / 1.761823, indic 2.011847 / 2.011847, math 3.016595 / 3.016595, science 1.689266 / 1.689266
