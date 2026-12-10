# Team 9 review: the rest of `v5/eval/eval_hooks.py`

Reviewer: `Sagar063` (Team 9, evaluation). The rest of Team 9's share is in PR #1 (`raghavTayal`): `metric_v1.py` and the bits-per-byte part of this file (`per_token_nll`, `BpbAccumulator`, `evaluate`, `evaluate_both`, `model_score_fn`).

Reviewed here: `bucket_of`, `token_counts_from_file`, `token_counts_from_shards`, `token_counts_corpus_v1`, `InputScaleWatch`, `stable_rank`, `stable_ranks`.
Read only: `residual_flow` and `gsa_sink_score` need `v5.model`, which is not in this repository, so they cannot run here.

## How to run

    PYTHONPATH=. python -m pytest -q -p no:cacheprovider --tb=no -rf tests/gates/test_eval_hooks_diagnostics.py   # on main's eval_hooks.py: 17 failed, 8 passed
    PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/gates/                                            # with this PR: 28 passed (25 new, 3 existing)
    PYTHONPATH=. python review/profile_eval_hooks_rest.py                                                         # speed and dtype, CPU, synthetic data

Outputs: `review/pytest_eval_hooks_rest_before.log`, `review/pytest_eval_hooks_rest_after.log`, `review/profile_eval_hooks_rest.log`.
With PR #1 applied as well, the two PRs merge without a conflict (they change different lines) and all 39 tests pass.

## 1. Correctness: findings, each with the test that shows it and the fix

| # | Where | What the code does | Test (fails on main) | Fix |
|---|---|---|---|---|
| 1 | `InputScaleWatch.update` | `ref_rebased` is True on a fresh run whose eval steps skip `ref_step`: evals every 300 steps take the reference at step 1200, and the result says "rebased" although nothing restarted. | `test_watch_fresh_run_is_not_rebased` | Rebased only when this process's first eval was already past `ref_step` (a resumed run). |
| 2 | `InputScaleWatch.__init__` | The file is written with `open(path, "w")`, so a job killed while writing leaves it empty or cut off. The restart then crashes in `__init__` (JSONDecodeError, or KeyError for a missing field). | `test_watch_survives_a_broken_reference_file` (4 cases) | A file that cannot be read counts as gone (the docstring's own rule for a missing file). The file is written under a temporary name and renamed. |
| 3 | `InputScaleWatch.update` | A NaN `e_rms` gives no warning (`NaN > 3` is False). A NaN at the reference step becomes the reference, every later ratio is NaN, and the watch never warns again. The NaN is also saved to the file, so restarts stay silent too. | `test_watch_warns_on_nan_and_never_takes_nan_as_reference` | A NaN or inf `e_rms` always warns (ratio None). The reference is only taken from a finite value above 0; otherwise the next good eval is used. |
| 4 | `InputScaleWatch.update` | An `e_rms` of 0 at the reference step raises ZeroDivisionError inside the training loop. | `test_watch_zero_is_not_a_reference` | As in 3. |
| 5 | `stable_rank` | A zero matrix gives NaN (0 / 0): a zero-initialised projection at step 0 logs NaN, and one zero expert makes the mean over all experts NaN. An empty matrix raises IndexError. | `test_stable_rank_zero_and_empty_are_zero_not_nan` | A zero or empty matrix gives 0.0 (no direction). Experts use one batched SVD; the values equal the loop's (test `test_stable_rank_experts_equal_the_mean_of_each`). |
| 6 | `token_counts_from_file` | An empty file raises ValueError (`np.memmap` cannot map an empty file). | `test_counts_from_file_empty_file_gives_zeros` | Returns zeros. |
| 7 | `token_counts_from_file`, `token_counts_from_shards` | An id at or past `vocab` is dropped without a word (`[:vocab]`). Reading a file with the wrong dtype (uint16 ids read as uint32) pairs two ids into one huge id: the counts come out almost all zero, and on real data `bincount` allocates max id + 1 counts (up to 4.3e9 x 8 bytes). | `test_counts_from_file_rejects_an_id_past_the_vocab`, `test_counts_from_file_wrong_dtype_is_a_clear_error`, `test_counts_from_shards_rejects_an_id_past_the_vocab` | ValueError that names the file or shard and the largest id. The largest valid id (`vocab - 1`) is counted: `test_counts_from_file_length_one_and_largest_id`. |
| 8 | `token_counts_corpus_v1` | The default cache path is expanded once, at import. With `V5_ROOT` unset it stays `$V5_ROOT/cache/...`, and a folder literally named `$V5_ROOT` appears in the working folder (it happened in this review's first test run). A `V5_ROOT` set after import is ignored. | `test_corpus_v1_counts_with_v5_root_unset_make_no_dollar_folder`, `test_corpus_v1_counts_read_v5_root_when_called` | `cache=None`, resolved when the function is called. With `V5_ROOT` unset and no `cache`, nothing is written. |
| 9 | `token_counts_corpus_v1` | The cache is never checked. A new vocab gets the old array (wrong length). A new corpus (corpus v2 is planned) gets the old counts forever. | `test_corpus_v1_cache_follows_vocab_and_shards` | A side file `<cache>.json` holds the vocab and the train shards (id, token count, hashes). The cache is used only when both match; otherwise it is counted again. |
| 10 | `token_counts_corpus_v1` | When no train shards are found (`V5_CORPUS_V1` unset or wrong, so the reader's glob finds nothing), the counts are all zeros: every token lands in bucket "0". The zeros are then cached. | `test_corpus_v1_no_train_shards_is_an_error_not_zeros` | ValueError naming the folder that was searched. Nothing is cached. |
| 11 | `token_counts_corpus_v1` | `np.save` writes straight to the cache path, so a killed job leaves half a file and every later run fails in `np.load`. | `test_corpus_v1_crash_while_saving_leaves_no_half_file` | Written under a temporary name and renamed. A cache that cannot be read is counted again. |

The names and arguments are unchanged, except for two things: `token_counts_from_shards` gains an optional `chunk` argument (the same default as the file version), and `token_counts_corpus_v1`'s `cache` default is now `None` (resolved at the call). `InputScaleWatch.update` returns the same keys. An existing cache written without the side file is counted again once.

### Smaller notes, no change made

- `token_counts_from_shards` counts a shard without a `split` attribute as train. Every `loader.Shard` has one, so this only matters for other objects passed in.
- `token_counts_from_shards` copied a whole shard to int64 (8 bytes a token) at once. It now works in chunks like the file version. I found no cap on train shard size, so I make no claim about memory on the real corpus.
- `InputScaleWatch`: the file holds no run id, so a path reused by a new run takes the old run's reference. Use one path per run.
- `InputScaleWatch` opened files without closing them (`json.load(open(path))`). Fixed along with item 2.
- `stable_ranks` (a question for the trainer): under sharded training (FSDP), `named_parameters()` can return flat or sharded tensors. 1-D ones are skipped without a word, and sharded 2-D ones would give the rank of a slice. It should run on full weights. I can't test this here.
- `residual_flow` (read only): runs `model.kas.input(ids)` twice (lines 161 and 174 of main), where the second result could reuse the first. The norms include padded positions, because no mask is applied to `e` or to the block outputs.
- `gsa_sink_score` (read only): reports the stats of the last forward only, which is one batch. Nothing found.

## 2. Tests

`tests/gates/test_eval_hooks_diagnostics.py` covers 25 cases, CPU only, with no corpus and no model (the corpus reader is replaced by small fakes). It includes every edge case the brief asks for:

- **empty input:** an empty file, an empty shard, an empty matrix, `bucket_of` of an empty array;
- **length one:** a one-id file, a one-token shard, a 1 x 1 matrix;
- **the largest id:** `vocab - 1` counted, `vocab` refused;
- **a second process:** a separate Python process writes the `InputScaleWatch` reference, and this process reads it. A job killed while saving is covered for both files.

It also checks the decade edges of `bucket_of` (9/10, 99/100, ... 999,999/1,000,000) and the known stable ranks (identity n gives n, rank one gives 1, diag(2, 1) gives 1.25, bf16 input).

## 3. Speed (one profile, CPU, `review/profile_eval_hooks_rest.log`)

- **Token counts**, 32M uint32 ids, vocab 131,072: `bincount` is about half the time and the cast to int64 about a quarter. The new id check is one `max` pass, about 10% more. The original and reviewed code give the same counts. The corpus-v1 counts are made once and cached, so this cost is paid once.
- **`stable_rank`**: the SVD is the whole cost (the Frobenius part is under 1%). One batched SVD for the experts is not faster on CPU than the loop: the same cost within noise. A cheaper sigma_max (power iteration) is not a good trade here. At random init sigma_2 / sigma_max is about 0.997 for a 1024 x 4096 matrix, so power iteration converges very slowly, and the full SVD stays.

## 4. Dtype audit

- **`bucket_of`:** int64 counts and float64 `log10`. Every decade edge from 9/10 to 10^15 - 1 / 10^15 lands in the right bucket (the buckets stop at 7 = 1M+).
- **Token counts:** int64 accumulators, with no overflow below 9.2e18. Ids are uint32 on disk and cast to int64 before `bincount`.
- **`stable_rank`:** the SVD runs in fp32, and fp32 vs fp64 differ by about 1e-6 (relative) on 1024 x 4096 and on expert-sized matrices. bf16 weights cast to fp32 exactly. The bf16 rounding of the weights themselves moves the value by about 2e-5.
- **`InputScaleWatch`:** Python floats (fp64). `e_rms` arrives from `residual_flow` as an fp32 mean.
- **`residual_flow`:** where a cast changes a result. With the block output in bf16 (under autocast), a true flow ratio of 1e-3 measures as about 2e-3, and 1e-4 also measures as about 2e-3. So under bf16 autocast, a ratio below about 2e-3 is rounding noise. The ratios quoted in the docstring (1.9 to 178) are far above it, so nothing changes for them.
