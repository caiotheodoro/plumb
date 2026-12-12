# Plan status

| Promise | Status | Best measured value | Trigger that closes it |
|---|---|---|---|
| Arithmetic-error recall 100% | Not met by a model | Rule program on text: `docs/LM_ZERO_SHOT.json` `/rule_program_full_benchmark` | A registered model row meets it on held-out v0.7 files |
| Severity-weighted recall > 0.95 | Not met by a model | same | same |
| Precision > 95% | Not met | 7B scan row: `docs/ROUND3_RESULTS.json` `/official_scan/precision` (NOT_VERIFIED) | Round 3 evidence is committed and verified; then P4 runs |
| Corrected-figure exact match > 95% | Not met by a model | same | same |
| Parse 100% | Per row | each row's parse-rate field | A registered row reaches it under the frozen protocol |
| Three-model head-to-head | Not run; 27B/28B cut in Round 2 | none | Owner approves an AWS instance with enough GPU memory; frontier rows are rerun on fixed rendering with committed predictions. The H2H lane is prefreeze machinery only at this commit, not a substitute result |
| P4 RLVR | Not done | none | The 7B extractor beats its zero-shot base in a future registered H2H; reward is then registered |
| P5 self-play and judges | Not done | none | Upstream trains `qwen3_5` with grad on the same recipe |
| Equal-N curriculum | Parked | `docs/PATH_A_RESULTS.json` `/rows_equal_n_clean` | A novelty metric leaves room above the naive buffer; sampler-owned marginal exists |
| Blend-ratio sweep | Prefreeze v0.7 harness machinery only; not frozen or run | none yet | v0.7 freeze and execution produce `docs/V07_PAIRED.json` |
| Validity on real pay applications | Not established | none | A public/licensed real-form set permits evaluation and labels are available |

Every gap remains open until its trigger is satisfied. A positive-looking intermediate result does not close a row.
