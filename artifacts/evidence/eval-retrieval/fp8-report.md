# RULER retrieval subset with Qwen chat formatting

Paired test examples use the pinned NIAH case-insensitive substring metric. The 95% intervals use 10,000 paired example resamples with seed 2027. Cells below the 70% BF16 floor have limited value for quality-preservation claims.

| task | budget | examples | min_prompt_tokens | max_prompt_tokens | bf16_accuracy | fp8_accuracy | accuracy_change | both_correct | both_wrong | bf16_only | fp8_only | paired_ci_low | paired_ci_high | fp8_max_reserved_cache_bytes | fp8_max_live_cache_bytes | baseline_meets_70pct_floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| niah_single_1 | 2048 | 64 | 1843 | 1851 | 1 | 1 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 536739976 | 26535936 | True |
| niah_single_1 | 8192 | 64 | 7411 | 8013 | 1 | 1 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 536740364 | 114874368 | True |
| niah_single_1 | 16384 | 64 | 16195 | 16203 | 1 | 1 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 536740876 | 232286208 | True |
| niah_multikey_2 | 2048 | 64 | 1742 | 1870 | 1 | 0.984375 | -0.015625 | 63 | 0 | 1 | 0 | -0.046875 | 0 | 536739980 | 26808320 | True |
| niah_multikey_2 | 8192 | 64 | 7924 | 8010 | 0.953125 | 0.96875 | 0.015625 | 61 | 2 | 0 | 1 | 0 | 0.046875 | 536740364 | 114831360 | True |
| niah_multikey_2 | 16384 | 64 | 15615 | 16206 | 0.921875 | 0.828125 | -0.09375 | 52 | 4 | 7 | 1 | -0.171875 | -0.015625 | 536740876 | 232329216 | True |
