# RULER retrieval subset with Qwen chat formatting

Paired test examples use the pinned NIAH case-insensitive substring metric. The 95% intervals use 10,000 paired example resamples with seed 2027. Cells below the 70% BF16 floor have limited value for quality-preservation claims.

| task | budget | examples | min_prompt_tokens | max_prompt_tokens | bf16_accuracy | pageturn_accuracy | accuracy_change | both_correct | both_wrong | bf16_only | pageturn_only | paired_ci_low | paired_ci_high | pageturn_max_reserved_cache_bytes | pageturn_max_live_cache_bytes | baseline_meets_70pct_floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| niah_single_1 | 2048 | 64 | 1843 | 1851 | 1 | 1 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 536254692 | 28586108 | True |
| niah_single_1 | 8192 | 64 | 7411 | 8013 | 1 | 1 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 536254692 | 120437248 | True |
| niah_single_1 | 16384 | 64 | 16195 | 16203 | 1 | 1 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 536254692 | 243325952 | True |
| niah_multikey_2 | 2048 | 64 | 1742 | 1870 | 1 | 1 | 0 | 64 | 0 | 0 | 0 | 0 | 0 | 536254692 | 28700796 | True |
| niah_multikey_2 | 8192 | 64 | 7924 | 8010 | 0.953125 | 0.953125 | 0 | 61 | 3 | 0 | 0 | 0 | 0 | 536254692 | 120910332 | True |
| niah_multikey_2 | 16384 | 64 | 15615 | 16206 | 0.921875 | 0.921875 | 0 | 59 | 5 | 0 | 0 | 0 | 0 | 536254692 | 243799036 | True |
