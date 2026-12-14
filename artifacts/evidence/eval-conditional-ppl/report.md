# WikiText conditional continuation perplexity

Paired test windows score 256 ground-truth continuation tokens each. The 95% intervals use 10,000 paired window resamples with seed 2027. Per-window NLL differences are in paired-windows.jsonl.

| context_tokens | windows | scored_tokens_per_backend | bf16_ppl | pageturn_ppl | relative_ppl_change | paired_ci_low | paired_ci_high | pageturn_reserved_cache_bytes | pageturn_live_cache_bytes | meets_2pct_target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | 8192 | 7.92135 | 7.92043 | -0.000115143 | -0.00105793 | 0.000791796 | 536254692 | 35424408 | True |
| 8192 | 16 | 4096 | 6.67948 | 6.67143 | -0.00120589 | -0.00248048 | -2.29055e-05 | 536254692 | 127633944 | True |
| 16384 | 8 | 2048 | 8.79596 | 8.80452 | 0.000973143 | -0.000371155 | 0.00242296 | 536254692 | 250579992 | True |
