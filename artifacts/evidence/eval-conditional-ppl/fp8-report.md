# WikiText conditional continuation perplexity

Paired test windows score 256 ground-truth continuation tokens each. The 95% intervals use 10,000 paired window resamples with seed 2027. Per-window NLL differences are in fp8-paired-windows.jsonl.

| context_tokens | windows | scored_tokens_per_backend | bf16_ppl | fp8_ppl | relative_ppl_change | paired_ci_low | paired_ci_high | fp8_reserved_cache_bytes | fp8_live_cache_bytes | meets_2pct_target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | 8192 | 7.92135 | 10.3283 | 0.303855 | 0.261742 | 0.347645 | 536740004 | 33015808 | False |
| 8192 | 16 | 4096 | 6.67948 | 7.77593 | 0.164152 | 0.132962 | 0.204809 | 536740388 | 121096192 | False |
| 16384 | 8 | 2048 | 8.79596 | 11.5764 | 0.316108 | 0.227058 | 0.413989 | 536740900 | 238536704 | False |
