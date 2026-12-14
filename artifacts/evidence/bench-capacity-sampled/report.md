# Equal-cache-budget admission

Requests have 8,192 prompt tokens and reserve 256 continuation tokens. The cache budget includes unused page storage, cache metadata, and allocated PageTurn tails. FlashInfer attention workspace is accounted separately. Both timed workloads replay the saved tokens from the same trace in admission order.

| Backend | Status | Requests | Reserved cache (MiB) | Live cache (MiB) | Decode p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| flashinfer-bf16 | ok | 2 | 511.00 | 461.95 | 23.642432599990567 |
| pageturn-int8 | ok | 4 | 511.41 | 486.88 | 28.75305590041534 |
