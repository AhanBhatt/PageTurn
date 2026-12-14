# Sampled 512 MiB capacity repeat

Both backends used the fixed 8,192-token prompts and 256-token continuations. FlashInfer BF16 admitted two requests and PageTurn admitted four. The device samples include all resident allocations, including unrelated processes. The per-backend rows use only samples taken during each measured generation call.

| Backend | Requests | Live KV MiB | Reserved KV MiB | Peak PyTorch allocation MiB | Median step ms | Outputs/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FlashInfer BF16 | 2 | 461.95 | 511.00 | 3,758.53 | 19.16 | 72.98 |
| PageTurn INT8 | 4 | 486.88 | 511.41 | 3,623.77 | 24.21 | 98.78 |

## Device-wide telemetry

Periodic NVIDIA samples include the desktop and other processes. Maxima are the largest samples observed during the command. Brief peaks between samples can be missed. The median clock includes setup and idle periods.

| Run | Samples | Max used MiB | Max W | Max °C | Median SM MHz |
| --- | --- | --- | --- | --- | --- |
| bench-capacity | 64 | 4,908.0 | 75.4 | 76.0 | 1,826.0 |
| bench-capacity / flashinfer-bf16 | 7 | 4,908.0 | 65.1 | 70.0 | 2,610.0 |
| bench-capacity / pageturn-int8 | 11 | 4,787.0 | 71.2 | 76.0 | 2,490.0 |

[Run manifest](run.json) · [Measurements](raw.jsonl) · [Device samples](device-telemetry.jsonl)
