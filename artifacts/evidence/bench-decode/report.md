# Integrated model decode

Runs replay identical token IDs and include FlashInfer planning, cache appends and seals. TTFT includes prefix prefill and the final prompt decode. The decode median and p95 cover later steps. Memory columns in the CSV distinguish cache reservation, live cache, attention workspace, and PyTorch peaks.

| Case | Backend | Status | TTFT (ms) | Decode median (ms) | Decode p95 (ms) | Outputs/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| b1_p512 | flashinfer-bf16 | ok | 66.96 | 19.16 | 21.06 | 51.98 |
| b1_p512 | pageturn-int8 | ok | 66.46 | 18.84 | 20.42 | 52.45 |
| b1_p2048 | flashinfer-bf16 | ok | 199.97 | 19.14 | 20.37 | 50.16 |
| b1_p2048 | pageturn-int8 | ok | 201.37 | 19.28 | 20.40 | 49.86 |
| b1_p8192 | flashinfer-bf16 | ok | 905.66 | 18.91 | 20.51 | 44.45 |
| b1_p8192 | pageturn-int8 | ok | 902.03 | 19.36 | 20.65 | 44.01 |
| b2_p512 | flashinfer-bf16 | ok | 113.23 | 18.13 | 19.74 | 108.15 |
| b2_p512 | pageturn-int8 | ok | 114.04 | 18.09 | 19.52 | 107.76 |
| b2_p2048 | flashinfer-bf16 | ok | 382.54 | 19.07 | 20.53 | 96.78 |
| b2_p2048 | pageturn-int8 | ok | 383.37 | 18.96 | 20.40 | 97.96 |
| b2_p8192 | flashinfer-bf16 | ok | 1766.18 | 19.68 | 23.74 | 74.11 |
| b2_p8192 | pageturn-int8 | ok | 1767.93 | 20.40 | 22.90 | 72.51 |
| b4_p512 | flashinfer-bf16 | ok | 213.21 | 17.72 | 19.50 | 215.16 |
| b4_p512 | pageturn-int8 | ok | 211.69 | 17.90 | 19.97 | 213.74 |
| b4_p2048 | flashinfer-bf16 | ok | 832.43 | 19.52 | 21.95 | 175.16 |
| b4_p2048 | pageturn-int8 | ok | 834.55 | 19.61 | 20.90 | 173.47 |
| b4_p8192 | flashinfer-bf16 | ok | 3580.84 | 20.21 | 23.25 | 116.30 |
| b4_p8192 | pageturn-int8 | ok | 3591.34 | 21.72 | 25.28 | 111.43 |
| b8_p512 | flashinfer-bf16 | ok | 412.80 | 18.50 | 20.00 | 397.67 |
| b8_p512 | pageturn-int8 | ok | 408.67 | 18.40 | 20.21 | 396.39 |
| b8_p2048 | flashinfer-bf16 | ok | 1531.35 | 18.81 | 21.27 | 321.95 |
| b8_p2048 | pageturn-int8 | ok | 1532.27 | 19.67 | 21.41 | 312.14 |
| b8_p8192 | flashinfer-bf16 | ok | 7163.12 | 23.14 | 27.09 | 157.37 |
| b8_p8192 | pageturn-int8 | ok | 7206.02 | 26.92 | 30.04 | 144.24 |
| b1_p16384 | flashinfer-bf16 | ok | 2115.59 | 19.02 | 21.89 | 36.22 |
| b1_p16384 | pageturn-int8 | ok | 2076.97 | 29.11 | 30.93 | 26.85 |
