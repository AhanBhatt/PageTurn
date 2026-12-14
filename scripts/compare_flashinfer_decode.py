#!/usr/bin/env python3
"""Select a FlashInfer BF16 decode mode across the frozen development shapes."""

import argparse
import json
from math import ceil, exp, log
from pathlib import Path
from statistics import median

import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper

PAGE_SIZE = 64
HEAD_DIM = 128
QUERY_HEADS = 12
KV_HEADS = 2
TENSOR_CORES = (False, True)
ROUNDS = 7
REPETITIONS = 100
WARMUP = 50


@torch.inference_mode()
def compare(output: Path) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(17)
    workspace = torch.zeros(128 * 2**20, dtype=torch.uint8, device=device)
    wrappers = [
        BatchDecodeWithPagedKVCacheWrapper(workspace, "HND", use_tensor_cores=tc) for tc in TENSOR_CORES
    ]
    cases = []
    for batch in (1, 2, 4, 8):
        for length in (512, 2048, 8192, 16384):
            pages_per_request = ceil(length / PAGE_SIZE)
            indptr = torch.arange(0, (batch + 1) * pages_per_request, pages_per_request, dtype=torch.int32)
            indices = torch.arange(batch * pages_per_request, dtype=torch.int32)
            last_page_len = torch.full((batch,), (length - 1) % PAGE_SIZE + 1, dtype=torch.int32)
            shape = (batch * pages_per_request, KV_HEADS, PAGE_SIZE, HEAD_DIM)

            def random_tensor(shape):
                return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)

            k = random_tensor(shape)
            v = random_tensor(shape)
            q = random_tensor((batch, QUERY_HEADS, HEAD_DIM))
            outputs = [torch.empty_like(q), torch.empty_like(q)]
            for index, wrapper in enumerate(wrappers):
                wrapper.plan(
                    indptr,
                    indices,
                    last_page_len,
                    QUERY_HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    PAGE_SIZE,
                    pos_encoding_mode="NONE",
                    sm_scale=HEAD_DIM**-0.5,
                    q_data_type=torch.bfloat16,
                    kv_data_type=torch.bfloat16,
                )
                for _ in range(WARMUP):
                    wrapper.run(q, (k, v), out=outputs[index])
            torch.testing.assert_close(outputs[0], outputs[1], rtol=2e-2, atol=2e-3)
            timings = [[], []]
            for iteration in range(ROUNDS):
                for index in range(2) if iteration % 2 == 0 else reversed(range(2)):
                    start = torch.cuda.Event(enable_timing=True)
                    stop = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(REPETITIONS):
                        wrappers[index].run(q, (k, v), out=outputs[index])
                    stop.record()
                    stop.synchronize()
                    timings[index].append(1000 * start.elapsed_time(stop) / REPETITIONS)
            cases.append(
                {
                    "batch": batch,
                    "context": length,
                    "cuda_core_round_us": timings[0],
                    "tensor_core_round_us": timings[1],
                    "cuda_core_median_us": median(timings[0]),
                    "tensor_core_median_us": median(timings[1]),
                    "cuda_core_backend": wrappers[0].resolved_backend,
                    "tensor_core_backend": wrappers[1].resolved_backend,
                }
            )
    tensor_speedup_geomean = exp(
        sum(log(row["cuda_core_median_us"] / row["tensor_core_median_us"]) for row in cases) / len(cases)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(device),
                "seed": 17,
                "warmups": WARMUP,
                "rounds": ROUNDS,
                "repetitions": REPETITIONS,
                "method": "alternating eager CUDA event timing, one preplanned layer, hot cache",
                "workspace_bytes": workspace.nbytes
                + sum(wrapper._int_workspace_buffer.nbytes for wrapper in wrappers),
                "tensor_speedup_geomean": tensor_speedup_geomean,
                "selected_tensor_cores": tensor_speedup_geomean >= 1,
                "cases": cases,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Tensor-core speedup geometric mean: {tensor_speedup_geomean:.4f}; results in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/environment/flashinfer-bf16-modes.json")
    )
    compare(parser.parse_args().output)


if __name__ == "__main__":
    main()
