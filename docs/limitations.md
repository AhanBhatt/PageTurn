# Limits and interpretation

## Compatibility

PageTurn is a single-device experiment with a fixed batch of up to eight requests. Requests may use different prompt lengths. A single owner submits work to one stream, and admission reserves the request's maximum page demand. Cancellation happens between iterations. There is no continuous batching, shared prefix cache, host offload, multi-device sharding or training path.

Only the two pinned BF16 checkpoints in the [compatibility matrix](compatibility.md) have model tests. The separate MHA fixtures exercise kernel geometry. The presence of a matching layer shape alone does not make a checkpoint compatible. The loader checks rotary positions, attention type, limits and weight assumptions. The automatic schedule for an unknown device uses its capabilities to choose conservative splits. Only [ENV-01](../README.md#benchmark-environment) has release measurements. A kernel schedule alone cannot establish compatibility with a different CUDA stack or driver.

## What the experiments establish

- **Memory.** Live cache counts valid data, scales and live metadata. An idle arena may retain every backing page. Distinguish reserved cache, attention workspace, peak PyTorch allocation and device-wide memory samples. Polling can miss short peaks and includes unrelated clients. A cache-only budget cannot guarantee admission if weights or other allocations leave insufficient space.
- **Throughput.** Equal-budget runs exercise the largest admitted batch in each arena. A higher throughput there can result from sharing weight reads across more requests. Use equal batches and identical continuations for latency comparisons.
- **Performance.** The paired protocol measures 64 positions and includes one seal per request. Timings depend on the input distribution and the device's clock and power state. Bootstrap intervals describe variation across measured rounds. They do not capture uncertainty across machines or workloads. A static CUDA Graph replays a single layer against the same cache. The full runner remains eager and performs real metadata transitions.
- **Quality.** The conditional continuation study and two RULER tasks cover Qwen only. Neither long-context execution nor close attention outputs prove general retrieval or text quality. The cross-kernel logit target is unmet, even for BF16 versus BF16, as detailed in [model validation](model_validation.md). The FP8 test uses fixed scales. Exact bytes and correct dequantization do not prevent clipping or loss of useful information.
- **Instrumentation.** Profiler captures and the interactive viewer use different workloads and timing boundaries from the benchmarks. Counter replay and cache flushing affect reported memory traffic. Read the [methodology](benchmark_method.md) before comparing a profiler interval with wall time.

## Running locally

The minimal FlashInfer installation omits unused architecture providers declared by its generic package. The [lock checker](../scripts/check_environment.py) permits only those missing-provider messages. CUDA diagnostics require a driver that supports the installed runtime. [NVIDIA counter access](https://developer.nvidia.com/ERR_NVGPUCTRPERM) is necessary for the full profiling workflow. A permission failure is recorded and prevents a fully verified reproduction.

The viewer binds to loopback. Live requests use the local GPU one at a time and can fail if the device is busy or the requested context does not fit. Replays remain available from the repository without model weights.
