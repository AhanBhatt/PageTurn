"""Fixed-batch greedy and teacher-forced decoding on the same runner."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter

import torch

from pageturn.model.runner import DecoderRunner


@dataclass(frozen=True)
class GenerationResult:
    token_ids: list[list[int]]
    texts: list[str]
    first_step_cache: dict
    last_in_use_cache_stats: dict
    final_cache_stats: dict
    ttft_ms: float
    decode_step_ms: list[float]
    elapsed_ms: float
    peak_torch_allocated_bytes: int
    peak_torch_reserved_bytes: int
    decode_seal_counts: list[int]
    decode_algorithms: list[str]
    decode_planning_ms: list[float]
    dispatch_fallback_steps: list[int]
    cancelled: bool


@torch.inference_mode()
def generate(
    runner: DecoderRunner,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    *,
    stop_at_eos: bool = True,
    continuations: Sequence[Sequence[int]] | None = None,
    on_event: Callable[[dict], None] | None = None,
    check_finite: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> GenerationResult:
    """Reserve all requests, prefill each prefix, and replay each final prompt token.

    When supplied, the continuation IDs determine which tokens are fed into
    subsequent iterations. The result always contains the model's predictions.
    """
    if not 1 <= len(prompts) <= 8:
        raise ValueError("The fixed batch must contain between one and eight requests")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if continuations is not None and (
        stop_at_eos
        or len(continuations) != len(prompts)
        or any(len(tokens) != max_new_tokens for tokens in continuations)
    ):
        raise ValueError("Teacher forcing requires a full continuation per prompt and stop_at_eos=False")
    vocab_size = runner.loaded.model.config.vocab_size
    max_length = runner.loaded.geometry.max_length
    for prompt in prompts:
        if not 1 <= len(prompt) <= max_length - max_new_tokens:
            raise ValueError(f"Prompt and output must fit the {max_length}-token model limit")
    for row in (*prompts, *(continuations or ())):
        if any(token < 0 or token >= vocab_size for token in row):
            raise ValueError("Token outside the model vocabulary")
    backend = runner.backend
    device = runner.loaded.device
    eos = runner.loaded.eos_token_ids if stop_at_eos else ()
    admitted: set[int] = set()
    active = list(range(len(prompts)))
    output = [[] for _ in prompts]
    step_ms = []
    step_seals = []
    algorithms = set()
    planning_times = []
    fallback_steps = []
    cancellation_seen = False

    def emit(event_type: str, request: int, step: int, *, stats: dict | None = None, **fields):
        if on_event is None:
            return
        if stats is None:
            stats = backend.request_stats(request, include_page_ids=True)
        memory = backend.memory_stats()
        on_event(
            {
                "event_type": event_type,
                "request_id": request,
                "step": step,
                "monotonic_timestamp": perf_counter(),
                "backend": backend.name,
                "step_latency_ms": None,
                "logical_page": None,
                "physical_page": None,
                "committed_length": stats["sequence_length"],
                "live_cache_bytes": memory["live_cache_bytes"],
                "reserved_cache_bytes": memory["reserved_cache_bytes"],
                **stats,
                **fields,
            }
        )

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    try:
        for request, prompt in enumerate(prompts):
            backend.reserve(request, len(prompt), max_new_tokens)
            admitted.add(request)
            emit("request_admitted", request, -1)
        for request, prompt in enumerate(prompts):
            runner.prefill(request, prompt[:-1])
            emit("prefill_complete", request, -1)
        first_step_cache = {
            "before_decode": [backend.request_stats(request) for request in active],
        }
        sealed_counts = [stats["sealed_page_count"] for stats in first_step_cache["before_decode"]]

        # These final prompt tokens predict the first uncached continuation IDs.
        tokens = [prompt[-1] for prompt in prompts]
        for step_index in range(max_new_tokens):
            step_start = perf_counter()
            logits = runner.decode(active, tokens)
            if check_finite and not torch.isfinite(logits).all().item():
                raise RuntimeError(f"Nonfinite logits at decode step {step_index}")
            sampled = logits.argmax(dim=-1).tolist()
            del logits
            step_end = perf_counter()
            duration_ms = (step_end - step_start) * 1000
            stats = [
                backend.request_stats(request, include_page_ids=on_event is not None) for request in active
            ]
            algorithm, fallback = backend.dispatch_stats()
            algorithms.add(algorithm)
            planning_times.append(backend.planning_ms())
            if fallback:
                fallback_steps.append(step_index)
            if step_index == 0:
                ttft_ms = (step_end - start) * 1000
                first_step_cache["after_decode"] = stats
                first_step_cache["memory"] = backend.memory_stats()
            else:
                step_ms.append(duration_ms)
            step_seals.append(
                sum(
                    info["sealed_page_count"] - previous
                    for info, previous in zip(stats, sealed_counts, strict=True)
                )
            )

            reached_limit = step_index + 1 == max_new_tokens
            all_ended = all(token in eos for token in sampled)
            cancellation_seen = bool(not reached_limit and not all_ended and cancelled and cancelled())
            if reached_limit or all_ended or cancellation_seen:
                last_in_use_cache_stats = backend.memory_stats()
            next_active = []
            tokens = []
            next_sealed_counts = []
            for request, token, info, previous in zip(active, sampled, stats, sealed_counts, strict=True):
                output[request].append(token)
                emit(
                    "token_step",
                    request,
                    step_index,
                    stats=info,
                    step_latency_ms=duration_ms,
                    sampled_token_id=token,
                )
                count = info["sealed_page_count"]
                if on_event is not None and count > previous:
                    emit(
                        "page_sealed",
                        request,
                        step_index,
                        stats=info,
                        step_latency_ms=duration_ms,
                        logical_page=count - 1,
                        physical_page=info["physical_page_ids"][-1],
                    )
                completed = token in eos or reached_limit
                if completed or cancellation_seen:
                    event = "request_completed" if completed else "request_cancelled"
                    emit(event, request, step_index, stats=info)
                    backend.release(request)
                    admitted.remove(request)
                    emit(
                        "pages_released",
                        request,
                        step_index,
                        stats={
                            "sequence_length": 0,
                            "sealed_page_count": 0,
                            "tail_length": 0,
                            "physical_page_ids": [],
                            "reserved_page_count": 0,
                        },
                    )
                else:
                    next_active.append(request)
                    next_sealed_counts.append(count)
                    tokens.append(continuations[request][step_index] if continuations is not None else token)
            if not next_active:
                break
            active = next_active
            sealed_counts = next_sealed_counts
    finally:
        for request in admitted:
            backend.release(request)
    elapsed_ms = (perf_counter() - start) * 1000
    return GenerationResult(
        token_ids=output,
        texts=runner.loaded.tokenizer.batch_decode(output, skip_special_tokens=True),
        first_step_cache=first_step_cache,
        last_in_use_cache_stats=last_in_use_cache_stats,
        final_cache_stats=backend.memory_stats(),
        ttft_ms=ttft_ms,
        decode_step_ms=step_ms,
        elapsed_ms=elapsed_ms,
        peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device),
        decode_seal_counts=step_seals,
        decode_algorithms=sorted(algorithms),
        decode_planning_ms=planning_times,
        dispatch_fallback_steps=fallback_steps,
        cancelled=cancellation_seen,
    )
