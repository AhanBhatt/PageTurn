"""Execute pinned paired workloads with one BF16 model on the GPU."""

from collections.abc import Callable, Sequence
from pathlib import Path

from pageturn.assets import ASSET_LOCK, MODEL_PATH, sha256

from .records import BACKENDS, append_record, resume_records

QUALITY_CACHE_BYTES = 512 * 2**20


def evaluate_pairs(
    run_dir: Path,
    inputs: dict,
    cases: Sequence[dict],
    evaluate_case: Callable,
    *,
    backends: tuple[str, ...] = BACKENDS,
) -> dict[tuple[str, str], dict]:
    import torch

    from pageturn.backends import make_backend
    from pageturn.model.loader import load_model
    from pageturn.model.qwen2_runner import Qwen2Runner

    source = Path(__file__).resolve().parents[1]
    implementation = {
        path.relative_to(source).as_posix(): sha256(path)
        for module in ("backends", "cache", "eval", "kernels", "model")
        for path in sorted((source / module).rglob("*.py"))
    }
    dispatch = Path("configs/dispatch.json")
    fingerprint = {
        **inputs,
        "asset_lock": sha256(ASSET_LOCK),
        "backends": list(backends),
        "cache_budget_bytes": QUALITY_CACHE_BYTES,
        "implementation": implementation,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "dispatch": sha256(dispatch) if dispatch.is_file() else None,
    }
    records = resume_records(run_dir, fingerprint)
    names = [case["case_id"] for case in cases]
    expected = {(backend, name) for backend in backends for name in names}
    if len(names) != len(set(names)) or not records.keys() <= expected:
        raise ValueError("paired records do not match the expected unique case IDs")
    if records.keys() == expected:
        return records

    loaded = load_model(MODEL_PATH)
    raw = run_dir / "raw.jsonl"
    for name in backends:
        pending = [case for case in cases if (name, case["case_id"]) not in records]
        if not pending:
            continue
        runner = Qwen2Runner(loaded, make_backend(name, QUALITY_CACHE_BYTES, device=loaded.device))
        print(f"{name} quality evaluation has {len(pending)} cases left", flush=True)
        for index, case in enumerate(pending, 1):
            key = name, case["case_id"]
            record = {"backend": name, "case_id": case["case_id"], **evaluate_case(runner, case)}
            append_record(raw, record)
            records[key] = record
            if index % 8 == 0 or index == len(pending):
                print(f"{name} completed {index}/{len(pending)} remaining cases", flush=True)
        del runner
        torch.cuda.empty_cache()
    return records
