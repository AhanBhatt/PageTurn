"""Hardware, numerical and model smoke tests for the locked environment."""

import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

from pageturn.assets import MODEL_PATH, read_lock, verify_hashes, write_json

ENVIRONMENT = Path("artifacts/results/environment")


@triton.jit
def _double(src, dst, n: tl.constexpr):
    idx = tl.program_id(0) * 128 + tl.arange(0, 128)
    tl.store(dst + idx, 2 * tl.load(src + idx, idx < n, other=0), idx < n)


def _command(*argv: str) -> str:
    return subprocess.check_output(argv, text=True).strip()


def _compare(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a = actual.float().cpu()
    b = expected.float().cpu()
    torch.testing.assert_close(a, b, rtol=2e-2, atol=5e-3)
    return {
        "max_abs": (a - b).abs().max().item(),
        "relative_l2": ((a - b).norm() / b.norm()).item(),
    }


def _check_attention(report: dict) -> None:
    import flashinfer

    from pageturn.backends.base import causal_prefill

    # FP32 on CPU avoids reduced-precision matmul or reuse of either paged path.
    q = torch.randn(73, 12, 128).bfloat16()
    k, v = torch.randn(2, 73, 2, 128).bfloat16().unbind()

    def reference(keys, values):
        keys = keys.float().repeat_interleave(6, dim=1)
        values = values.float().repeat_interleave(6, dim=1)
        scores = torch.einsum("ihd,jhd->hij", q.float(), keys) / 128**0.5
        mask = torch.ones(73, 73, dtype=torch.bool).triu(1)
        p = scores.masked_fill(mask, -torch.inf).softmax(-1)
        return torch.einsum("hij,jhd->ihd", p, values)

    expected = reference(k, v)
    out = causal_prefill(q.cuda(), k.cuda(), v.cuda())
    report["bf16_prefill"] = _compare(out, expected)
    workspace = torch.empty(128 * 2**20, device="cuda", dtype=torch.uint8)
    for use_tc, dtype in [(False, torch.bfloat16), (True, torch.bfloat16), (True, torch.float8_e4m3fn)]:
        label = f"{dtype}_decode_tc_{use_tc}"
        print(f"Testing FlashInfer {label}", flush=True)
        try:
            wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                workspace, kv_layout="HND", use_tensor_cores=use_tc, backend="fa2"
            )

            def page(t, dtype=dtype):
                x = torch.nn.functional.pad(t, (0, 0, 0, 0, 0, 55))
                return (
                    x.view(2, 64, 2, 128).flip(0).transpose(1, 2).contiguous().to(device="cuda", dtype=dtype)
                )

            def indices(items):
                return torch.tensor(items, device="cuda", dtype=torch.int32)

            wrapper.plan(
                indices([0, 2]),
                indices([1, 0]),
                indices([9]),
                12,
                2,
                128,
                64,
                pos_encoding_mode="NONE",
                sm_scale=128**-0.5,
                q_data_type=torch.bfloat16,
                kv_data_type=dtype,
            )
            out = wrapper.run(q[-1:].cuda(), (page(k), page(v)))
            target = reference(k.to(dtype), v.to(dtype))[-1:]
            report[label] = {"status": "pass", "backend": "fa2", **_compare(out, target)}
        except Exception as exc:
            if dtype == torch.bfloat16:
                raise
            report[label] = {"status": "optional_failed", "error": str(exc)[-1500:]}


@torch.inference_mode()
def doctor(*, kernels_only: bool = False) -> dict:
    ENVIRONMENT.mkdir(exist_ok=True, parents=True)
    report = {
        "status": "failed",
        "kernels_only": kernels_only,
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "kernel": platform.release(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "triton": triton.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "flashinfer": importlib.metadata.version("flashinfer-python"),
    }
    try:
        report["packages"] = _command(
            sys.executable, "-m", "pip", "freeze", "--exclude-editable"
        ).splitlines()
        report["driver"] = _command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
        report["nvcc"] = _command("nvcc", "--version").splitlines()[-2]
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        report.update(
            gpu=props.name,
            sm=f"{props.major}{props.minor}",
            total_bytes=total,
            free_bytes=free,
            l2_bytes=getattr(props, "L2_cache_size", None),
        )
        if props.major < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("The mixed cache requires native CUDA BF16 support")
        from pageturn.geometry import QWEN, SMOLLM2
        from pageturn.kernels.dispatch import DecodeDispatch, profile_key

        report["profile_key"] = profile_key(torch.device("cuda"))
        for name, g in (("qwen", QWEN), ("smollm2", SMOLLM2)):
            dispatch = DecodeDispatch(
                torch.device("cuda"), query_heads=g.num_query_heads, kv_heads=g.num_kv_heads,
                head_dim=g.head_dim, max_length=g.max_length,
            )
            choice, fallback = dispatch.pick(1, g.max_length)
            report[f"{name}_limit_schedule"] = {**choice._asdict(), "generated": fallback}
        torch.manual_seed(17)
        a, b = torch.randn(2, 64, 64).bfloat16().unbind()
        report["bf16_matmul"] = _compare(a.cuda() @ b.cuda(), (a.float() @ b.float()).bfloat16())
        x = torch.arange(513, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        _double[(triton.cdiv(x.numel(), 128),)](x, y, x.numel())
        torch.testing.assert_close(y, 2 * x, rtol=0, atol=0)
        report["triton_double"] = "pass"
        _check_attention(report)
        if not kernels_only:
            from pageturn.model.loader import load_model

            verify_hashes(MODEL_PATH, read_lock()["model_sha256"])
            loaded = load_model(MODEL_PATH)
            prompt = loaded.encode_prompt("What is two plus two? Answer in one word.")
            ids = torch.tensor([prompt], device=loaded.device)
            output = loaded.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=8,
            )
            generated = output[0, len(prompt) :].tolist()
            if not generated:
                raise RuntimeError("Qwen did not generate any tokens")
            report["hf_generation"] = {
                "token_ids": generated,
                "text": loaded.tokenizer.decode(generated),
                "device": str(loaded.device),
                "dtype": str(loaded.model.dtype),
            }
        torch.cuda.synchronize()
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["status"] = "pass"
        return report
    except Exception as exc:
        report["error"] = str(exc)[-1500:]
        raise
    finally:
        write_json(ENVIRONMENT / ("kernels.json" if kernels_only else "doctor.json"), report)
