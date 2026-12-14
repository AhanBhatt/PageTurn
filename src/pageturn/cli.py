"""PageTurn command-line tools. Run from the repository root."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import median

from pageturn.assets import MODEL_PATHS, download_assets, write_json
from pageturn.runs import record, run_directory, write_summary


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="pageturn", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    assets = commands.add_parser("assets")
    assets.add_argument("action", choices=["download"])
    assets.add_argument("--model-only", action="store_true")
    doctor = commands.add_parser("doctor")
    doctor.add_argument("--kernels-only", action="store_true")
    tests = commands.add_parser("test")
    tests.add_argument("--suite", required=True, choices=["cpu", "gpu"])
    gen = commands.add_parser("generate")
    for item in (assets, gen):
        item.add_argument("--model", choices=tuple(MODEL_PATHS), default="qwen")
    gen.add_argument(
        "--backend",
        default="pageturn-int8",
        choices=[
            "pageturn-int8",
            "pageturn-reference",
            "flashinfer-bf16",
            "flashinfer-fp8",
            "hf-reference",
        ],
    )
    gen.add_argument("--prompt", required=True, action="append", help="Repeat for up to eight prompts")
    gen.add_argument("--max-new-tokens", type=int, default=128)
    gen.add_argument("--cache-budget-mib", type=int, default=1024)
    data = commands.add_parser("data")
    data.add_argument("action", choices=["prepare"])
    data.add_argument("--suite", required=True, choices=["development", "release"])
    tune = commands.add_parser("tune")
    tune.add_argument("--config", default="configs/tune.yaml")
    tune.add_argument("--quick", action="store_true")
    bench = commands.add_parser("bench").add_subparsers(dest="action", required=True)
    kernels = bench.add_parser("kernels")
    kernels.add_argument("--quick", action="store_true")
    decode = bench.add_parser("decode")
    for item in (kernels, decode):
        item.add_argument("--config", default="configs/release.yaml")
    capacity = bench.add_parser("capacity")
    capacity.add_argument("--cache-budget-mib", default=512, type=int)
    quality = commands.add_parser("eval")
    quality.add_argument("action", choices=["conditional-ppl", "retrieval"])
    quality.add_argument("--split", choices=["validation", "test"], required=True)
    quality.add_argument("--include-fp8", action="store_true")
    report = commands.add_parser("report", help="Build a Markdown technical report from completed runs")
    report.add_argument("--results", default="artifacts/results")
    report.add_argument("--output", default="docs/technical_report.md")
    demo = commands.add_parser("demo")
    demo.add_argument("--port", type=int, default=8000)
    for item in (quality, kernels, decode, capacity, tune):
        item.add_argument("--run-dir", type=Path, help="Resume an interrupted run on the same revision")
    return root


def _generate(args, path: Path, manifest: dict) -> None:
    from pageturn.backends import make_backend
    from pageturn.model.generation import generate
    from pageturn.model.loader import load_model
    from pageturn.model.runner import DecoderRunner

    loaded = load_model(model=args.model)
    prompts = [loaded.encode_prompt(p) for p in args.prompt]
    if args.backend == "hf-reference":
        import torch

        if len(prompts) != 1 or len(prompts[0]) + args.max_new_tokens > 1024:
            raise ValueError(
                "The original HF diagnostic requires a single short prompt and <=1024 total tokens"
            )
        x = torch.tensor(prompts, device=loaded.device)
        with torch.inference_mode():
            output = loaded.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        ids = output[0, x.size(1) :].tolist()
        text = loaded.tokenizer.decode(ids, skip_special_tokens=True)
        record(path / "raw.jsonl", {"backend": args.backend, "tokens": ids, "text": text})
        print(text)
        return
    backend = make_backend(
        args.backend, args.cache_budget_mib * 2**20, device=loaded.device, geometry=loaded.geometry
    )
    events = []
    result = generate(DecoderRunner(loaded, backend), prompts, args.max_new_tokens, on_event=events.append)
    with (path / "raw.jsonl").open("w") as f:
        for event in events:
            print(json.dumps({"run_id": path.name, "config_hash": manifest["config_hash"], **event}), file=f)
    write_json(path / "generation.json", {
        "model": args.model, "geometry": asdict(loaded.geometry), "prompts": prompts,
        "backend": args.backend, **asdict(result),
    })
    summary = {
        "model": args.model,
        "backend": args.backend,
        "batch": len(prompts),
        "input_tokens": sum(map(len, prompts)),
        "output_tokens": sum(map(len, result.token_ids)),
        "ttft_ms": result.ttft_ms,
        "median_step_ms": median(result.decode_step_ms) if result.decode_step_ms else None,
        "decode_seals": sum(result.decode_seal_counts),
        "elapsed_ms": result.elapsed_ms,
        "final_live_bytes": result.final_cache_stats["live_cache_bytes"],
    }
    write_summary(path / "summary.csv", summary)
    (path / "report.md").write_text(
        f"# {args.backend} generation\n\n"
        + "\n\n".join(result.texts)
        + "\n\nOne interactive run including first-use overhead. See [events](raw.jsonl).\n"
    )
    print(*result.texts, sep="\n\n")
    print(json.dumps(summary, indent=2))


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    cmd = args.command
    action = getattr(args, "action", None)
    category = f"{cmd}-{action}" if action else cmd
    params = {k: v for k, v in vars(args).items() if k != "run_dir"}
    with run_directory(category, params, getattr(args, "run_dir", None)) as (path, manifest):
        if cmd == "assets":
            record(path / "raw.jsonl", download_assets(model_only=args.model_only, model=args.model))
        elif cmd == "doctor":
            from pageturn.doctor import doctor

            report = doctor(kernels_only=args.kernels_only)
            record(path / "raw.jsonl", report)
            print(json.dumps({k: v for k, v in report.items() if k != "packages"}, indent=2))
        elif cmd == "test":
            if args.suite == "gpu":
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("GPU suite requires a visible CUDA device")
            command = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-s",
                f"tests/{args.suite}",
                f"--junit-xml={path}/pytest.xml",
                f"--basetemp={path}/pytest-work",
            ]
            with (
                (path / "pytest.log").open("w") as log,
                subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                ) as process,
            ):
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                status = process.wait()
            record(path / "raw.jsonl", {"command": command, "exit_code": status})
            if status:
                raise subprocess.CalledProcessError(status, command)
        elif cmd == "report":
            from pageturn.report import build_report

            build_report(Path(args.results), path, Path(args.output))
        elif cmd == "demo":
            import uvicorn

            from pageturn.demo.server import create_app

            print(f"Trace viewer http://127.0.0.1:{args.port}", flush=True)
            uvicorn.run(create_app(), host="127.0.0.1", port=args.port, workers=1)
        elif cmd == "generate":
            _generate(args, path, manifest)
        elif cmd == "data":
            from pageturn.eval.data import prepare

            prepare(args.suite, path)
        elif cmd == "tune" or action == "kernels":
            from pageturn.bench.kernels import run_kernel_suite

            run_kernel_suite(Path(args.config), path, tune=cmd == "tune", quick=args.quick)
        elif action == "decode":
            from pageturn.bench.decode import bench_decode

            bench_decode(args.config, path)
        elif action == "capacity":
            from pageturn.bench.memory import bench_capacity

            bench_capacity(args.cache_budget_mib, path)
        elif action == "conditional-ppl":
            from pageturn.eval.conditional_ppl import evaluate_conditional_ppl

            evaluate_conditional_ppl(args.split, path, include_fp8=args.include_fp8)
        elif action == "retrieval":
            from pageturn.eval.retrieval import evaluate_retrieval

            evaluate_retrieval(args.split, path, include_fp8=args.include_fp8)
    return 0
