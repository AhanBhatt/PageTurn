"""Loopback-only trace viewer with one owner for all interactive CUDA work."""

import csv
import json
import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pageturn.demo.trace import trace_file
from pageturn.runs import RESULTS, run_directory

STATIC = Path(__file__).with_name("static")
PRESETS = ("page_boundary", "long_context")
CATEGORIES = ("bench-capacity", "bench-decode", "eval-conditional-ppl", "eval-retrieval")
MATRIX = Path("artifacts/v1.1/summary.json")
ARCHIVE = MATRIX.parent / "results"
HISTORY = Path("artifacts/evidence")


def published_cases(path: Path = MATRIX) -> list:
    if not path.is_file():
        return []
    try:
        matrix = json.loads(path.read_text())
        cases = matrix.get("cases") if isinstance(matrix, dict) else matrix
        return cases if isinstance(cases, list) else []
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("Cannot load v1.1 results: %s", exc)
        return []


def latest_summary(category: str, root: Path | None = RESULTS, *, archive: Path = HISTORY) -> dict | None:
    candidates = list((root / category).glob("*/run.json")) if root else []
    bundled = archive / category / "run.json"
    if bundled.exists():
        candidates.append(bundled)
    options = []
    for file in candidates:
        try:
            manifest = json.loads(file.read_text())
        except (OSError, ValueError):
            # In-progress run manifests may still be flushing to disk.
            continue
        if manifest.get("status") != "completed":
            continue
        config = manifest["configuration"]
        if category == "bench-capacity" and config.get("cache_budget_mib") != 512:
            continue
        if category == "bench-decode" and config.get("config") != "configs/release.yaml":
            continue
        if category.startswith("eval-") and config.get("split") != "test":
            continue
        summary = file.with_name("summary.csv")
        if summary.is_file():
            extra = summary.with_name("fp8-summary.csv")
            fp8 = None
            if category.startswith("eval-") and extra.is_file() and config.get("include_fp8"):
                with extra.open(newline="") as stream:
                    fp8 = list(csv.DictReader(stream))
            with summary.open(newline="") as f:
                options.append(
                    {
                        "revision": manifest["git_sha"],
                        "source": ("v1.0" if archive == HISTORY else "v1.1") if file == bundled else "local",
                        "timestamp": manifest["timestamp"],
                        "rows": list(csv.DictReader(f)),
                        "fp8": fp8,
                    }
                )
    return max(options, key=lambda r: r["timestamp"], default=None)


class Request(BaseModel):
    model: Literal["qwen", "smollm2"] = "qwen"
    backend: Literal["pageturn-int8", "flashinfer-bf16"]
    prompt: str = Field(min_length=1, max_length=8192)
    max_new_tokens: int = Field(ge=1, le=512, default=128)


@dataclass
class Job:
    args: Request
    identifier: str = field(default_factory=lambda: uuid4().hex)
    events: list[dict] = field(default_factory=list)
    status: str = "loading"
    error: str | None = None
    ttft_ms: float | None = None
    median_step_ms: float | None = None
    stop: threading.Event = field(default_factory=threading.Event)

    def view(self, offset: int) -> dict:
        return {
            "id": self.identifier,
            "status": self.status,
            "events": self.events[offset:],
            "error": self.error,
            "ttft_ms": self.ttft_ms,
            "median_step_ms": self.median_step_ms,
        }


class Worker:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pageturn")
        self.jobs = deque(maxlen=8)
        self.loaded = None
        self.model = None

    def submit(self, args: Request) -> Job:
        if self.jobs and self.jobs[-1].status in ("loading", "running"):
            raise HTTPException(409, "The GPU is busy. Stop the current run or wait for it to finish.")
        if not args.prompt.strip():
            raise HTTPException(422, "Enter a prompt.")
        job = Job(args)
        self.jobs.append(job)
        self.executor.submit(self._run, job)
        return job

    def get(self, identifier: str) -> Job:
        for job in self.jobs:
            if job.identifier == identifier:
                return job
        raise HTTPException(404, "Unknown or expired run")

    def _run(self, job: Job):
        try:
            from pageturn.backends import make_backend
            from pageturn.model.generation import generate
            from pageturn.model.loader import load_model
            from pageturn.model.runner import DecoderRunner

            with run_directory("interactive", job.args.model_dump()) as (path, manifest):
                if self.model != job.args.model:
                    # Never hold both checkpoints while changing adapters.
                    self.loaded = self.model = None
                    self.loaded = load_model(model=job.args.model)
                    self.model = job.args.model
                loaded = self.loaded
                tokens = loaded.encode_prompt(job.args.prompt)
                backend = make_backend(
                    job.args.backend,
                    cache_budget_bytes=512 * 2**20,
                    device=loaded.device,
                    geometry=loaded.geometry,
                )
                runner = DecoderRunner(loaded, backend)
                output = []
                job.status = "running"

                def push(event):
                    if event["event_type"] == "token_step":
                        output.append(event["sampled_token_id"])
                        event["output"] = loaded.tokenizer.decode(output, skip_special_tokens=True)
                    job.events.append(
                        {"run_id": job.identifier, "config_hash": manifest["config_hash"], **event}
                    )

                try:
                    result = generate(
                        runner,
                        [tokens],
                        job.args.max_new_tokens,
                        on_event=push,
                        cancelled=job.stop.is_set,
                        check_finite=True,
                    )
                    job.ttft_ms = result.ttft_ms
                    job.median_step_ms = median(result.decode_step_ms) if result.decode_step_ms else None
                    status = "cancelled" if result.cancelled else "completed"
                finally:
                    with (path / "raw.jsonl").open("w") as f:
                        for event in job.events:
                            print(json.dumps(event), file=f)
            job.status = status
        except Exception as exc:
            logging.getLogger(__name__).exception("Interactive generation failed")
            job.error = str(exc)
            job.status = "failed"

    def shutdown(self):
        for job in self.jobs:
            job.stop.set()
        self.executor.shutdown(wait=True)


def create_app() -> FastAPI:
    worker = Worker()

    @asynccontextmanager
    async def lifespan(_):
        try:
            yield
        finally:
            worker.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.get("/api/catalog")
    async def catalog():
        return {
            "presets": [p for p in PRESETS if trace_file(p).is_file()],
            "environment": "ENV-01",
            "cases": published_cases(),
            "evidence": {key: latest_summary(key, None) for key in CATEGORIES},
            "release": {key: latest_summary(key, None, archive=ARCHIVE) for key in CATEGORIES},
        }

    @app.get("/api/trace/{name}")
    async def trace(name: str):
        if name not in PRESETS:
            raise HTTPException(404)
        file = trace_file(name)
        if not file.is_file():
            raise HTTPException(404, "Record the paired traces with python -m pageturn.demo.trace")
        return json.loads(file.read_text())

    @app.post("/api/jobs", status_code=202)
    async def start(args: Request):
        return {"id": worker.submit(args).identifier}

    @app.get("/api/jobs/{identifier}")
    async def poll(identifier: str, offset: int = 0):
        return worker.get(identifier).view(max(0, offset))

    @app.delete("/api/jobs/{identifier}")
    async def cancel(identifier: str):
        worker.get(identifier).stop.set()
        return {"id": identifier}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="viewer")
    return app
