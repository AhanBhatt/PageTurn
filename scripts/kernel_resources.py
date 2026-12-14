#!/usr/bin/env python3
"""Inspect the actual loaded Triton binaries on the four profiling fixtures.

This does not sample hardware counters. CUDA's occupancy query gives an
upper bound from launch resource requirements. The Triton 3.6 loader
reports four-byte words of local storage as n_spills. Neither a local
allocation nor a static instruction count measures executed spill traffic.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from cuda.bindings import driver as cuda
from triton.runtime.jit import JITFunction

from pageturn.assets import sha256, write_json
from pageturn.bench.kernel_fixture import KernelFixture
from pageturn.bench.profile import PROFILES
from pageturn.kernels.dispatch import DecodeDispatch, hardware_fingerprint


def driver_query(query, *args):
    status, value = query(*args)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{query.__name__} returned {status}")
    return value


def resource_info(kernel, grid, properties):
    threads = kernel.metadata.num_warps * properties.warp_size
    shared = kernel.metadata.shared
    function = cuda.CUfunction(kernel.function)
    blocks = driver_query(cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor, function, threads, shared)
    local = driver_query(
        cuda.cuFuncGetAttribute, cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function
    )
    image = kernel.asm["cubin"]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "kernel.cubin"
        path.write_bytes(image)
        usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(path)], text=True)
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", str(path)], text=True)
    return {
        "kernel": kernel.name,
        "cubin_resource_usage": usage.strip(),
        "cubin_sha256": hashlib.sha256(image).hexdigest(),
        "grid": list(grid),
        "blocks": math.prod(grid),
        "threads_per_block": threads,
        "registers_per_thread": kernel.n_regs,
        "dynamic_shared_bytes_per_block": shared,
        "local_bytes_per_thread": local,
        "triton_local_words": kernel.n_spills,
        "local_load_instructions_static": len(re.findall(r"\bLDL(?:\.|\s)", sass)),
        "local_store_instructions_static": len(re.findall(r"\bSTL(?:\.|\s)", sass)),
        "max_resident_blocks_per_sm": blocks,
        "theoretical_occupancy": blocks * threads / properties.max_threads_per_multi_processor,
    }


@torch.inference_mode()
def inspect():
    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    dispatch = DecodeDispatch(device)
    original = JITFunction.run
    evidence = {
        "hardware": hardware_fingerprint(device),
        "streaming_multiprocessors": properties.multi_processor_count,
        "maximum_threads_per_sm": properties.max_threads_per_multi_processor,
        "dispatch_sha256": sha256(Path("configs/dispatch_v11.json")),
        "method": "CUDA driver occupancy upper bound and static cubin resources, no counter access",
        "cases": {},
    }
    for name, (batch, length) in PROFILES.items():
        fixture = KernelFixture((length,) * batch, 17, "random", 0, device, tune=True)
        choice, fallback = dispatch.pick(batch, length)
        fused = dispatch.fuse_append(batch, length)
        launches = []

        def observe(fn, *args, observed=launches, **kwargs):
            compiled = original(fn, *args, **kwargs)
            observed.append((compiled, kwargs["grid"]))
            return compiled

        with patch.object(JITFunction, "run", observe):
            if not fused:
                fixture.append(0)
            output = fixture.decode(0, choice, fused=fused)
            fixture.seal(0)
        torch.testing.assert_close(output, fixture.expected_mixed, rtol=0.02, atol=0.002)
        rows = [resource_info(kernel, grid, properties) for kernel, grid in launches]
        names = [row["kernel"] for row in rows]
        expected = [] if fused else ["_append"]
        expected.append("_decode_grouped" if choice.grouped else "_decode_paged")
        if choice.splits > 1:
            expected.append("_merge")
        if length % 64 == 0:
            expected.append("_pack")
        if names != expected:
            raise RuntimeError(f"{name} selected {names}, expected {expected}")
        evidence["cases"][name] = {
            "batch": batch,
            "length": length,
            "seed": 17,
            "layout": "random",
            "choice": choice._asdict(),
            "fallback": fallback,
            "launches": rows,
        }
        print(name, json.dumps(names))
        del fixture
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/results/kernel-resources.json"))
    args = parser.parse_args()
    write_json(args.output, inspect())


if __name__ == "__main__":
    main()
