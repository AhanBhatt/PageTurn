"""Check the lock and pip metadata after FlashInfer minimal kernel installation."""

import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path


def check() -> None:
    for line in Path("requirements.lock").read_text().splitlines():
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"{name} should be {expected}, got {actual}")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], text=True, capture_output=True, check=False
    )
    print(result.stdout, end="")
    if result.returncode:
        # The 0.7.7 shim declares all architecture providers as required.
        # The vendor's minimal downloader installs only the SM120f provider.
        other_arch = re.compile(
            r"flashinfer-jit-cache 0\.7\.7\+cu130 requires flashinfer-jit-cache-"
            r"(sm80|sm89|sm90a|sm100a|sm103a), which is not installed\."
        )
        if result.stderr or not result.stdout or not all(
            other_arch.fullmatch(line) for line in result.stdout.splitlines()
        ):
            raise RuntimeError(f"Unexpected pip check failure {result.stderr}")
        print("Only non-target architecture providers are omitted by FlashInfer minimal mode.")


if __name__ == "__main__":
    check()
