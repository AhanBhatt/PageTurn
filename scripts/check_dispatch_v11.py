"""Check that release dispatch selections are reproducible and cover all decode positions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tune_v11 import DEVICE, MODELS, cases, freeze, geometry_tuple, read_rows

from pageturn.kernels.dispatch import AUTO_DISPATCH, DecodeDispatch, profile_key


def main():
    tuning = Path("artifacts/v1.1/tuning")
    path = AUTO_DISPATCH
    frozen = json.loads(path.read_text())
    if frozen["profile_key"] != profile_key(DEVICE):
        raise SystemExit("Device or software differs from the frozen release profile")
    for phase in ("split", "tile", "fusion"):
        rows = read_rows(tuning / f"{phase}.jsonl")
        if set(rows) != set(cases()) or not all(
            row["profile_key"] == frozen["profile_key"] and row["records"] for row in rows.values()
        ):
            raise ValueError(f"Incomplete calibration phase {phase}")
    with TemporaryDirectory() as folder:
        rebuilt = Path(folder) / path.name
        freeze(tuning, rebuilt)
        if json.loads(rebuilt.read_text()) != frozen:
            raise ValueError("Measured choices differ from the bundled schedule")
    for model in MODELS:
        hq, hkv, d, limit = geometry_tuple(model)
        dispatch = DecodeDispatch(DEVICE, query_heads=hq, kv_heads=hkv, head_dim=d, max_length=limit)
        for b in (1, 2, 4, 8, 16):
            for visible in range(1, limit + 1):
                choice, fallback = dispatch.pick(b, visible)
                if fallback or (b == 1 and visible > 16384 and choice.splits == 1):
                    raise ValueError(f"Dispatch cliff at {model} B={b} visible={visible}")
        print(model, "covered through", limit, "tokens")


if __name__ == "__main__":
    main()
