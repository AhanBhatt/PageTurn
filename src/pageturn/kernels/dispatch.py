"""Load GPU-specific decode choices frozen from recorded development timings."""

import json
from pathlib import Path
from typing import NamedTuple

import torch
import triton

DEFAULT_DISPATCH = Path(__file__).resolve().parents[3] / "configs" / "dispatch.json"


class DecodeChoice(NamedTuple):
    splits: int = 1
    num_warps: int = 4
    tile_tokens: int = 64


DEFAULT_CHOICE = DecodeChoice()


def hardware_fingerprint(device: torch.device) -> dict:
    properties = torch.cuda.get_device_properties(device)
    return {
        "device": properties.name,
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
    }


class DecodeDispatch:
    """Use tuned upper-length buckets only on the measured software/device tuple."""

    def __init__(self, device: torch.device, path: Path = DEFAULT_DISPATCH) -> None:
        self.rows: dict[int, list[tuple[int, DecodeChoice]]] = {}
        self.flashinfer_tensor_cores: bool | None = None
        if not path.is_file():
            return
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["hardware"] != hardware_fingerprint(device):
            return
        self.flashinfer_tensor_cores = document.get("flashinfer_tensor_cores")
        for row in document["choices"]:
            choice = DecodeChoice(row["splits"], row["num_warps"], row["tile_tokens"])
            self.rows.setdefault(row["batch"], []).append((row["length"], choice))
        for entries in self.rows.values():
            entries.sort()

    def pick(self, batch: int, max_visible_length: int) -> tuple[DecodeChoice, bool]:
        for ceiling, choice in self.rows.get(batch, ()):
            if max_visible_length <= ceiling:
                return choice, False
        return DEFAULT_CHOICE, True
