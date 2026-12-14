"""Load GPU-specific decode choices frozen from recorded development timings."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import torch
import triton

DEFAULT_DISPATCH = Path(__file__).resolve().parents[3] / "configs" / "dispatch.json"
AUTO_DISPATCH = DEFAULT_DISPATCH.with_name("dispatch_v11.json")


class DecodeChoice(NamedTuple):
    splits: int = 1
    num_warps: int = 4
    tile_tokens: int = 64
    grouped: bool = False
    blocked: bool = False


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


def profile_key(device: torch.device) -> str:
    """Match the software, GPU model and SM count without publishing raw device details."""
    properties = torch.cuda.get_device_properties(device)
    identity = hardware_fingerprint(device) | {"sms": properties.multi_processor_count}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class DecodeDispatch:
    """Use measured upper bounds or generate a conservative SM-aware schedule.

    The boolean returned by pick is True for unmeasured choices. An unlisted
    batch or device never silently inherits a measured profile.
    """

    def __init__(
        self, device: torch.device, path: Path = AUTO_DISPATCH, *,
        query_heads: int = 12, kv_heads: int = 2, head_dim: int = 128, max_length: int = 32768,
    ) -> None:
        if (
            min(query_heads, kv_heads, max_length) < 1 or query_heads % kv_heads
            or head_dim not in (64, 128)
        ):
            raise ValueError("unsupported head geometry or context limit")
        device = torch.device(device)
        if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("PageTurn requires CUDA with native BF16 support (SM80 or later)")
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.geometry = (query_heads, kv_heads, head_dim, max_length)
        self.rows: dict[int, list[tuple[int, DecodeChoice]]] = {}
        self._fused: set[tuple[int, int]] = set()
        self.flashinfer_tensor_cores: bool | None = None
        if not path.is_file():
            return
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("schema") == 1:
            if (
                self.geometry != (12, 2, 128, 32768)
                or document["hardware"] != hardware_fingerprint(device)
            ):
                return
        elif document.get("schema") != 2 or document["profile_key"] != profile_key(device):
            return
        self.flashinfer_tensor_cores = document.get("flashinfer_tensor_cores")
        for row in document["choices"]:
            if tuple(row.get("geometry", (12, 2, 128, 32768))) != self.geometry:
                continue
            choice = DecodeChoice(
                row["splits"], row["num_warps"], row["tile_tokens"], row.get("grouped", False),
                row.get("blocked", False),
            )
            self.rows.setdefault(row["batch"], []).append((row["length"], choice))
            if row.get("fused_append", False):
                self._fused.add((row["batch"], row["length"]))
        for entries in self.rows.values():
            entries.sort()

    def pick(self, batch: int, max_visible_length: int) -> tuple[DecodeChoice, bool]:
        if batch < 1 or not 1 <= max_visible_length <= self.geometry[3]:
            raise ValueError("invalid active batch or visible length outside the configured context")
        for ceiling, choice in self.rows.get(batch, ()):
            if max_visible_length <= ceiling:
                return choice, False
        # Avoid a non-split cliff for lengths or batches absent from a profile.
        # Target two resident CTAs per SM, budgeting at least four pages of
        # work per split. Bound scratch even with few queries on a large GPU.
        needed = (2 * self.sms - 1) // (batch * self.geometry[0]) + 1
        budget = min(32, max(1, max_visible_length // 256))
        splits = 1
        while splits < needed and 2 * splits <= budget:
            splits *= 2
        return DecodeChoice(splits), True

    def fuse_append(self, batch: int, max_visible_length: int) -> bool:
        """Enable row forwarding only in buckets where it beat separate append."""
        if max_visible_length < 512:
            return False
        for ceiling, _ in self.rows.get(batch, ()):
            if max_visible_length <= ceiling:
                return (batch, ceiling) in self._fused
        return False
