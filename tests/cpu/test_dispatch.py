import json
from types import SimpleNamespace

import pytest
import torch

from pageturn.kernels.decode import decode
from pageturn.kernels.dispatch import DecodeChoice, DecodeDispatch, profile_key


@pytest.fixture
def fake_cuda(monkeypatch):
    device = torch.device("cuda")
    properties = SimpleNamespace(name="mock", multi_processor_count=64)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    return device, properties


def test_decode_dispatch_profile_is_geometry_and_machine_specific(tmp_path, fake_cuda):
    device, properties = fake_cuda
    path = tmp_path / "profile.json"
    rows = [
        {
            "batch": 1, "geometry": [12, 2, 128, 32768], "splits": splits, "num_warps": 4,
            "tile_tokens": 64, "grouped": True, "length": length, "fused_append": length > 8192,
        }
        for length, splits in [(32768, 128), (8192, 32), (16384, 64)]
    ]
    path.write_text(json.dumps({"schema": 2, "profile_key": profile_key(device), "choices": rows}))
    dispatch = DecodeDispatch(device, path)
    assert dispatch.pick(1, 8192) == (DecodeChoice(32, 4, 64, True), False)
    assert dispatch.pick(1, 8193) == (DecodeChoice(64, 4, 64, True), False)
    assert not dispatch.fuse_append(1, 8192)
    assert dispatch.fuse_append(1, 8193)
    assert not dispatch.fuse_append(2, 8193)
    assert dispatch.pick(1, 16384) == (DecodeChoice(64, 4, 64, True), False)
    for length in (16385, 16448, 32767, 32768):
        assert dispatch.pick(1, length) == (DecodeChoice(128, 4, 64, True), False)
    assert dispatch.pick(2, 32768)[1]
    small = DecodeDispatch(device, path, query_heads=15, kv_heads=5, head_dim=64, max_length=8192)
    assert small.pick(1, 8192)[1]
    with pytest.raises(ValueError, match="context"):
        small.pick(1, 8193)
    properties.multi_processor_count = 40
    generated, fallback = DecodeDispatch(device, path).pick(1, 32768)
    assert fallback and generated.splits > 1 and not generated.grouped


def test_missing_profile_and_unsupported_modes(tmp_path, fake_cuda, monkeypatch):
    device, _ = fake_cuda
    path = tmp_path / "absent"
    dispatch = DecodeDispatch(device, path, query_heads=8, kv_heads=8, head_dim=64)
    assert dispatch.pick(1, 64) == (DecodeChoice(), True)
    assert dispatch.pick(1, 16384) == dispatch.pick(1, 16385)
    with pytest.raises(ValueError, match="geometry"):
        DecodeDispatch(device, path, query_heads=3, kv_heads=2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    with pytest.raises(ValueError, match="BF16"):
        DecodeDispatch(device, path)


def test_malformed_storage_and_invalid_fused_inputs_fail_before_launch():
    query = torch.empty(1, 15, 64, dtype=torch.bfloat16)
    codes = torch.empty(2, 5, 64, 64, dtype=torch.int8)
    scales = torch.empty(2, 5, 64)
    tail = torch.empty(1, 5, 64, 64, dtype=torch.bfloat16)
    table = torch.zeros(1, 2, dtype=torch.int32)
    metadata = torch.zeros(1, dtype=torch.int32)
    args = (tail, tail, table, metadata, metadata, metadata)
    with pytest.raises(ValueError, match="mixed-cache"):
        decode(query, codes, codes, scales[:, :, :-1], scales, *args)
    with pytest.raises(ValueError, match="fused append"):
        decode(query, codes, codes, scales, scales, *args, append_k=query[:, :5])
    with pytest.raises(ValueError, match="MHA/GQA"):
        decode(query[:, :14], codes, codes, scales, scales, *args)
    with pytest.raises(ValueError, match="blocking"):
        decode(query, codes, codes, scales, scales, *args, grouped=True, blocked=True)
