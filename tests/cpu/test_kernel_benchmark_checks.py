import json

import pytest
import torch

from pageturn.bench.kernel_fixture import KernelFixture
from pageturn.bench.kernels import Timing, _read_cases, _rotation_timing
from pageturn.cache.quantization import quantize_page


def _fixture():
    fixture = object.__new__(KernelFixture)
    fixture.slots = torch.tensor([0, 1], dtype=torch.int32)
    fixture.tail_lengths = torch.tensor([63, 11], dtype=torch.int32)
    fixture.last_page_ids = torch.tensor([2, 0], dtype=torch.int32)
    fixture.seal_slots = fixture.slots[:1]
    fixture.seal_destinations = fixture.last_page_ids[:1]
    fixture.k_current = torch.arange(16, dtype=torch.bfloat16).reshape(2, 2, 4)
    fixture.v_current = -fixture.k_current
    tails = torch.ones((2, 2, 64, 4), dtype=torch.bfloat16)
    pages = torch.zeros((3, 2, 64, 4), dtype=torch.int8)
    fixture.arenas = [(
        pages, torch.zeros_like(pages), torch.zeros((3, 2, 4)), torch.zeros((3, 2, 64)),
        tails, tails.clone(),
    )]
    baseline = torch.zeros((3, 2, 64, 4), dtype=torch.bfloat16)
    fixture.bf16_cache = [(baseline, baseline.clone())]
    return fixture


def test_poisoned_combined_destinations_detect_skipped_bf16_append():
    fixture = _fixture()
    fixture.poison_combined_destinations(0, bf16=True)
    with pytest.raises(AssertionError):
        fixture.check_combined_destinations(0, bf16=True)
    keys, values = fixture.bf16_cache[0]
    keys[fixture.last_page_ids, :, fixture.tail_lengths, :] = fixture.k_current
    values[fixture.last_page_ids, :, fixture.tail_lengths, :] = fixture.v_current
    fixture.check_combined_destinations(0, bf16=True)
    assert keys[1].count_nonzero().item() == 0


def test_combined_gate_checks_exact_pack_and_noncontiguous_page_id():
    fixture = _fixture()
    fixture.poison_combined_destinations(0, bf16=False)
    k_pages, v_pages, k_scales, v_scales, kt, vt = fixture.arenas[0]
    kt[fixture.slots, :, fixture.tail_lengths, :] = fixture.k_current
    vt[fixture.slots, :, fixture.tail_lengths, :] = fixture.v_current
    with pytest.raises(AssertionError):
        fixture.check_combined_destinations(0, bf16=False)
    expected = quantize_page(kt[fixture.seal_slots], vt[fixture.seal_slots])
    for storage, reference in zip((k_pages, v_pages, k_scales, v_scales), expected, strict=True):
        storage[fixture.seal_destinations] = reference
    fixture.check_combined_destinations(0, bf16=False)
    k_scales[2, 0, 0] = torch.nextafter(k_scales[2, 0, 0], torch.tensor(float("inf")))
    with pytest.raises(AssertionError):
        fixture.check_combined_destinations(0, bf16=False)


def test_quick_rotation_visits_the_whole_allocated_ring():
    timing = _rotation_timing(Timing(5, 3, 10), 220)
    assert timing == Timing(5, 3, 74)
    assert _rotation_timing(Timing(50, 30, 100), 1025) == Timing(50, 30, 100)


def _row(case):
    return json.dumps({
        "case_id": case,
        "records": [{"case_id": case, "status": "passed", "backend": "fixture",
                     "round_count": 1, "rounds_us": [20.0], "warmup": 5, "repetitions": 10}],
    }).encode()


def test_resume_repairs_only_an_incomplete_unterminated_final_record(tmp_path):
    raw = tmp_path / "raw.jsonl"
    good = _row("first") + b"\n"
    raw.write_bytes(good + b'{"case_id":"second","records":[')
    assert set(_read_cases(raw, {"first", "second"})) == {"first"}
    assert raw.read_bytes() == good
    raw.write_bytes(good + _row("second"))
    assert set(_read_cases(raw, {"first", "second"})) == {"first", "second"}
    assert raw.read_bytes().endswith(b"\n")


@pytest.mark.parametrize("bad_line,reason", [
    (b"invalid\n", "Malformed kernel record"),
    (_row("first") + b"\n", "Duplicate kernel case"),
    (_row("unexpected") + b"\n", "Unexpected kernel case"),
    (b'{"case_id":"second","records":[]}\n', "incomplete kernel case"),
])
def test_resume_keeps_and_rejects_corrupt_or_duplicate_records(tmp_path, bad_line, reason):
    raw = tmp_path / "raw.jsonl"
    contents = _row("first") + b"\n" + bad_line + _row("second") + b"\n"
    raw.write_bytes(contents)
    with pytest.raises(ValueError, match=reason):
        _read_cases(raw, {"first", "second"})
    assert raw.read_bytes() == contents


def test_resume_rejects_records_with_incompatible_timing_protocol(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_bytes(_row("case") + b"\n")
    with pytest.raises(ValueError, match="Incompatible timing settings"):
        _read_cases(raw, {"case"}, timing=Timing(5, 1, 11))
    assert set(_read_cases(raw, {"case"}, timing=Timing(5, 1, 10))) == {"case"}
