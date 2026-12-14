import pytest
import torch

from pageturn.cache.page_pool import CacheLayout, CapacityError, PageAllocator, PagePool


def make_pool(num_pages: int, *, num_slots: int = 2) -> PagePool:
    return PagePool(
        num_pages, num_slots=num_slots, num_layers=2, num_kv_heads=1,
        head_dim=8, max_length=192, device="cpu",
    )


def test_production_layout_and_budget_arithmetic() -> None:
    layout = CacheLayout(num_slots=8, num_layers=28, num_kv_heads=2, head_dim=128, max_length=32768)
    assert layout.max_pages == 512
    assert layout.page_bytes == 960_512
    assert layout.tail_bytes == 14 * 1024**2
    assert layout.tail_token_bytes == 28_672
    assert layout.page_capacity(512 * 1024**2) == 543
    floor = layout.metadata_bytes + layout.tail_bytes
    assert layout.page_capacity(floor) == 0
    assert layout.page_capacity(floor + layout.page_bytes - 1) == 0
    assert layout.page_capacity(floor + layout.page_bytes) == 1
    with pytest.raises(CapacityError):
        layout.page_capacity(floor - 1)

    pool = make_pool(3)
    storages = (
        pool.k_pages, pool.v_pages, pool.k_scales, pool.v_scales, pool.k_tail, pool.v_tail,
        pool.page_table, pool.sealed_page_count, pool.tail_length, pool.sequence_length,
        pool._launch, pool.active_count,
    )
    budget = sum(tensor.nbytes for tensor in storages)
    assert pool.memory_stats()["reserved_cache_bytes"] == budget
    other = PagePool.from_budget(
        budget, num_slots=2, num_layers=2, num_kv_heads=1, head_dim=8, max_length=192, device="cpu"
    )
    assert other.num_pages == pool.num_pages


def test_reservation_ownership_and_exhaustion() -> None:
    allocator = PageAllocator(3)
    first = allocator.reserve("first", 2)
    with pytest.raises(CapacityError):
        allocator.reserve("oversized", 2)
    assert allocator.free_count == 1
    second = allocator.reserve("second", 1)
    assert set(first).isdisjoint(second)
    allocator.check_invariants()
    assert allocator.release("first") == first
    with pytest.raises(KeyError):
        allocator.release("first")
    assert allocator.reserve("reuse", 2) == first
    allocator.release("second")
    allocator.release("reuse")
    assert allocator.free_count == 3
    allocator.check_invariants()


def test_unpublished_pages_and_boundaries_once_per_step() -> None:
    pool = make_pool(2)
    request = pool.reserve("request", 1, 128)
    assert request.reserved_pages == (0, 1)
    assert (pool.page_table == -1).all()
    with pytest.raises(CapacityError):
        pool.reserve("too large", 64, 0)
    assert len(pool.requests) == 1
    for position in range(129):
        previous = pool.requests["request"]
        step = pool.step(["request"])
        assert step.positions == (position,)
        assert step.tail_lengths == (position % 64,)
        assert step.sealed_counts == (position // 64,)
        assert pool.active_count == 1
        assert pool.sequence_length[request.slot] == position
        if position in (63, 127):
            logical_page = position // 64
            assert step.seal_pages == (request.reserved_pages[logical_page],)
            assert pool.page_table[request.slot, logical_page] == -1
        else:
            assert step.seal_pages == ()
        assert pool.requests["request"] is previous
        pool.finish_step(step)
        assert pool.active_count == 0
        assert pool.sequence_length[request.slot] == position + 1
        assert pool.sealed_page_count[request.slot] == (position + 1) // 64
        assert pool.tail_length[request.slot] == (position + 1) % 64

    assert pool.page_table[request.slot].tolist() == [0, 1, -1]
    with pytest.raises(ValueError, match="admitted token limit"):
        pool.step(["request"])
    pool.release("request")
    assert (pool.page_table == -1).all()
    assert torch.count_nonzero(pool.sequence_length) == 0
    assert pool.memory_stats()["live_cache_bytes"] == 0
    assert pool.memory_stats()["reserved_physical_pages"] == 0
    pool.check_invariants()


def test_prefill_commit_ragged_abort_and_reuse() -> None:
    pool = make_pool(3)
    for i in range(100):
        first = pool.reserve(f"first-{i}", 128, 2)
        second = pool.reserve(f"second-{i}", 1, 64)
        assert first.reserved_pages == (0, 1)
        assert second.reserved_pages == (2,)
        with pytest.raises(CapacityError, match="request slot"):
            pool.reserve("extra", 1, 0)
        with pytest.raises(RuntimeError, match="prompt prefix"):
            pool.step([first.request_id])
        with pytest.raises(ValueError, match="exactly"):
            pool.prefill_plan(first.request_id, 128)
        plan = pool.prefill_plan(first.request_id, 127)
        assert plan.page_ids.tolist() == [0]
        assert plan.tail_start == 64
        assert pool.prefill_plan(first.request_id, 127) is plan
        assert pool.page_table[first.slot, 0] == -1
        pool.commit_prefill(first.request_id, 127)
        assert pool.page_table[first.slot].tolist() == [0, -1, -1]
        assert pool.tail_length[first.slot] == 63
        with pytest.raises(RuntimeError, match="already committed"):
            pool.commit_prefill(first.request_id, 127)

        step = pool.step([second.request_id, first.request_id])
        assert step.slots == (second.slot, first.slot)
        assert step.tail_offsets.tolist() == [0, 63]
        assert step.full_slot_ids.tolist() == [first.slot]
        assert step.full_page_ids.tolist() == [1]
        with pytest.raises(RuntimeError, match="iteration boundary"):
            pool.release(first.request_id)
        pool.abort_step(step)
        assert pool.sequence_length.tolist() == [127, 0]
        with pytest.raises(RuntimeError, match="pending cache transaction"):
            pool.finish_step(step)
        if i % 2:
            pool.finish_step(pool.step([second.request_id, first.request_id]))
            assert pool.sequence_length.tolist() == [128, 1]
            assert pool.page_table[first.slot].tolist() == [0, 1, -1]
        pool.release(second.request_id)
        pool.release(first.request_id)
        assert (pool.page_table == -1).all()
        assert pool.memory_stats()["live_cache_bytes"] == 0
        assert pool.allocator.free_count == 3
        pool.check_invariants()


def test_context_limit_and_zero_page_pool() -> None:
    pool = make_pool(0)
    pool.reserve("tail", 1, 62)
    with pytest.raises(CapacityError):
        pool.reserve("will seal", 63, 1)
    with pytest.raises(ValueError, match="192-token"):
        pool.reserve("too long", 192, 1)
    pool.finish_step(pool.step(["tail"]))
    assert pool.tail_length.tolist() == [1, 0]
    pool.release("tail")
    assert pool.memory_stats()["live_cache_bytes"] == 0
