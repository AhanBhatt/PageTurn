"""Single-stream ownership and GPU storage for the PageTurn cache."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch

from pageturn.geometry import QWEN, Geometry

from .request_state import MAX_LENGTH, MAX_SLOTS, PAGE_SIZE, RequestState


class CapacityError(RuntimeError):
    """The available request slots or physical pages cannot admit a request."""


class PageAllocator:
    """Reserve exclusive physical IDs before any model work is submitted."""

    def __init__(self, num_pages: int) -> None:
        if num_pages < 0:
            raise ValueError("page capacity must be nonnegative")
        self.capacity = num_pages
        self._free = list(reversed(range(num_pages)))
        self._owned: dict[Hashable, tuple[int, ...]] = {}

    @property
    def free_count(self) -> int:
        return len(self._free)

    def reserve(self, request_id: Hashable, count: int) -> tuple[int, ...]:
        if request_id in self._owned:
            raise ValueError(f"request already owns pages: {request_id!r}")
        if count < 0:
            raise ValueError("page count must be nonnegative")
        if count > self.free_count:
            raise CapacityError(f"requested {count} pages, only {self.free_count} are free")
        page_ids = tuple(self._free.pop() for _ in range(count))
        self._owned[request_id] = page_ids
        return page_ids

    def release(self, request_id: Hashable) -> tuple[int, ...]:
        page_ids = self._owned.pop(request_id)
        self._free.extend(reversed(page_ids))
        return page_ids

    def check_invariants(self) -> None:
        ids = self._free + [page for pages in self._owned.values() for page in pages]
        if len(ids) != self.capacity or set(ids) != set(range(self.capacity)):
            raise RuntimeError("physical pages must belong to one owner or the free list")


@dataclass(frozen=True, slots=True)
class CacheLayout:
    num_slots: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    max_length: int

    @classmethod
    def from_geometry(cls, geometry: Geometry, *, num_slots: int = MAX_SLOTS) -> "CacheLayout":
        return cls(
            num_slots, geometry.num_layers, geometry.num_kv_heads, geometry.head_dim, geometry.max_length
        )

    def __post_init__(self) -> None:
        if not 1 <= self.num_slots <= MAX_SLOTS:
            raise ValueError(f"request slots must be between 1 and {MAX_SLOTS}")
        if min(self.num_layers, self.num_kv_heads, self.head_dim) < 1:
            raise ValueError("layer, KV-head, and channel dimensions must be positive")
        if not 1 <= self.max_length <= MAX_LENGTH:
            raise ValueError(f"maximum length must be between 1 and {MAX_LENGTH}")

    @property
    def max_pages(self) -> int:
        return self.max_length // PAGE_SIZE

    @property
    def page_bytes(self) -> int:
        pair = 2 * PAGE_SIZE * self.head_dim
        scales = 4 * (self.head_dim + PAGE_SIZE)
        return self.num_layers * self.num_kv_heads * (pair + scales)

    @property
    def tail_token_bytes(self) -> int:
        return 4 * self.num_layers * self.num_kv_heads * self.head_dim

    @property
    def tail_bytes(self) -> int:
        return self.num_slots * PAGE_SIZE * self.tail_token_bytes

    @property
    def metadata_bytes(self) -> int:
        # The page table, three committed counters, four launch vectors, and active count.
        return 4 * (self.num_slots * (self.max_pages + 7) + 1)

    def page_capacity(self, budget_bytes: int) -> int:
        available = budget_bytes - self.tail_bytes - self.metadata_bytes
        if available < 0:
            raise CapacityError("cache budget cannot fit the BF16 tails and cache metadata")
        return available // self.page_bytes


@dataclass(frozen=True, slots=True, eq=False)
class Step:
    """Host positions and borrowed launch metadata, valid until finish or abort."""

    request_ids: tuple[Hashable, ...]
    slots: tuple[int, ...]
    positions: tuple[int, ...]
    tail_lengths: tuple[int, ...]
    sealed_counts: tuple[int, ...]
    seal_slots: tuple[int, ...]
    seal_pages: tuple[int, ...]
    slot_ids: torch.Tensor
    tail_offsets: torch.Tensor
    full_slot_ids: torch.Tensor
    full_page_ids: torch.Tensor


@dataclass(frozen=True, slots=True, eq=False)
class PrefillPlan:
    slot: int
    tail_start: int
    page_ids: torch.Tensor


def _copy_from_host(destination: torch.Tensor, source: torch.Tensor) -> None:
    if destination.is_cuda:
        # Each copy has fresh pinned storage. PyTorch defers recycling it until
        # the asynchronous copy completes on the destination stream.
        destination.copy_(source if source.is_pinned() else source.pin_memory(), non_blocking=True)
    else:
        destination.copy_(source)


class PagePool:
    """The CPU owns reservations and publishes GPU metadata in stream order."""

    def __init__(
        self,
        num_pages: int,
        *,
        num_slots: int = MAX_SLOTS,
        num_layers: int = QWEN.num_layers,
        num_kv_heads: int = QWEN.num_kv_heads,
        head_dim: int = QWEN.head_dim,
        max_length: int = MAX_LENGTH,
        device: torch.device | str = "cuda",
    ) -> None:
        self.layout = CacheLayout(num_slots, num_layers, num_kv_heads, head_dim, max_length)
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_slots = num_slots
        self.num_pages = num_pages
        self.max_length = max_length
        self.max_pages = self.layout.max_pages
        self.allocator = PageAllocator(num_pages)
        self._free_slots = list(reversed(range(num_slots)))
        self._requests: dict[Hashable, RequestState] = {}
        self.requests = MappingProxyType(self._requests)
        self._prefill_plans: dict[Hashable, PrefillPlan] = {}
        self._pending: Step | None = None

        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("cache storage supports CPU or CUDA")
        self.stream = None
        if self.device.type == "cuda":
            self.stream = torch.cuda.current_stream(self.device)
            self.device = self.stream.device

        page_shape = (num_layers, num_pages, num_kv_heads, PAGE_SIZE, head_dim)
        tail_shape = (num_layers, num_slots, num_kv_heads, PAGE_SIZE, head_dim)
        self.k_pages = torch.empty(page_shape, dtype=torch.int8, device=self.device)
        self.v_pages = torch.empty_like(self.k_pages)
        self.k_scales = torch.empty(
            (num_layers, num_pages, num_kv_heads, head_dim), dtype=torch.float32, device=self.device
        )
        self.v_scales = torch.empty(
            (num_layers, num_pages, num_kv_heads, PAGE_SIZE), dtype=torch.float32, device=self.device
        )
        self.k_tail = torch.empty(tail_shape, dtype=torch.bfloat16, device=self.device)
        self.v_tail = torch.empty_like(self.k_tail)
        self.page_table = torch.full(
            (num_slots, self.max_pages), -1, dtype=torch.int32, device=self.device
        )
        self._page_table_host = torch.full((num_slots, self.max_pages), -1, dtype=torch.int32)
        self._committed = torch.zeros((3, num_slots), dtype=torch.int32, device=self.device)
        self._committed_host = torch.zeros((3, num_slots), dtype=torch.int32)
        self.sealed_page_count, self.tail_length, self.sequence_length = self._committed.unbind()
        self._launch = torch.full((4, num_slots), -1, dtype=torch.int32, device=self.device)
        self._vectors = self._launch.unbind()
        self.active_slots = self._vectors[0]
        self.active_count = torch.zeros((), dtype=torch.int32, device=self.device)

    @classmethod
    def from_budget(
        cls,
        cache_budget_bytes: int,
        *,
        num_slots: int = MAX_SLOTS,
        num_layers: int = QWEN.num_layers,
        num_kv_heads: int = QWEN.num_kv_heads,
        head_dim: int = QWEN.head_dim,
        max_length: int = MAX_LENGTH,
        device: torch.device | str = "cuda",
    ) -> "PagePool":
        layout = CacheLayout(num_slots, num_layers, num_kv_heads, head_dim, max_length)
        return cls(
            layout.page_capacity(cache_budget_bytes),
            num_slots=num_slots,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_length=max_length,
            device=device,
        )

    def check_stream(self) -> None:
        if self.stream is not None and torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("cache mutation and reuse must run on the owning CUDA stream")

    def _check_iteration_boundary(self) -> None:
        self.check_stream()
        if self._pending is not None:
            raise RuntimeError("operation is only valid at a decode iteration boundary")

    def reserve(
        self, request_id: Hashable, prompt_length: int, max_new_tokens: int
    ) -> RequestState:
        self._check_iteration_boundary()
        if prompt_length < 1 or max_new_tokens < 0:
            raise ValueError("prompt must be nonempty and output limit nonnegative")
        token_limit = prompt_length + max_new_tokens
        if token_limit > self.max_length:
            raise ValueError(f"request exceeds the {self.max_length}-token context limit")
        if request_id in self._requests:
            raise ValueError(f"request already admitted: {request_id!r}")
        if not self._free_slots:
            raise CapacityError("no free request slot")
        pages = self.allocator.reserve(request_id, token_limit // PAGE_SIZE)
        state = RequestState(request_id, self._free_slots.pop(), prompt_length, token_limit, pages)
        self._requests[request_id] = state
        return state

    def _validate_prefill(self, request_id: Hashable, prefix_length: int) -> RequestState:
        self._check_iteration_boundary()
        state = self._requests[request_id]
        if prefix_length <= 0 or prefix_length != state.prompt_length - 1:
            raise ValueError("prefill must cover exactly the nonempty prefix before the final token")
        if state.sequence_length:
            raise RuntimeError("cannot prefill an already committed request")
        return state

    def prefill_plan(self, request_id: Hashable, prefix_length: int) -> PrefillPlan:
        state = self._validate_prefill(request_id, prefix_length)
        if request_id not in self._prefill_plans:
            sealed_count = prefix_length // PAGE_SIZE
            page_ids = torch.empty(sealed_count, dtype=torch.int32, device=self.device)
            _copy_from_host(page_ids, torch.tensor(state.reserved_pages[:sealed_count], dtype=torch.int32))
            self._prefill_plans[request_id] = PrefillPlan(state.slot, sealed_count * PAGE_SIZE, page_ids)
        return self._prefill_plans[request_id]

    def _publish(self, state: RequestState, old_sealed: int) -> None:
        slot, sealed_count = state.slot, state.sealed_page_count
        if sealed_count != old_sealed:
            new_ids = state.reserved_pages[old_sealed:sealed_count]
            self._page_table_host[slot, old_sealed:sealed_count] = torch.tensor(
                new_ids, dtype=torch.int32
            )
            _copy_from_host(
                self.page_table[slot, old_sealed:sealed_count],
                self._page_table_host[slot, old_sealed:sealed_count],
            )
        self._committed_host[:, slot] = torch.tensor(
            (sealed_count, state.tail_length, state.sequence_length), dtype=torch.int32
        )
        self._requests[state.request_id] = state

    def commit_prefill(self, request_id: Hashable, prefix_length: int) -> None:
        state = self._validate_prefill(request_id, prefix_length)
        self._publish(replace(state, sequence_length=prefix_length), 0)
        _copy_from_host(self._committed, self._committed_host)
        self._prefill_plans.pop(request_id, None)

    def step(self, request_ids: Sequence[Hashable]) -> Step:
        self._check_iteration_boundary()
        ids = tuple(request_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("decode needs a nonempty batch with distinct requests")
        states = [self._requests[request_id] for request_id in ids]
        for state in states:
            if state.sequence_length < state.prompt_length - 1:
                raise RuntimeError("prompt prefix must be committed before decoding")
            if state.sequence_length >= state.token_limit:
                raise ValueError(f"request reached its admitted token limit: {state.request_id!r}")

        full = [state for state in states if state.tail_length == PAGE_SIZE - 1]
        slots = tuple(state.slot for state in states)
        offsets = tuple(state.tail_length for state in states)
        seal_slots = tuple(state.slot for state in full)
        seal_pages = tuple(state.reserved_pages[state.sealed_page_count] for state in full)
        launch_rows = (slots, offsets, seal_slots, seal_pages)
        launch_host = torch.tensor(
            [row + (-1,) * (self.num_slots - len(row)) for row in launch_rows],
            dtype=torch.int32, pin_memory=self.device.type == "cuda",
        )
        _copy_from_host(self._launch, launch_host)
        self.active_count.fill_(len(states))
        self._pending = Step(
            ids,
            slots,
            tuple(state.sequence_length for state in states),
            offsets,
            tuple(state.sealed_page_count for state in states),
            seal_slots,
            seal_pages,
            self.active_slots[: len(states)],
            self._vectors[1][: len(states)],
            self._vectors[2][: len(full)],
            self._vectors[3][: len(full)],
        )
        return self._pending

    def _validate_step(self, step: Step) -> None:
        self.check_stream()
        if self._pending is not step:
            raise RuntimeError("step does not match the pending cache transaction")

    def finish_step(self, step: Step) -> None:
        self._validate_step(step)
        for request_id in step.request_ids:
            state = self._requests[request_id]
            self._publish(replace(state, sequence_length=state.sequence_length + 1), state.sealed_page_count)
        _copy_from_host(self._committed, self._committed_host)
        self.active_count.zero_()
        self._pending = None

    def abort_step(self, step: Step) -> None:
        self._validate_step(step)
        # The tail append and seal writes only touched entries outside committed history.
        self.active_count.zero_()
        self._pending = None

    def release(self, request_id: Hashable) -> None:
        self._check_iteration_boundary()
        state = self._requests[request_id]
        self._page_table_host[state.slot].fill_(-1)
        _copy_from_host(self.page_table[state.slot], self._page_table_host[state.slot])
        self._committed_host[:, state.slot].zero_()
        _copy_from_host(self._committed, self._committed_host)
        self._prefill_plans.pop(request_id, None)
        self.allocator.release(request_id)
        self._free_slots.append(state.slot)
        del self._requests[request_id]

    def check_invariants(self) -> None:
        self.allocator.check_invariants()
        slots = self._free_slots + [state.slot for state in self._requests.values()]
        if len(slots) != self.num_slots or set(slots) != set(range(self.num_slots)):
            raise RuntimeError("request slots must be exclusive and accounted for")
        for state in self._requests.values():
            if not 0 <= state.sequence_length <= state.token_limit:
                raise RuntimeError("a request is outside of its admitted range")
            if state.sealed_page_count > len(state.reserved_pages):
                raise RuntimeError("committed pages exceed the request reservation")

    def memory_stats(self) -> dict[str, int]:
        live_pages = sum(state.sealed_page_count for state in self._requests.values())
        live_tail_tokens = sum(state.tail_length for state in self._requests.values())
        live_metadata = 4 * (live_pages + 3 * len(self._requests))
        live = live_pages * self.layout.page_bytes + live_tail_tokens * self.layout.tail_token_bytes
        return {
            "live_cache_bytes": live + live_metadata,
            "reserved_cache_bytes": (
                self.num_pages * self.layout.page_bytes + self.layout.tail_bytes
                + self.layout.metadata_bytes
            ),
            "cache_metadata_bytes": self.layout.metadata_bytes,
            "live_sealed_pages": live_pages,
            "live_tail_tokens": live_tail_tokens,
            "reserved_physical_pages": self.num_pages - self.allocator.free_count,
            "workspace_bytes": sum(plan.page_ids.nbytes for plan in self._prefill_plans.values()),
            "torch_allocated_bytes": torch.cuda.memory_allocated(self.device) if self.stream else 0,
            "torch_reserved_bytes": torch.cuda.memory_reserved(self.device) if self.stream else 0,
        }
