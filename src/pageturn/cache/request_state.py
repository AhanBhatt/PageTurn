"""Host ownership and the committed length of one request."""

from collections.abc import Hashable
from dataclasses import dataclass

from pageturn.geometry import MAX_CONTEXT

PAGE_SIZE = 64
MAX_LENGTH = MAX_CONTEXT
MAX_SLOTS = 8


@dataclass(frozen=True, slots=True)
class RequestState:
    request_id: Hashable
    slot: int
    prompt_length: int
    token_limit: int
    reserved_pages: tuple[int, ...]
    sequence_length: int = 0

    @property
    def sealed_page_count(self) -> int:
        return self.sequence_length // PAGE_SIZE

    @property
    def tail_length(self) -> int:
        return self.sequence_length % PAGE_SIZE

    @property
    def sealed_pages(self) -> tuple[int, ...]:
        return self.reserved_pages[: self.sealed_page_count]
