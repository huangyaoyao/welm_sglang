"""Host provenance for ordinary paged Full/SWA allocation.

This code never reads a device tensor. The original allocators still execute
allocation and update the device mapping on the scheduler's stream.
"""

from collections import deque
from dataclasses import dataclass, field


class HostPageQueue:
    def __init__(self, num_pages):
        self.num_pages = num_pages
        self.free = deque(range(1, num_pages + 1))
        self.pending = deque()
        self.available = set(self.free)

    def take(self, count):
        pages = [self.free.popleft() for _ in range(count)]
        self.available.difference_update(pages)
        return pages

    def merge(self):
        if self.pending:
            self.free = deque(sorted(self.available))
            self.pending.clear()

    def check_release(self, pages):
        # Both inputs are sorted: Full deduplicates the group, and each live
        # SWA page comes from a distinct allocation of its own page pool.
        if pages and (
            pages[0] < 1
            or pages[-1] > self.num_pages
            or not self.available.isdisjoint(pages)
        ):
            raise RuntimeError("Invalid or already-free KV page in host ledger")

    def release(self, pages, need_sort):
        self.available.update(pages)
        (self.pending if need_sort else self.free).extendleft(reversed(pages))


@dataclass
class _RequestPages:
    length: int = 0
    full: list[int] = field(default_factory=list)


class HostSWAPages:
    def __init__(self, page_size):
        self.page_size = page_size
        self.rows = {}
        self.swa = {}

    def ceil(self, length):
        return (length + self.page_size - 1) // self.page_size

    def can_extend(self, slots, starts):
        if slots is None or len(slots) != len(starts) or None in slots:
            return False
        if len(set(slots)) != len(slots):
            return False
        for slot, start in zip(slots, starts):
            row = self.rows.get(slot)
            if start == 0:
                if row is not None:
                    return False
            elif (
                row is None
                or row.length != start
                or (start % self.page_size and row.full[-1] not in self.swa)
            ):
                return False
        return True

    def extend(self, slots, starts, ends, full_pages, swa_pages, *, tail_start=None):
        full_pos = swa_pos = 0
        for slot, start, end in zip(slots, starts, ends):
            row = self.rows.setdefault(slot, _RequestPages())
            count = self.ceil(end) - self.ceil(start)
            full = full_pages[full_pos : full_pos + count]
            row.full.extend(full)
            row.length = end
            full_pos += count
            if tail_start is not None:
                full = row.full[tail_start // self.page_size :]
            self.swa.update(
                zip(full, swa_pages[swa_pos : swa_pos + len(full)], strict=True)
            )
            swa_pos += len(full)
        if full_pos != len(full_pages) or swa_pos != len(swa_pages):
            raise RuntimeError("Host KV ledger allocation count mismatch")

    def segment(self, slot, start, length):
        row = self.rows.get(slot)
        if row is None or not 0 <= start <= start + length <= row.length:
            return None
        if not length:
            return []
        return row.full[start // self.page_size : self.ceil(start + length)]

    def swa_pages(self, full_pages):
        return sorted(self.swa[p] for p in full_pages if p in self.swa)

    def forget_swa(self, full_pages):
        for page in full_pages:
            self.swa.pop(page, None)
