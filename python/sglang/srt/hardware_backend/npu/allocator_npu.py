from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.memory.allocator import (
    NPU_ALLOC_EXTEND_BLOCK_SIZE,
    NPU_ALLOC_EXTEND_MAX_BATCH_SIZE,
    alloc_extend_kernel_npu,
)
from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    alloc_extend_naive,
)
from sglang.srt.mem_cache.allocator.host_pages import HostPageQueue
from sglang.srt.utils import get_num_new_pages

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache


class NPUPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    host_page_queue = None
    last_host_pages = ()

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: "KVCache",
        need_sort: bool,
    ):
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        self.roundup = page_size - 1

    def enable_host_page_queue(self):
        if len(self.free_pages) != self.num_pages or len(self.release_pages):
            raise RuntimeError("Host page tracking requires an empty KV pool")
        self.host_page_queue = HostPageQueue(self.num_pages)
        self.last_host_pages = ()

    def clear(self):
        super().clear()
        if self.host_page_queue is not None:
            self.enable_host_page_queue()

    def merge_and_sort_free(self):
        super().merge_and_sort_free()
        if self.host_page_queue is not None:
            self.host_page_queue.merge()

    def _consume_pages(self, count):
        self.free_pages = self.free_pages[count:]
        if self.host_page_queue is not None:
            self.last_host_pages = self.host_page_queue.take(count)

    def alloc(self, need_size):
        # Direct alloc is used by cache load-back, not by tracked SWA batches.
        self.host_page_queue = None
        return super().alloc(need_size)

    def _release_page_ids(self, *page_ids):
        # Opaque free_segment calls are not allowed to leave a stale mirror.
        self.host_page_queue = None
        super()._release_page_ids(*page_ids)

    def release_host_pages(self, pages, device_pages):
        if pages:
            super()._release_page_ids(device_pages)
            self.host_page_queue.release(pages, self.need_sort)

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        if num_new_pages is None:
            num_new_pages_tensor = (
                (seq_lens + self.roundup) // self.page_size
                - (prefix_lens + self.roundup) // self.page_size
            ).sum()
            num_new_pages_item = num_new_pages_tensor.item()
        else:
            num_new_pages_item = num_new_pages
        if self.need_sort and num_new_pages_item > len(self.free_pages):
            self.merge_and_sort_free()

        if num_new_pages_item > len(self.free_pages):
            return None

        bs = prefix_lens.shape[0]
        if bs <= NPU_ALLOC_EXTEND_MAX_BATCH_SIZE:
            out_indices = torch.empty(
                (extend_num_tokens,),
                dtype=torch.int64,
                device=self.device,
            )
            extend_lens_cpu = seq_lens_cpu - prefix_lens_cpu
            max_extend_per_request = int(extend_lens_cpu.max().item())
            num_token_chunks = max(
                1,
                (
                    max_extend_per_request
                    + NPU_ALLOC_EXTEND_BLOCK_SIZE
                    - 1
                )
                // NPU_ALLOC_EXTEND_BLOCK_SIZE,
            )
            alloc_extend_kernel_npu[(bs, num_token_chunks)](
                prefix_lens,
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                num_new_pages_item,
                MAX_BATCH_SIZE=NPU_ALLOC_EXTEND_MAX_BATCH_SIZE,
                PAGE_SIZE=self.page_size,
                BLOCK_SIZE=NPU_ALLOC_EXTEND_BLOCK_SIZE,
            )

        else:
            out_indices = torch.empty(
                (extend_num_tokens,),
                dtype=torch.int32,
                device=self.device,
            )
            alloc_extend_naive(
                prefix_lens,
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                self.page_size,
                self.device,
            )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self._consume_pages(num_new_pages_item)
        return out_indices.int()

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )

        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()

        if num_new_pages > len(self.free_pages):
            return None

        need_new_pages = (seq_lens % self.page_size == 1).int()
        end_new_pages = torch.cumsum(need_new_pages, 0)
        start_new_pages = end_new_pages - need_new_pages
        if num_new_pages == 0:
            out_indices = last_loc + 1
        else:
            if self.host_page_queue is not None and num_new_pages == len(
                self.free_pages
            ):
                # Non-boundary rows gather before the multiply-by-zero. At
                # exact capacity, a trailing such row's index is one past EOF.
                start_new_pages = start_new_pages.clamp_max(num_new_pages - 1)
            out_indices = (last_loc + 1) * (1 - need_new_pages) + self.free_pages[
                start_new_pages
            ] * self.page_size * need_new_pages

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self._consume_pages(num_new_pages)
        return out_indices.int()

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.is_not_in_free_group:
            self.host_page_queue = None
            device = free_index.device
            free_page_indices = torch.unique(free_index.cpu() // self.page_size)
            free_page_indices = free_page_indices.to(device)
            if self.need_sort:
                self.release_pages = torch.cat((free_page_indices, self.release_pages))
            else:
                self.free_pages = torch.cat((free_page_indices, self.free_pages))
        else:
            self.free_group.append(free_index)

        if self.debug_mode:
            assert len(torch.unique(self.free_pages)) == len(self.free_pages)
