"""CPU differential coverage for the paged ASCEND SWA release path.

Run directly with a CPU PyTorch wheel. Device allocation is simulated using the
shipped reference implementation; both sides load the real paged/SWA allocators.
"""

import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

SOURCE = Path(__file__).resolve().parents[3] / "python" / "sglang" / "srt"
PAGE = 128


def _stub(name, **attrs):
    stub = ModuleType(name)
    vars(stub).update(attrs)
    return stub


def _load(source, name):
    spec = importlib.util.spec_from_file_location(name, SOURCE / source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _get_num_new_pages(seq_lens, page_size, prefix_lens=None, decode=False):
    assert seq_lens.device.type == "cpu"
    if decode:
        return int((seq_lens % page_size == 1).sum())
    assert prefix_lens is not None and prefix_lens.device.type == "cpu"
    return int(
        (
            (seq_lens + page_size - 1) // page_size
            - (prefix_lens + page_size - 1) // page_size
        ).sum()
    )


class _Pool:
    def register_mapping(self, mapping):
        self.full_to_swa_index_mapping = mapping

    def translate_loc_from_full_to_swa(self, loc):
        return self.full_to_swa_index_mapping[loc.to(torch.int64)]


def _scatter_nd_update_(target, index, updates):
    target[index[:, 0]] = updates


def _load_allocators():
    utils = dict(
        get_num_new_pages=_get_num_new_pages,
        get_bool_env_var=lambda _: False,
        is_hip=lambda: False,
        is_npu=lambda: True,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    name = "sglang.srt.mem_cache.allocator"
    pkg = _stub(name, __path__=[str(SOURCE / "mem_cache" / "allocator")])
    stub_dict = {
        name: pkg,
        "sglang.srt.utils": _stub("sglang.srt.utils", **utils),
        "sglang.srt.utils.common": _stub("sglang.srt.utils.common", **utils),
        "sglang.srt.mem_cache.base_swa_memory_pool": _stub(
            "sglang.srt.mem_cache.base_swa_memory_pool", BaseSWAKVPool=_Pool
        ),
        "sglang.kernels.ops.memory.allocator": _stub(
            "sglang.kernels.ops.memory.allocator",
            NPU_ALLOC_EXTEND_BLOCK_SIZE=128,
            NPU_ALLOC_EXTEND_MAX_BATCH_SIZE=0,  # Force alloc_extend_naive.
            alloc_extend_kernel_npu=None,
            alloc_extend_kernel=None,
            alloc_decode_kernel=None,
        ),
        "torch_npu": _stub("torch_npu", npu_scatter_nd_update_=_scatter_nd_update_),
    }
    with patch.dict(sys.modules, stub_dict):
        for parent in (
            "sglang",
            "sglang.srt",
            "sglang.srt.mem_cache",
            "sglang.srt.hardware_backend",
            "sglang.srt.hardware_backend.npu",
        ):
            path = SOURCE.parents[1].joinpath(*parent.split("."))
            sys.modules[parent] = _stub(parent, __path__=[str(path)])
        _load("mem_cache/allocator/base.py", name + ".base")
        paged = _load("mem_cache/allocator/paged.py", name + ".paged")
        pkg.PagedTokenToKVPoolAllocator = paged.PagedTokenToKVPoolAllocator
        pkg.alloc_extend_naive = paged.alloc_extend_naive
        _load("mem_cache/allocator/token.py", name + ".token")
        _load(
            "hardware_backend/npu/allocator_npu.py",
            "sglang.srt.hardware_backend.npu.allocator_npu",
        )
        return _load("mem_cache/allocator/swa.py", name + ".swa")


def _is_bool_mask(index):
    if isinstance(index, (tuple, list)):
        return any(_is_bool_mask(part) for part in index)
    return isinstance(index, torch.Tensor) and index.dtype == torch.bool


@contextmanager
def _no_sync():
    getitem = torch.Tensor.__getitem__
    setitem = torch.Tensor.__setitem__

    def checked_getitem(tensor, index):
        assert not _is_bool_mask(index), "dynamic boolean indexing during grouped free"
        return getitem(tensor, index)

    def checked_setitem(tensor, index, value):
        assert not _is_bool_mask(
            index
        ), "dynamic boolean assignment during grouped free"
        return setitem(tensor, index, value)

    with (
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Tensor.cpu")),
        patch.object(torch, "unique", side_effect=AssertionError("torch.unique")),
        patch.object(torch.Tensor, "__getitem__", checked_getitem),
        patch.object(torch.Tensor, "__setitem__", checked_setitem),
    ):
        yield


def _tensor(values):
    return torch.tensor(values, dtype=torch.int64, device="cpu")


class _Differential:
    def __init__(self, test, need_sort, full_pages=180, swa_pages=90):
        self.test = test
        pool_cls = test.swa.SWATokenToKVPoolAllocator
        self.allocators = [
            pool_cls(
                full_pages * PAGE,
                swa_pages * PAGE,
                PAGE,
                torch.bfloat16,
                "cpu",
                _Pool(),
                need_sort,
            )
            for _ in range(2)
        ]
        self.old, self.new = self.allocators
        self.new.enable_host_page_reclaim()
        self.rows = [{}, {}]
        self.compare()

    def compare(self, full=False):
        old, new = self.allocators
        for name in ("full_attn_allocator", "swa_attn_allocator"):
            a, b = (getattr(alloc, name) for alloc in self.allocators)
            self.test.assertEqual(a.available_size(), b.available_size(), name)
            torch.testing.assert_close(a.free_pages, b.free_pages, check_dtype=False)
            torch.testing.assert_close(
                a.release_pages, b.release_pages, check_dtype=False
            )
            pages = torch.cat((b.free_pages, b.release_pages)).tolist()
            self.test.assertEqual(len(set(pages)), len(pages), name)
            self.test.assertTrue(all(0 < p <= b.num_pages for p in pages), name)
            queue = b.host_page_queue
            if self.new.host_page_reclaim_active:
                self.test.assertEqual(list(queue.free), b.free_pages.tolist(), name)
                self.test.assertEqual(
                    list(queue.pending), b.release_pages.tolist(), name
                )
                self.test.assertEqual(queue.available, set(pages), name)
            if full:
                self.test.assertEqual(b.available_size(), b.size, name)
        self.test.assertEqual(old.available_size(), new.available_size())
        torch.testing.assert_close(
            old.full_to_swa_index_mapping, new.full_to_swa_index_mapping
        )
        self.test.assertEqual(int(new.full_to_swa_index_mapping[-1]), -1)

    def extend(self, slots, lengths):
        for i, (alloc, rows) in enumerate(zip(self.allocators, self.rows)):
            prefixes = [rows[slot].numel() if slot in rows else 0 for slot in slots]
            last_loc = [int(rows[slot][-1]) if slot in rows else -1 for slot in slots]
            prefix, length = _tensor(prefixes), _tensor(lengths)
            kwargs = {"host_req_slots": tuple(slots)} if i else {}
            slots_tensor = alloc.alloc_extend(
                prefix,
                prefix,
                length,
                length,
                _tensor(last_loc),
                sum(length - prefix).item(),
                **kwargs,
            )
            self.test.assertIsNotNone(slots_tensor)
            begin = 0
            for slot, p, n in zip(slots, prefixes, lengths):
                ext = slots_tensor[begin : begin + n - p]
                rows[slot] = torch.cat((rows[slot], ext)) if p else ext.clone()
                begin += n - p
        for s in slots:
            torch.testing.assert_close(self.rows[0][s], self.rows[1][s])
        self.compare()

    def prealloc_tail(self, slot, length, swa_start):
        for i, (alloc, rows) in enumerate(zip(self.allocators, self.rows)):
            seq_len = _tensor([length])
            kwargs = {"host_req_slots": (slot,)} if i else {}
            rows[slot] = alloc.alloc_extend_swa_tail(
                _tensor([0]),
                _tensor([0]),
                seq_len,
                seq_len,
                _tensor([-1]),
                length,
                length - swa_start,
                **kwargs,
            )
            self.test.assertIsNotNone(rows[slot])
        torch.testing.assert_close(self.rows[0][slot], self.rows[1][slot])
        self.compare()

    def decode(self, slots, *, reference_one_by_one=False):
        for i, (alloc, rows) in enumerate(zip(self.allocators, self.rows)):
            length = _tensor([len(rows[slot]) + 1 for slot in slots])
            last = _tensor([int(rows[slot][-1]) for slot in slots])
            kwargs = {"host_req_slots": tuple(slots)} if i else {}
            if not i and reference_one_by_one:
                new_ids = torch.cat(
                    [
                        alloc.alloc_decode(l[None], l[None], loc[None])
                        for l, loc in zip(length, last)
                    ]
                )
            else:
                new_ids = alloc.alloc_decode(length, length, last, **kwargs)
            self.test.assertIsNotNone(new_ids)
            for j, slot in enumerate(slots):
                rows[slot] = torch.cat((rows[slot], new_ids[j : j + 1]))
        for s in slots:
            torch.testing.assert_close(self.rows[0][s], self.rows[1][s])
        self.compare()

    def free_swa(self, slot, start, end):
        self.old.free_swa(self.rows[0][slot][start:end])
        with _no_sync():
            self.new.free_request_segment(
                self.rows[1][slot][start:end], slot, start, swa_only=True
            )
        self.compare()

    def free_group(self, entries, unknown_slots=()):
        collected = set()
        for alloc, rows in zip(self.allocators, self.rows):
            alloc.free_group_begin()
            for slot, a, b in entries:
                span = rows[slot][a:b]
                if alloc is self.old or slot in unknown_slots:
                    alloc.free(span)
                else:
                    alloc.free_request_segment(span, slot, a)
                collected.add(slot)
            if alloc is self.new:
                for slot in collected:
                    alloc.forget_host_request(slot)
            for slot in collected:
                del rows[slot]
        self.old.free_group_end()
        if unknown_slots:
            self.new.free_group_end()
        else:
            with _no_sync():
                self.new.free_group_end()
        self.compare()

    def free_request(self, slot):
        self.old.free(self.rows[0].pop(slot))
        with _no_sync():
            self.new.free_request_segment(self.rows[1].pop(slot), slot, 0)
            self.new.forget_host_request(slot)
        self.compare()


class TestWelmAsyncKVFreeHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.swa = _load_allocators()

    def test_known_group_releases_unaligned_partial_tail_and_zero_prefix_swa(self):
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                d = _Differential(self, need_sort)
                d.prealloc_tail(1, 16500, 128 * 123)
                d.extend((2, 3, 4), (1, 128, 127))
                d.decode((1, 2, 3, 4))
                d.decode((1, 2, 3, 4))
                d.free_swa(1, 128 * 123, 128 * 124)
                # Two adjacent fragments of a single request share its first page;
                # the group-level dedup matches the reference set semantics.
                d.free_group([(2, 0, 1), (2, 1, None), (4, 0, None), (1, 0, None)])
                d.free_request(3)  # Synchronous API site used during retraction.
                d.compare(full=True)

    def test_decode_scope_refills_returned_pages_under_both_sort_modes(self):
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                d = _Differential(self, need_sort, full_pages=9, swa_pages=7)
                d.extend((1, 2), (129, 129))
                d.free_group([(1, 0, None)])
                d.extend((3,), (PAGE * 4 + 1,))  # Forces merge-and-sort for SWA.
                self.assertEqual(d.new.swa_available_size(), 0)
                d.free_request(2)
                d.free_group([(3, 0, None)])
                d.compare(full=True)

    def test_unknown_index_group_uses_reference_path_and_clear_resets_state(self):
        d = _Differential(self, True)
        d.extend((1, 2), (PAGE + 1, PAGE - 1))
        d.free_group([(1, 0, None), (2, 0, None)], unknown_slots=(2,))
        d.compare(full=True)
        self.assertFalse(d.new.host_page_reclaim_active)
        for a in d.allocators:
            a.clear()
        d.extend((1,), (PAGE + 3,))
        d.free_group([(1, 0, None)])
        d.compare(full=True)

    def test_tail_without_swa_backs_only_full_pages(self):
        d = _Differential(self, False)
        d.prealloc_tail(0, 3 * PAGE, 3 * PAGE)
        self.assertEqual(d.new.swa_available_size(), d.new.size_swa)
        d.free_group([(0, 0, None)])
        d.compare(full=True)

    def test_decode_at_exact_capacity_with_trailing_non_boundary_row(self):
        d = _Differential(self, True, full_pages=3, swa_pages=3)
        d.extend((1, 2), (PAGE, 3))
        # The baseline batched gather indexes one past the final free page for
        # row 2. The original single-row path is a valid reference here.
        d.decode((1, 2), reference_one_by_one=True)
        self.assertEqual(d.new.available_size(), 0)
        d.free_group([(2, 0, None), (1, 0, None)])
        d.compare(full=True)

    def test_resize_discards_stale_rows_and_restores_capacity(self):
        d = _Differential(self, False)
        d.extend((1,), (PAGE + 1,))
        for rows, a in zip(d.rows, d.allocators):
            rows.clear()
            a.resize(
                SimpleNamespace(
                    full_max_total_num_tokens=15 * PAGE,
                    swa_max_total_num_tokens=11 * PAGE,
                )
            )
        d.compare(full=True)
        d.prealloc_tail(1, PAGE * 3 + 1, PAGE * 2)
        d.free_group([(1, 0, None)])
        d.compare(full=True)

    def test_20_waves_64_interleaved_requests_no_page_leaks(self):
        d = _Differential(self, True, full_pages=280, swa_pages=220)
        for wave in range(20):
            with self.subTest(wave=wave):
                slots = list(range(64))
                # Seed four batches, allocating 1–3 pages with distinct offsets.
                for offset in range(0, 64, 16):
                    batch = slots[offset : offset + 16]
                    d.extend(
                        batch,
                        [
                            (1, 126, 127, 128, 129, 254, 257, 263)[(s + wave) % 8]
                            for s in batch
                        ],
                    )
                for step in range(8):
                    d.decode(slots)
                    # Out-of-order finish in groups of 8, with full overlap until
                    # the first group completes and no allocations hidden by clear().
                    done = slots[step::8][:8] if step < 2 else slots[-8:]
                    d.free_group([(slot, 0, None) for slot in done])
                    slots = [slot for slot in slots if slot not in done]
                if slots:
                    d.free_group([(slot, 0, None) for slot in slots])
                d.compare(full=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
