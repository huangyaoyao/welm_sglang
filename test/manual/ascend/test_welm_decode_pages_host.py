"""Run the production Triton index/branch AST as scalar/vector CPU expressions."""

import ast
import builtins
import operator
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


def cdiv(x, y):
    return (x + y - 1) // y


def scalar_range(*args):
    return (torch.tensor(x, dtype=torch.int32) for x in builtins.range(*map(operator.index, args)))


class Pointer:
    def __init__(self, name, data, calls, writes, offset=0):
        self.name, self.data, self.calls, self.writes, self.offset = name, data, calls, writes, offset

    def __add__(self, offset):
        return Pointer(self.name, self.data, self.calls, self.writes, self.offset + offset)


def load(ptr):
    ptr.calls[ptr.name] = ptr.calls.get(ptr.name, 0) + 1
    assert torch.as_tensor(ptr.offset).min() >= 0
    return ptr.data[ptr.offset]


def store(ptr, values, *, mask):
    sel = ptr.offset[mask].long()
    ptr.writes[sel] += 1
    ptr.data[sel] = values[mask].to(ptr.data.dtype)


def _page_number(location, page_size):
    # CPU model of the frozen MK helper (floor, not truncation).
    return location // page_size


def implementation():
    src = Path(__file__).resolve().parents[3] / (
        'python/sglang/srt/hardware_backend/npu/graph_runner/welm_decode_inputs.py'
    )
    tree = ast.parse(src.read_text())
    names = {'_decode_page_lanes', '_gather_decode_pages', '_decode_pages_child'}
    nodes = [node for node in tree.body if getattr(node, 'name', None) in names]
    assert {node.name for node in nodes} == names
    for node in nodes:
        node.decorator_list = []
    env = dict(
        tl=SimpleNamespace(
            constexpr=int, int64=torch.int64, cdiv=cdiv, arange=torch.arange,
            where=torch.where, full=lambda shape, value, dtype: torch.full(shape, value, dtype=dtype),
            load=load, store=store,
            minimum=lambda x, y: torch.minimum(x, torch.as_tensor(y)),
        ),
        triton=SimpleNamespace(cdiv=cdiv, next_power_of_2=lambda x: 1 << (x - 1).bit_length()),
        _page_number=_page_number,
        range=scalar_range,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(src), 'exec'), env)
    return env['_decode_page_lanes'], env['_decode_pages_child']


class DecodePagesHost(unittest.TestCase):
    def test_tiling_production_shapes(self):
        choose, _ = implementation()
        for vectors in (56, 64):
            for b, lanes, blocks in ((1, 16, 9), (2, 16, 18), (4, 16, 36), (8, 32, 36)):
                with self.subTest(vectors=vectors, bucket=b):
                    self.assertEqual(choose(b, 144, vectors), lanes)
                    self.assertEqual(cdiv(b * 144, lanes), blocks)

    def test_alignment_bounds_and_legacy_fallback(self):
        choose, _ = implementation()
        for columns in (1, 7, 8, 16, 31, 64, 127, 144, 255, 289, 1024):
            for rows in (1, 2, 3, 7, 8, 16, 33):
                old = max(8, min(512, 1 << (columns - 1).bit_length()))
                slots = 1 << (rows - 1).bit_length()
                lanes = choose(rows, columns, 56)
                self.assertEqual(lanes % 8, 0)
                self.assertLessEqual(lanes, old)
                self.assertEqual(choose(rows, columns, 0), old)
                self.assertGreaterEqual(lanes, min(slots, old))

    def run_geometry(self, lengths, columns, page, lanes, context=None):
        _, kernel = implementation()
        rows, stride, mapsize = len(lengths), context or columns * page + 3, 4096
        slots = min(lanes, 1 << (rows - 1).bit_length())
        ids = list(range(rows, 0, -1))
        writeslots = [-1 if i % 2 else i * 123 for i in range(rows)]
        request_map = [(p * 17 + 8) % (mapsize - 11) - 4 for p in range((rows + 1) * stride)]
        mapping = [(p * 39 + 5) % (mapsize - 9) - 7 for p in range(mapsize)]
        request_map[rows * stride] = -1
        mapping[-1] = -page - 3
        arrays = [torch.tensor(t, dtype=torch.int64) for t in (request_map, ids, lengths, writeslots, mapping)]
        arrays.extend(torch.full((n,), -777, dtype=torch.int32) for n in (rows * columns, rows * columns, rows))
        calls = {}
        counts = [torch.zeros_like(t) for t in arrays]
        ptr = [Pointer(name, t, calls, writes) for name, t, writes in zip('map req len slot translate full swa loc'.split(), arrays, counts)]
        tiles = cdiv(rows * columns, lanes)
        for tile in range(min(56, tiles)):
            kernel(*ptr, stride, stride, mapsize, rows, columns, page, lanes, slots, tile, min(56, tiles))
        expect_full, expect_swa = [], []
        for rid, length in zip(ids, lengths):
            for c in range(columns):
                if c * page < min(stride, length):
                    loc = request_map[rid * stride + c * page]
                    expect_full.append(loc // page)
                    expect_swa.append(mapping[loc] // page)
                else:
                    expect_full.append(0)
                    expect_swa.append(0)
        expect_slots = [mapping[slot] if len_ > 0 else 0 for slot, len_ in zip(writeslots, lengths)]
        for actual, expected, written in zip(arrays[5:], (expect_full, expect_swa, expect_slots), counts[5:]):
            self.assertEqual(actual.tolist(), expected)
            self.assertTrue(bool((written == 1).all()))
        return calls

    def test_archived_geometry_tail_and_negative_sentinels(self):
        for b in (1, 2, 4, 8):
            for lanes in (16, 32, 64, 128, 256, 512):
                with self.subTest(bucket=b, lanes=lanes):
                    self.run_geometry(([16518, 100, 0, 128] * 2)[:b], 144, 128, lanes, 18436)

    def test_aligned_empty_rows_never_read_request_map(self):
        calls = self.run_geometry([0, 0, 0, 0], 64, 128, 16)
        self.assertNotIn('map', calls)
        self.assertNotIn('req', calls)

    def test_tail_padding_and_context_limit(self):
        self.run_geometry([12030, 0, 129], 29, 128, 16, context=257)
        self.run_geometry([0, 100, 0], 1, 64, 8)


if __name__ == '__main__':
    unittest.main()
