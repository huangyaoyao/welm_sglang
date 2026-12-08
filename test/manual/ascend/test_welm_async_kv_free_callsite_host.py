"""Run the production KV-reclaim call sites without importing Torch or NPU."""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, call, patch

SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"


def load_callsite(path, name, namespace, cls=None):
    module = ast.parse((SRT / path).read_text())
    body = module.body
    if cls:
        body = next(node.body for node in body if getattr(node, "name", None) == cls)
    function = next(node for node in body if getattr(node, "name", None) == name)
    source = "from __future__ import annotations\n" + ast.unparse(function)
    exec(compile(source, str(SRT / path), "exec"), namespace)
    return namespace[name]


class TestWelmHostPageReclaimCallSites(unittest.TestCase):
    def test_enable_only_for_exact_welm_overlap_cache_and_allocator(self):
        class SWAChunkCache:
            pass

        class SWATokenToKVPoolAllocator:
            page_size = 128

            def __init__(self):
                self.enable_host_page_reclaim = Mock()

        fake_modules = {}
        for module_name, cls in (
            ("sglang.srt.mem_cache.chunk_cache", SWAChunkCache),
            ("sglang.srt.mem_cache.allocator.swa", SWATokenToKVPoolAllocator),
        ):
            module = fake_modules[module_name] = ModuleType(module_name)
            setattr(module, cls.__name__, cls)
        mode = NS(NULL="null", DECODE="decode", PREFILL="prefill")
        ns = dict(
            _is_npu=True,
            DisaggregationMode=mode,
            envs=NS(SGLANG_ENABLE_OVERLAP_PLAN_STREAM=NS(get=lambda: False)),
            logger=Mock(),
        )
        enable = load_callsite(
            "managers/scheduler.py",
            "_maybe_enable_welm_host_page_reclaim",
            ns,
            "Scheduler",
        )
        scheduler = NS(
            server_args=NS(
                model_execution_backend="megakernel-native",
                enable_two_batch_overlap=False,
                enable_torch_compile=False,
                enable_streaming_session=False,
            ),
            model_worker=NS(war_fastpath_runner=NS(war_required_for_welm=True)),
            model_config=NS(is_encoder_decoder=False),
            enable_overlap=True,
            enable_pdmux=False,
            ps=NS(dcp_size=1, attn_cp_size=1),
            disaggregation_mode=mode.DECODE,
            decode_offload_manager=None,
            enable_hisparse=False,
            enable_unified_memory=False,
            enable_hierarchical_cache=False,
            enable_session_radix_cache=False,
            dllm_config=None,
            tree_cache=SWAChunkCache(),
            token_to_kv_pool_allocator=SWATokenToKVPoolAllocator(),
        )
        activation = scheduler.token_to_kv_pool_allocator.enable_host_page_reclaim
        with patch.dict(sys.modules, fake_modules):
            for service_mode in (mode.DECODE, mode.NULL):
                with patch.object(scheduler, "disaggregation_mode", service_mode):
                    enable(scheduler)
            self.assertEqual(activation.call_count, 2)
            for obj, key, value in (
                (scheduler.server_args, "model_execution_backend", "native"),
                (scheduler, "enable_overlap", False),
                (scheduler, "disaggregation_mode", mode.PREFILL),
                (scheduler, "tree_cache", object()),
                (scheduler, "dllm_config", object()),
                (scheduler, "decode_offload_manager", object()),
                (scheduler.ps, "dcp_size", 2),
                (scheduler.token_to_kv_pool_allocator, "page_size", 1),
            ):
                with patch.object(obj, key, value):
                    enable(scheduler)
            with patch.dict(ns, _is_npu=False):
                enable(scheduler)
        self.assertEqual(activation.call_count, 2)

    def test_release_keeps_tail_alignment_and_forgets_before_slot_reuse(self):
        raw = range(512)
        ns = dict(
            get_spec=lambda: NS(speculative_algorithm=None),
            get_serving=lambda: NS(strip_thinking_cache=True),
            ceil_align=lambda n, p: -(-n // p) * p,
            HybridReqToTokenPool=type("HybridReqToTokenPool", (), {}),
        )
        load_callsite("mem_cache/common.py", "_release_overallocated_kv_indices", ns)
        release = load_callsite("mem_cache/common.py", "release_kv_cache", ns)
        finished = load_callsite(
            "mem_cache/chunk_cache.py", "cache_finished_req", {}, "ChunkCache"
        )
        for active in (True, False):
            with self.subTest(active=active):
                calls = Mock()
                allocator = calls.allocator
                allocator.host_page_reclaim_active = active
                allocator.page_size = 128

                # Both the tuple-indexed row slice and nested row index resolve
                # to the correct original view shape.
                def read(key):
                    return raw[key[1]] if isinstance(key, tuple) else raw

                req_to_token = type("Rows", (), {"__getitem__": lambda _, k: read(k)})()
                tree = NS(
                    token_to_kv_pool_allocator=allocator,
                    req_to_token_pool=NS(
                        req_to_token=req_to_token, free=calls.slot_free
                    ),
                )
                tree.cache_finished_req = finished.__get__(tree)
                req = NS(
                    req_pool_idx=7,
                    kv=NS(kv_allocated_len=385),
                    cache_protected_len=128,
                    effective_kv_committed_len=lambda: 130,
                )
                release(req, tree)
                self.assertEqual(
                    calls.mock_calls,
                    (
                        [
                            call.allocator.free_request_segment(raw[128:130], 7, 128),
                            call.allocator.free_request_segment(raw[256:385], 7, 256),
                            call.allocator.forget_host_request(7),
                        ]
                        if active
                        else [
                            call.allocator.free(raw[128:130]),
                            call.allocator.free_segment(raw[256:385], start_pos=256),
                        ]
                    )
                    + [call.slot_free(req)],
                )
                self.assertIsNone(req.kv)

    def test_out_of_window_reclaim_is_swa_only(self):
        reclaim = load_callsite(
            "mem_cache/common.py",
            "free_swa_out_of_window_slots",
            dict(maybe_evict_dsv4_state_on_swa=Mock()),
        )
        raw = range(512)
        rows = type("Rows", (), {"__getitem__": lambda _, key: raw[key[1]]})()
        for active in (True, False):
            alloc = Mock()
            alloc.host_page_reclaim_active = active
            req = NS(
                cache_protected_len=0,
                req_pool_idx=7,
                kv=NS(swa_evicted_seqlen=128),
            )
            reclaim(
                req,
                450,
                sliding_window_size=128,
                page_size=128,
                req_to_token_pool=NS(req_to_token=rows),
                token_to_kv_pool_allocator=alloc,
                is_chunk_cache=True,
            )
            self.assertEqual(
                alloc.mock_calls,
                (
                    [call.free_request_segment(raw[128:256], 7, 128, swa_only=True)]
                    if active
                    else [call.free_swa(raw[128:256])]
                ),
            )
            self.assertEqual(req.kv.swa_evicted_seqlen, 256)

    def test_decode_extend_and_pd_preallocation_pass_only_known_request_slots(self):
        alloc = NS(
            page_size=128,
            device="test",
            alloc_extend=Mock(),
            alloc_extend_swa_tail=Mock(),
            alloc_decode=Mock(),
        )
        tree = NS(token_to_kv_pool_allocator=alloc)
        batch = NS(
            reqs=[NS(req_pool_idx=3), NS(req_pool_idx=7)],
            is_dllm=lambda: False,
            model_config=NS(is_encoder_decoder=False),
        )
        ns = dict(evict_from_tree_cache=lambda *_: None)
        extend = load_callsite(
            "mem_cache/allocation.py", "alloc_paged_token_slots_extend", ns
        )
        decode = load_callsite(
            "mem_cache/allocation.py", "alloc_paged_token_slots_decode", ns
        )
        prealloc = load_callsite(
            "disaggregation/decode.py",
            "alloc_for_decode_prealloc",
            dict(ReqKvInfo=NS, torch=NS(int64="int64", tensor=lambda x, **_: x)),
        )
        for active in (True, False):
            alloc.host_page_reclaim_active = active
            extend(tree, [0, 0], [0, 0], [3, 3], [3, 3], [-1, -1], 6, batch=batch)
            decode(tree, [4, 4], [4, 4], [130, 131], batch=batch)
            self.assertEqual(
                alloc.alloc_extend.call_args.kwargs,
                {"host_req_slots": (3, 7)} if active else {},
            )
            self.assertEqual(
                alloc.alloc_decode.call_args.kwargs,
                {"host_req_slots": (3, 7)} if active else {},
            )
            for tail in (True, False):
                prealloc(
                    alloc,
                    req=NS(req_pool_idx=5, kv=None),
                    fill_len=16500,
                    delta_len=16500,
                    prefix_len=0,
                    total_prefix_len=0,
                    prefix_indices=None,
                    uses_swa_tail=tail,
                    swa_tail_len=116,
                )
                method = alloc.alloc_extend_swa_tail if tail else alloc.alloc_extend
                self.assertEqual(
                    method.call_args.kwargs.get("host_req_slots"),
                    (5,) if active else None,
                )
        alloc.host_page_reclaim_active = True
        decode(tree, [4, 4], [4, 4], [130, 131], token_per_req=2, batch=batch)
        self.assertNotIn("host_req_slots", alloc.alloc_decode.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
