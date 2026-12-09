from sglang.srt.hardware_backend.npu.graph_runner.welm_schedule_edges import moe_schedule_edges


def test_two_capture_orders_and_scope_boundaries():
    shared = ["MatMulV3", "SwiGlu", "MatMulV3"]
    routed = ["MoeLowLatencyDispatchV2", "GroupedMatmul", "_welm_swiglu_quant_kernel",
              "GroupedMatmul", "MoeLowLatencyCombineV2"]
    early = ["MoeGatingTopK", *shared, *routed]
    late = [*shared, "MoeGatingTopK", *routed]
    names = [name if name.startswith("_") else f"static_kernel_{name}_deadbeef__kernel0"
             for name in early + late]
    def match(symbols):
        return moe_schedule_edges(symbols, [() for _ in symbols])

    assert match(names) == [(0, 1), (4, 2), (7, 3), (12, 9), (13, 10), (16, 11)]
    assert match(early[3:] + late) == [(9, 6), (10, 7), (13, 8)]
    assert match(early[:-1]) == []
    assert match(["SwiGlu", *early]) == []
    parents = [() for _ in early]
    parents[5], parents[6], parents[7] = (3,), (5,), (6,)
    assert moe_schedule_edges(early, parents) == [(0, 1), (4, 2)]
