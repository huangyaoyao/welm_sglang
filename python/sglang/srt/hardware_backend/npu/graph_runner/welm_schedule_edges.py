"""WeLM decode placement hints, expressed in scope-local captured operator IDs."""


import logging

logger = logging.getLogger(__name__)


def moe_schedule_edges(kernel_names, dependencies):
    """Place independent shared-expert tiles after their routed scheduling anchors."""
    parents = [set(row) for row in dependencies]

    def register(source, target):
        # A variant may reuse storage and genuinely order the target before the source.
        pending = [source]
        seen = set()
        while pending:
            op = pending.pop()
            if op == target:
                logger.info("Skipping WeLM schedule edge %d -> %d due to an existing path", source, target)
                return
            if op not in seen:
                seen.add(op)
                pending.extend(parents[op])
        parents[target].add(source)
        edges.append((source, target))

    names = [name.removeprefix("static_kernel_").split("_", 1)[0]
             if name.startswith("static_kernel_") else name for name in kernel_names]
    edges = []
    start = 0
    for combine, name in enumerate(names):
        if name != "MoeLowLatencyCombineV2":
            continue
        layer = names[start:combine]
        base = start
        start = combine + 1
        if layer.count("SwiGlu") != 1 or layer.count("MoeLowLatencyDispatchV2") != 1:
            continue
        shared = layer.index("SwiGlu")
        dispatch = layer.index("MoeLowLatencyDispatchV2")
        if shared < 1 or layer[shared - 1 : shared + 2] != ["MatMulV3", "SwiGlu", "MatMulV3"]:
            continue
        if shared + 1 >= dispatch or layer[:dispatch].count("MoeGatingTopK") != 1:
            continue
        grouped = [i for i in range(dispatch + 1, len(layer)) if layer[i] == "GroupedMatmul"]
        if len(grouped) != 2 or "_welm_swiglu_quant_kernel" not in layer[grouped[0] + 1 : grouped[1]]:
            continue
        register(base + layer.index("MoeGatingTopK"), base + shared - 1)
        register(base + dispatch, base + shared)
        register(base + grouped[1], base + shared + 1)
    logger.info("Registered %d WeLM schedule-only edges in %d operators", len(edges), len(names))
    return edges
