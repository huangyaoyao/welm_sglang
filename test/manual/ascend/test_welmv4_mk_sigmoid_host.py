"""CPU-only launch-contract checks for the contiguous WeLM sigmoid gate."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
import unittest


SOURCE = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/layers/welmv4_npu_op.py"
)


class Tensor:
    def __init__(self, rows, cols, contiguous=True):
        self.shape = (rows, cols)
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous

    def numel(self):
        return self.shape[0] * self.shape[1]

    def stride(self, axis):
        return (self.shape[1], 1)[axis]

    def view(self, rows, remainder):
        assert (rows, remainder) == (self.shape[0], -1)
        return self


class CaptureLaunch:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **options):
            self.calls.append((grid, args, options))

        return launch


def bind_launch(use_mk):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    body = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "_WELM_MK_SIGMOID_BLOCK_BY_ROWS"
                for target in node.targets
            )
        )
        or (
            isinstance(node, ast.FunctionDef)
            and node.name == "inplace_sigmoid_mul_npu"
        )
    ]
    collector = CaptureLaunch()
    namespace = {
        "Optional": Optional,
        "torch": SimpleNamespace(Tensor=Tensor),
        "triton": SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
        "sigmoid_mul_kernel_npu": collector,
        "use_welm_native_triton": lambda: use_mk,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace, collector


class SigmoidLaunchTest(unittest.TestCase):
    def check_launch(self, use_mk, rows, expected_block, override=None):
        namespace, collector = bind_launch(use_mk)
        x, y = Tensor(rows, 1), Tensor(rows, 256)
        if override is None:
            namespace["inplace_sigmoid_mul_npu"](x, y)
        else:
            namespace["inplace_sigmoid_mul_npu"](x, y, BLOCK_SIZE=override)
        options = {"BLOCK_SIZE": expected_block}
        if use_mk:
            options["compile_mode"] = "simd"
        expected_grid = ((rows + expected_block - 1) // expected_block,)
        self.assertEqual(
            collector.calls,
            [(expected_grid, (x, y, rows, 256, 1, 256, 1), options)],
        )

    def test_native_capture_uses_fixed_bucket_blocks_and_explicit_simd(self):
        namespace, _ = bind_launch(True)
        blocks = namespace["_WELM_MK_SIGMOID_BLOCK_BY_ROWS"]
        self.assertEqual(blocks, {24: 32, 48: 16, 96: 8, 192: 16})
        for rows, block in blocks.items():
            with self.subTest(rows=rows):
                self.assertIn(block, (8, 16, 32, 64, 128))
                self.check_launch(True, rows, block)

    def test_normal_launch_keeps_128_without_compiler_option(self):
        for rows in (24, 48, 96, 192):
            with self.subTest(rows=rows):
                self.check_launch(False, rows, 128)

    def test_non_bucket_mk_retains_previous_block_size(self):
        self.check_launch(True, 72, 128)

    def test_explicit_block_still_drives_launch(self):
        for use_mk in (True, False):
            for block in (8, 16, 32, 64, 128):
                with self.subTest(use_mk=use_mk, block=block):
                    self.check_launch(use_mk, 192, block, override=block)

    def test_noncontiguous_or_different_width_is_rejected_before_launch(self):
        namespace, collector = bind_launch(True)
        launch = namespace["inplace_sigmoid_mul_npu"]
        for x, y in (
            (Tensor(48, 1, False), Tensor(48, 256)),
            (Tensor(48, 1), Tensor(48, 256, False)),
            (Tensor(48, 2), Tensor(48, 256)),
            (Tensor(48, 1), Tensor(48, 128)),
        ):
            with self.assertRaises(AssertionError):
                launch(x, y)
        self.assertEqual(collector.calls, [])


if __name__ == "__main__":
    unittest.main()
