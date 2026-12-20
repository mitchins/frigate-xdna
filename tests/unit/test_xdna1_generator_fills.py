"""Behavioural tests for the generator's A-fill selection logic (no toolchain).

unified_gen imports its IRON API at module import; lightweight stubs let the
pure-Python fill-planner helpers run against real LayerSpec/plan schedules.
"""

import importlib
import sys
import types
import unittest
from unittest import mock

from frigate_xdna.backends.xdna1 import plan


def _stub_aie():
    def mk(name, **attrs):
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    class Dummy:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return Dummy()

        def __class_getitem__(cls, item):
            return cls

    def jit(f=None, **_kw):
        return f if f is not None else (lambda g: g)

    tap = type("TAP", (), {"_raw": staticmethod(lambda *a, **k: Dummy())})
    return {
        "aie": mk("aie"),
        "aie.iron": mk(
            "aie.iron", jit=jit, get_current_device=lambda: object(),
            Buffer=Dummy, CompileTime=Dummy, In=Dummy, InOut=Dummy,
            ObjectFifo=Dummy, Program=Dummy, Runtime=Dummy, TaskGroup=Dummy,
            Worker=Dummy, str_to_dtype=lambda s: s,
        ),
        "aie.extras": mk("aie.extras"),
        "aie.extras.types": mk("aie.extras.types"),
        "aie.extras.dialects": mk("aie.extras.dialects", arith=Dummy),
        "aie.helpers": mk("aie.helpers"),
        "aie.helpers.npdtypes": mk(
            "aie.helpers.npdtypes",
            np_ndarray_type_get_dtype=lambda x: None,
            np_ndarray_type_get_shape=lambda x: (),
        ),
        "aie.helpers.taplib": mk("aie.helpers.taplib",
                                 TensorAccessPattern=tap),
        "aie.iron.controlflow": mk(
            "aie.iron.controlflow", else_=Dummy(), if_=Dummy(), range_=range),
        "aie.iron.device": mk("aie.iron.device", from_name=Dummy()),
        "aie.utils": mk("aie.utils"),
        "aie.utils.hostruntime": mk("aie.utils.hostruntime"),
        "aie.utils.hostruntime.argparse": mk(
            "aie.utils.hostruntime.argparse", add_compile_args=lambda p: None),
        "aie.utils.hostruntime.cli": mk(
            "aie.utils.hostruntime.cli", run_design_cli=Dummy()),
    }


class TestGeneratorAFills(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name = "frigate_xdna.backends.xdna1.kernels.unified_gen"
        sys.modules.pop(name, None)
        with mock.patch.dict(sys.modules, _stub_aie()):
            cls.ug = importlib.import_module(name)

    def _spec(self, h=40, n=64, cin=32):
        return plan.LayerSpec("p", h, cin, n, 1, 1, 0, 32, 0, 0, n, 0, 0, n,
                              "shr")

    def test_paired_four_column_fills_and_pass_bounds(self):
        sp = self._spec()
        g, ng, sched, pp = plan.pair_schedule(sp, 64, 32, 4)
        self.assertEqual(pp, [1, 1])
        fills = self.ug._unit_a_fills(
            sp, 64, 4, ng, sched, pp, False, 0, 1, 0)
        self.assertEqual([col for col, _ in fills], [0, 1, 2, 3])
        by_col = dict(fills)
        gr0, _, _, _ = sched[0]
        gr1, _, _, _ = sched[2]
        self.assertEqual(by_col[0], plan.a_walks_half(sp, 64, gr0, 0))
        self.assertEqual(by_col[2], plan.a_walks_half(sp, 64, gr1, 0))
        self.assertEqual(
            [len(w) for _, w in fills], [1, 1, 1, 1])
        # Pass beyond pair_passes yields no fills.
        self.assertEqual(self.ug._unit_a_fills(
            sp, 64, 4, ng, sched, pp, False, 0, 1, 1), [])
        # A pair's shared convolution schedule is identical for both columns.
        self.assertEqual(sched[0][0], sched[1][0])
        self.assertEqual(sched[0][3], sched[1][3])

    def test_batched_fills_trim_pure_spill_half_step(self):
        # Same geometry as the planner spill test: hwp=1640, pair 0 has
        # M-blocks 0,2,4,6 and half 1 of M-block 6 starts at 1664 (spill).
        sp = plan.LayerSpec("p", 40, 32, 64, 1, 1, 0, 32, 0, 0, 64, 0, 0, 64,
                            "shr")
        g, ng, sched, pp = plan.pair_schedule(sp, 64, 32, 4)
        self.assertEqual(ng, 2)
        self.assertEqual(sched[0][3], 4)
        self.assertEqual(sched[2][3], 3)
        fills = self.ug._unit_a_fills(
            sp, 64, 4, ng, sched, pp, True, 0, 4, 0)
        by_col = dict(fills)
        self.assertEqual(sorted(by_col), [0, 1, 2, 3])
        self.assertEqual(by_col[0][0][1][0], 4)  # half 0: all 4 steps
        self.assertEqual(by_col[1][0][1][0], 3)  # half 1: spill step trimmed
        self.assertEqual(by_col[2][0][1][0], 3)  # pair 1: 3 active steps
        self.assertEqual(by_col[3][0][1][0], 3)
        self.assertTrue(plan.half_is_spill(sp, 64, 6, 1))
        self.assertFalse(plan.half_is_spill(sp, 64, 4, 1))

    def test_generic_column_fills_without_pairs(self):
        sp = self._spec()
        for n_cols in (1, 2):
            g, ng, sched, pp = plan.pair_schedule(sp, 64, 32, n_cols)
            fills = self.ug._unit_a_fills(
                sp, 64, n_cols, ng, sched, pp, False, 0, 1, 0)
            self.assertEqual([c for c, _ in fills], list(range(n_cols)))
            for col, walks in fills:
                gr, _, _, _ = sched[col]
                self.assertEqual(walks, plan.a_walks(sp, 64, gr))
            # Beyond the layer's M-blocks: no fills.
            self.assertEqual(self.ug._unit_a_fills(
                sp, 64, n_cols, ng, sched, pp, False, sched[0][3], 1, 0), [])
            # No pass available.
            self.assertEqual(self.ug._unit_a_fills(
                sp, 64, n_cols, ng, sched, [99] * n_cols, False, 0, 1, 100),
                [])

    def test_helper_entry_points_exist(self):
        self.assertTrue(hasattr(self.ug, "_pair_a_fills"))
        self.assertTrue(hasattr(self.ug, "_col_a_fills"))
        self.assertIsInstance(self.ug._pair_a_fills, types.FunctionType)
        self.assertIsInstance(self.ug._col_a_fills, types.FunctionType)


if __name__ == "__main__":
    unittest.main()
