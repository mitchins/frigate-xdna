"""The static stream checker must not pass what it has not shown to be safe."""
import os
import sys
import tempfile
import unittest
from unittest import mock

_TOOLS = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "xdna1")
sys.path.insert(0, _TOOLS)
import check_stream  # noqa: E402

from frigate_xdna.backends.xdna1 import plan  # noqa: E402


def _push(n, ch, length, col=0):
    return (f"%{n} = aiex.dma_configure_task_for @{ch}_L3L2_{col} {{\n"
            f"  aie.dma_bd(len = {length})\n  aie.end\n}}\n"
            f"aiex.dma_start_task(%{n})\n")


def _await(n):
    return f"aiex.dma_await_task(%{n})\n"


class TestCheckStream(unittest.TestCase):
    def _errors(self, pushes):
        """Header B tile, `pushes` of layer tasks, then await the C drains."""
        text = "aie.runtime_sequence\n" + _push(0, "B", 1024) + _await(0)
        drains = []
        for i, ch in enumerate(pushes, 1):
            text += _push(i, ch, 8192)
            if ch == "C":
                drains.append(i)
        text += "".join(_await(n) for n in drains)
        path = os.path.join(tempfile.mkdtemp(), "stream.mlir")
        with open(path, "w") as f:
            f.write(text)
        return check_stream.check(path)[1]

    def test_a_blocked_push_needs_both_inputs_of_the_oldest_drain(self):
        self.assertEqual(self._errors("CBACCCCBA"), [])
        # the oldest drain has no A when the queue fills: the push never returns
        self.assertEqual(self._errors("CBCCCCA")[0], "layer seq col 0: C push blocks")

    def test_a_drain_cannot_be_awaited_before_its_inputs_are_queued(self):
        self.assertEqual(self._errors("CBA"), [])
        self.assertEqual(self._errors("CB"),
                         ["col 0: C await before its inputs are queued"])

    def test_a_paired_drain_needs_both_a_shims_in_a_real_stream(self):
        for col in (0, 2):
            shims = (col, col + 1)
            for fed, want in (
                (shims, []),
                (shims[:1], [f"col {col}: C await before its inputs are queued"]),
            ):
                text = (
                    "aie.objectfifo @A_L3L2_0\naie.objectfifo @A_L2L1_p0_r0\n"
                    "aie.runtime_sequence\n"
                    + _push(0, "B", 1024, col) + _await(0)
                    + _push(1, "C", 8192, col) + _push(2, "B", 8192, col)
                    + "".join(_push(3 + s, "A", 8192, s) for s in fed)
                    + _await(1)
                )
                path = os.path.join(tempfile.mkdtemp(), "stream.mlir")
                with open(path, "w") as f:
                    f.write(text)
                self.assertEqual(check_stream.check(path)[1], want)

    def test_an_a_fill_can_be_awaited_only_behind_its_weights(self):
        header = "aie.runtime_sequence\n" + _push(0, "B", 1024) + _await(0)
        early = ["A shim 0: await before the step's B fill"]
        for order, want in (("CB", []), ("C", early)):
            text = header + "".join(
                _push(i, ch, 8192) for i, ch in enumerate(order + "A", 1))
            text += _await(len(order) + 1)
            path = os.path.join(tempfile.mkdtemp(), "stream.mlir")
            with open(path, "w") as f:
                f.write(text)
            errors = check_stream.check(path)[1]
            self.assertEqual([e for e in errors if e.startswith("A shim")], want)

    def test_a_paired_column_needs_both_a_shims(self):
        half, both = {"B": 1, "A_from": {0}}, {"B": 1, "A_from": {0, 1}}
        self.assertFalse(check_stream._fed(half, 0, True))
        self.assertTrue(check_stream._fed(both, 0, True))
        self.assertTrue(check_stream._fed(half, 0, False))

    def _run(self, text, **kw):
        path = os.path.join(tempfile.mkdtemp(), "stream.mlir")
        with open(path, "w") as f:
            f.write(text)
        return check_stream.check(path, **kw)[1]

    def test_one_drain_awaited_twice_does_not_retire_its_neighbour(self):
        text = (
            "aie.runtime_sequence\n" + _push(0, "B", 1024) + _await(0)
            + _push(1, "C", 8192) + _push(2, "C", 8192) + _push(3, "B", 8192)
            + _push(4, "A", 8192) + _await(1) + _await(1)
        )
        self.assertEqual(
            self._run(text),
            ["col 0: C task %1 awaited twice", "col 0: 1 unawaited C steps at end"
             " of stream"],
        )

    def test_the_column_count_comes_from_the_compiled_topology(self):
        # real streams name some columns only by their shim allocation
        two = ("aie.objectfifo @C_L2L3_0\n"
               "aie.shim_dma_allocation @C_L2L3_1__shim_alloc\n")
        heads = "".join(_push(c, "B", 1024, c) + _await(c) for c in range(2))
        errors = self._run(two + "aie.runtime_sequence\n" + heads, seg=(0, 1))
        self.assertEqual([e for e in errors if "header" in e], [])

    def test_a_drain_needs_the_whole_input_of_its_output_unit(self):
        spec = plan.LayerSpec("p", 8, 32, 32, 1, 0, 0, 32, 0, 0, 32, 0, 0, 32, "shr")
        needs = check_stream._input_needs([spec], 4, False)
        c_end, a_need, b_need = needs[0][0]
        sent_b = {0: b_need}
        short = check_stream._short_of_input
        self.assertIsNone(short(needs, 0, c_end, {0: a_need}, sent_b, False))
        self.assertIn("A elems from shim 0",
                      short(needs, 0, c_end, {0: a_need - 1}, sent_b, False))
        self.assertIn("B elems",
                      short(needs, 0, c_end, {0: a_need}, {0: b_need - 1}, False))
        self.assertIn("more than the plan",
                      short(needs, 0, 10**12, {0: a_need}, sent_b, False))

    def test_every_segment_of_the_plan_must_have_a_stream(self):
        work = tempfile.mkdtemp()
        prj = os.path.join(work, "seg0_1", "design.prj")
        os.makedirs(prj)
        open(os.path.join(prj, "input_with_addresses.mlir"), "w").close()
        plan = mock.Mock(segments=[(0, 1), (1, 2)], layers=[])
        with mock.patch.object(check_stream, "_load_plan", return_value=plan), \
                mock.patch.object(check_stream, "check", return_value=(0, [])):
            with self.assertRaisesRegex(SystemExit, "1, 2"):
                check_stream.main(work, "model.onnx")

    def test_a_work_dir_without_streams_is_an_error(self):
        work = tempfile.mkdtemp()
        os.makedirs(os.path.join(work, "seg0_1"))
        with self.assertRaises(SystemExit):
            check_stream.main(work)


if __name__ == "__main__":
    unittest.main()
