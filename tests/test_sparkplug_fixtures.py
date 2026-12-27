"""Local runner controls. No compiler, Sparkplug checkout or network needed."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_sparkplug_fixtures as runner


class Fixtures(unittest.TestCase):
    def test_selection(self):
        for args in ([], ["k05_router", "k05_router"], ["unknown"],
                     ["--block-order", "descending", "k08_storage"],
                     ["--block-order", "seeded:7", "l1_mma_route"]):
            with self.subTest(args=args):
                p = subprocess.run([sys.executable, "-B", runner.__file__, "--source", ".", *args],
                                   capture_output=True)
                self.assertEqual(p.returncode, 2)
                self.assertNotIn(b"Running ", p.stdout)

    @patch("builtins.print")
    @patch.dict(runner.os.environ, {"SPARKPLUG_EMU_BLOCK_ORDER": "invalid"})
    @patch.object(runner, "stage")
    @patch.object(runner.os, "sched_setaffinity")
    @patch.object(runner.resource, "setrlimit")
    def test_order(self, *_):
        key = "SPARKPLUG_EMU_BLOCK_ORDER"
        for order in (None, "descending", "seeded:0", "seeded:4294967295"):
            args = ["runner", "--source", ".", "k05_router"]
            if order:
                args.extend(["--block-order", order])
            with patch.object(sys, "argv", args), patch.object(runner, "run") as run:
                runner.main()
                run.assert_called_once()
                self.assertEqual(run.call_args.args[2].get(key), order)
        for value in ("reverse", "seeded:", "seeded:-1", "seeded:0x10", "seeded:4294967296"):
            with self.assertRaises(runner.argparse.ArgumentTypeError):
                runner.block_order(value)

    def test_wrong_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            for pair in (["0" * 40, runner.TREE], [runner.COMMIT, "0" * 40]):
                with patch.object(subprocess, "check_output", side_effect=[tmp, "\n".join(pair)]):
                    with self.assertRaisesRegex(ValueError, "expected Sparkplug"):
                        runner.stage(root, root / "dest", {})

    @patch("builtins.print")
    def test_child_result(self, _print):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)):
            script = Path(tmp) / "tests/k06_batch/check.py"
            script.parent.mkdir(parents=True)
            complete = "impulse: MATCH\nwindow: MATCH\nedges: MATCH\n"
            for text, code in [("", 0), (complete, 4), (complete.removesuffix("edges: MATCH\n"), 0), (complete * 2, 0),
                               (complete + "NOT_RUN", 0)]:
                with self.subTest(text=text, code=code):
                    script.write_text(f"print({text!r}); raise SystemExit({code})")
                    with self.assertRaises(RuntimeError):
                        runner.run("k06_batch", tmp, {}, 5)
            script.write_text(f"print({complete!r})")
            runner.run("k06_batch", tmp, {}, 5)

    def test_registry(self):
        names = set("""k05_router k06_batch k06_line k09_gdp k13_head_post
                       k04_e4m3 k06_reduce k06_reduce_fma k07_ring k10_prefill p11_decode k12_smqa
                       k13_screen_rows k13_l1_route k14_weights k14_verify l1_route
                       k08_storage in_range k11_extend l1_mma_route""".split())
        self.assertEqual(set(runner.FIXTURES), names)
        for name, spec in runner.FIXTURES.items():
            with self.subTest(name=name):
                self.assertTrue((ROOT / "tests" / name / spec.script).is_file())
                self.assertEqual(spec.exit_code, 4 if name == "k13_l1_route" else 0)
                with self.assertRaises(RuntimeError):
                    runner.validate(name, spec.exit_code, "")

    @patch("builtins.print")
    def test_missing_binary_and_timeout(self, _):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)):
            script = Path(tmp) / "tests/k14_verify/verify.py"
            script.parent.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                runner.run("k14_verify", tmp, {}, 5)
            script.write_text("import subprocess\ntry: subprocess.run(['./missing-probe'], check=True)\n"
                              "except FileNotFoundError: raise SystemExit(1)\n")
            with self.assertRaisesRegex(RuntimeError, "exited 1"):
                runner.run("k14_verify", tmp, {}, 5)
            script.write_text("import time\ntime.sleep(30)\n")
            with self.assertRaises(subprocess.TimeoutExpired):
                runner.run("k14_verify", tmp, {}, 0.1)
            with self.assertRaises(TimeoutError):
                runner.run("k14_verify", tmp, {}, 0)

    def test_extend_and_mma_results(self):
        extend = [
            "5 source hashes",
            "35 cases x 3 schedules: every byte of sel and the KV images; 47 KV rows stored, 4 declined",
            "24 refusals before a launch", "a launch of another kernel stops",
        ]
        mma = [f"as predicted: {case}, {order}, 6 runs, candidates [1]: equal"
               for case in ("four rows", "one row", "more candidates than blocks", "an infinite scale")
               for order in ("ascending", "descending", "seeded:7")]
        mma.extend(f"as predicted: {case}, seed {seed}: exit -6, cuda_emu: l1_mma_route: REFUSED: reason"
                   for case in ("a head on the 4-bit integer path", "a draft with confidence", "a sampled draft")
                   for seed in range(1, 4))
        mma.extend(["as predicted: scales 16 times larger: no expected bytes, outside domain",
                    "L1 MMA ROUTE MATCHES. Synthetic CPU cases only. No device parity and no production coverage."])
        for name, lines in (("k11_extend", extend), ("l1_mma_route", mma)):
            text = "\n".join(lines)
            runner.validate(name, 0, text)
            with self.assertRaises(RuntimeError):
                runner.validate(name, 4, text)
            for i, line in enumerate(lines):
                with self.subTest(name=name, line=line), self.assertRaises(RuntimeError):
                    runner.validate(name, 0, text.replace(line, lines[i - 1]))

    def test_p11_decode(self):
        spec = runner.FIXTURES["p11_decode"]
        self.assertTrue(spec.git)
        self.assertEqual(len(spec.expected), 7)
        lines = [f"ok {kind} {'a' * 64} as frozen" for kind in ("inputs", "answers")]
        lines += ["ok 6 pinned files, unchanged"] * 2
        lines += ["ok one place for the fault " + name for name in ("early", "swapped", "unfused", "shared")]
        lines += ["ok builds: " + name for name in ("good k10", "good k09", "early k10", "swapped k10",
                                                    "unfused k10", "shared k10", "shared k09")]
        for case in spec.expected:
            lines += [f"ok case {case}: {check}" for check in (
                "one pass leaves K09's bits", "passes of 15, 2, 13 and 1 rows leave K09's bits",
                "a checkpoint only if the pass reaches the grid")]
            distances = "raw=0.007393513534694667 tested=0" if case == spec.expected[-1] else "raw=1e-07 tested=1e-07"
            lines.append(f"case {case}: final state relative L2 {distances}")
            lines.append(f"ok case {case}: the oracle's states to 1.0e-07, reads to 1.0e-07, "
                         "outputs to 1 BF16 step, conv windows exactly")
        lines += ["ok early: only the checkpoint's state differs, and is that of the row before",
                  "ok swapped: in case 1 only the checkpoint's conv window differs",
                  "ok swapped: case 0 cannot find it", "ok unfused: other bits than K09's, and too close to the oracle",
                  "ok shared: K10 and K09 agree to the bit, and only the oracle finds it",
                  "K10 against K09, synthetic, on the CPU. The fused kernel does not run. "
                  "No device parity and no production coverage."]
        text = "\n".join(lines)
        runner.validate("p11_decode", 0, text)
        metric = next(line for line in lines if "final state relative L2" in line)
        for bad in (metric.replace("case 0", "case 1"), metric.replace("tested=1e-07", "tested=nan"),
                    metric + "\n" + metric):
            with self.subTest(metric=bad), self.assertRaises(RuntimeError):
                runner.validate("p11_decode", 0, text.replace(metric, bad))
        for i in range(len(lines)):
            with self.subTest(missing=i), self.assertRaises(RuntimeError):
                runner.validate("p11_decode", 0, "\n".join(lines[:i] + lines[i + 1:]))
        for code, output in [(1, text), (0, text * 2), (0, text.replace("one pass leaves", "FAIL")),
                             (0, text.replace("shared:", "early:")), (0, text.replace("1 BF16", "2 BF16"))]:
            with self.assertRaises(RuntimeError):
                runner.validate("p11_decode", code, output)

    def test_link_gate(self):
        lines = [
            "without nothing: exit 0, missing [] at {}",
            "without SPARKPLUG_EMU_SHORT2: exit 1, missing ['make_short2', 'short2'] at {}",
            "without SPARKPLUG_EMU_SHFL_DOWN_SYNC: exit 1, missing ['__shfl_down_sync'] at {}",
            "without SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR: exit 1, missing ['__syncthreads_or'] at {}",
            "without SPARKPLUG_EMU_ENABLE_DSUB_RN: exit 1, missing ['__dsub_rn'] at {}",
            "K13 with its screen and L1, unresolved: ['spk_linear_launch']",
        ]
        lines.extend(f"5 cases, fill {fill}, seed {seed}: exit 0, 35888 bytes, equal"
                     for fill in ("0xee", "0x11") for seed in range(1, 4))
        for case, reason in [
            ("a draft with confidence", "-6, cuda_emu: k13_l1_route: REFUSED: expf of a draft's confidence (block)"),
            ("a sampled draft", "-6, cuda_emu: k13_l1_route: REFUSED: k_pick_draw (block)"),
            ("a head off the 4-bit integer path", "-6, cuda_emu: l1_route: REFUSED: k_rescore_mma (block)"),
            ("a draft without confidence (full)", "5, k13_l1_route: REFUSED: spk_linear_launch (K03) is not linked"),
            ("a draft without confidence (x)", "0, L1: needs x, the approx scratch, the candidate buffers and an output"),
            ("a draft without confidence (untagged x)", "0, K13 screen: needs x and the step control block"),
        ]:
            lines.extend(f"{case}, seed {seed}: exit {reason}" for seed in range(1, 4))
        marker = "K13 L1 ROUTE MATCHES; K13 LINK OPEN: only spk_linear_launch is missing"
        text = "".join(f"as predicted: {line}\n" for line in lines) + marker + "\n"
        runner.validate("k13_l1_route", 4, text)
        for code, output in [(0, text), (1, text), (4, marker), (4, text * 2), (4, text.replace(marker, "")),
                             (4, text.replace("35888", "0", 1)), (4, text.replace("exit 5", "exit 0", 1)),
                             (4, text.replace("spk_linear_launch", "another_symbol", 1)),
                             (4, text.replace("seed 2", "seed 1", 1))]:
            with self.subTest(code=code, bytes=len(output)), self.assertRaises(RuntimeError):
                runner.validate("k13_l1_route", code, output)

    @patch.object(runner.resource, "setrlimit")
    @patch.object(runner.os, "sched_setaffinity")
    @patch.object(runner, "stage")
    @patch("builtins.print")
    def test_open_link_does_not_pass_or_mask_failure(self, log, *_):
        args = ["runner", "--source", ".", "k13_l1_route", "k14_verify"]
        with patch.object(sys, "argv", args), patch.object(runner, "run", side_effect=[4, 0]) as run:
            self.assertEqual(runner.main(), 4)
            self.assertNotEqual(run.call_args_list[0].args[1], Path.cwd())
            self.assertEqual(run.call_args_list[1].args[1], Path.cwd())
            self.assertNotIn("Passed k13_l1_route", str(log.call_args_list))
        with patch.object(sys, "argv", args), patch.object(runner, "run", side_effect=[4, RuntimeError]):
            with self.assertRaises(RuntimeError):
                runner.main()


if __name__ == "__main__":
    unittest.main()
