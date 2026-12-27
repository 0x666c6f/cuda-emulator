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
        for args in ([], ["k05_router", "k05_router"], ["unknown"]):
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


if __name__ == "__main__":
    unittest.main()
