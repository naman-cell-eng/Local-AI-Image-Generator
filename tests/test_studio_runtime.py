import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import studio_runtime as runtime


class StudioRuntime(unittest.TestCase):
    def test_healthy_python_is_kept(self):
        with patch.object(runtime, "check_runtime"), patch.object(runtime.subprocess, "run") as run:
            runtime.ensure_runtime("studio_server.py")
            run.assert_not_called()

    @patch.object(runtime, "check_runtime", side_effect=ModuleNotFoundError("No module named 'torch'"))
    @patch.object(Path, "is_file", return_value=True)
    @patch.object(runtime.subprocess, "run")
    def test_fallback_checks_both_environments(self, run, *_):
        run.side_effect = [runtime.subprocess.CompletedProcess([], n) for n in (72, 0)]
        with patch.object(sys, "executable", "/other/python"), self.assertRaises(SystemExit) as error:
            runtime.ensure_runtime("studio_server.py")
        self.assertEqual(error.exception.code, 0)
        self.assertEqual([Path(c.args[0][0]).parent.parent.name for c in run.call_args_list],
                         ["venv", ".venv"])
        self.assertTrue(all(c.args[0][-1] == "--studio-child" for c in run.call_args_list))

    def test_child_does_not_relaunch(self):
        with patch.object(sys, "argv", ["studio_server.py", "--studio-child"]), \
             patch.object(runtime, "check_runtime", side_effect=RuntimeError("No CUDA")), \
             patch.object(runtime.subprocess, "run") as run, self.assertRaises(SystemExit) as error:
            runtime.ensure_runtime("studio_server.py")
        self.assertEqual(error.exception.code, 72)
        run.assert_not_called()

    def test_missing_runtime_shows_recovery_command(self):
        with patch.object(Path, "is_file", return_value=False), \
             patch.object(runtime, "check_runtime", side_effect=ImportError("torch")), \
             self.assertRaisesRegex(SystemExit, "studio_server.py"):
            runtime.ensure_runtime("studio_server.py")

    def test_check_only_is_preserved_on_fallback(self):
        with patch.object(sys, "argv", ["studio_server.py", "--check"]), \
             patch.object(runtime, "check_runtime", side_effect=ImportError("torch")), \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(runtime.subprocess, "run") as run, self.assertRaises(SystemExit):
            run.return_value.returncode = 0
            runtime.ensure_runtime("studio_server.py")
        self.assertIn("--check", run.call_args.args[0])
