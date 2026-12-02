import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import launch_darkroom as launcher


@unittest.skipUnless(shutil.which("git"), "Git is required for launcher tests")
class LauncherUpdates(unittest.TestCase):
    def git(self, path, *args):
        return subprocess.run(
            ["git", "-C", str(path), *args], check=True, capture_output=True, text=True
        ).stdout

    def commit(self, path, message):
        self.git(path, "add", ".")
        self.git(path, "-c", "user.name=Darkroom Test", "-c", "user.email=test@example.com",
                 "commit", "-m", message)

    def test_updates_clean_main_and_preserves_local_edits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            self.git(source, "init", "-b", "main")
            (source / ".gitignore").write_text("outputs/\nvenv/\n")
            (source / "app.py").write_text("# previous", encoding="utf-8")
            self.commit(source, "Previous release")
            local = root / "local"
            self.git(root, "clone", str(source), str(local))
            (local / "outputs").mkdir()
            (local / "outputs" / "image.png").write_bytes(b"sample output")
            (source / "app.py").write_text("# new", encoding="utf-8")
            self.commit(source, "New release")

            with patch.object(launcher, "ROOT", local):
                self.assertEqual(launcher.update(), "Starting Darkroom.")
                self.assertEqual((local / "app.py").read_text(), "# new")
                self.assertEqual((local / "outputs" / "image.png").read_bytes(), b"sample output")

                (local / "app.py").write_text("# local edits", encoding="utf-8")
                self.assertIn("Local changes", launcher.update())
                self.assertEqual((local / "app.py").read_text(), "# local edits")
