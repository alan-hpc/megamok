"""Verify wheel provenance without Torch or CUDA."""

import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch


build_info = runpy.run_path(str(Path(__file__).resolve().parents[2] / "build_metadata.py"))["build_info"]


class BuildMetadataTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        for key in ("MEGAMOK_BUILD_COMMIT", "MEGAMOK_BUILD_DIRTY"):
            os.environ.pop(key, None)
        self.git("init", "-q")
        self.git("config", "user.name", "Build test")
        self.git("config", "user.email", "build@example.invalid")
        (self.root / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n')
        (self.root / "build.sh").write_text("original\n")
        self.git("add", ".")
        self.git("commit", "-qm", "Initial build inputs")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def test_clean_checkout_records_full_commit(self):
        info = build_info(self.root)
        self.assertEqual(info["git_commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(info["version"], "0.1.0")
        self.assertFalse(info["git_dirty"])

    def test_dirty_inputs_change_source_digest(self):
        clean = build_info(self.root)
        (self.root / "build.sh").write_text("changed\n")
        dirty = build_info(self.root)
        self.assertTrue(dirty["git_dirty"])
        self.assertEqual(dirty["git_commit"], clean["git_commit"])
        self.assertNotEqual(dirty["source_sha256"], clean["source_sha256"])

    def test_untracked_inputs_count_but_unrelated_files_do_not(self):
        clean = build_info(self.root)
        (self.root / "third_party").mkdir()
        (self.root / "third_party/unused").write_text("not shipped")
        self.assertEqual(build_info(self.root), clean)
        (self.root / "mok").mkdir()
        (self.root / "mok/__init__.py").write_text("# shipped\n")
        self.assertTrue(build_info(self.root)["git_dirty"])

    def test_exported_sources_require_explicit_provenance(self):
        self.git("update-ref", "-d", "HEAD")
        with self.assertRaises(RuntimeError):
            build_info(self.root)
        os.environ.update(MEGAMOK_BUILD_COMMIT="a" * 40, MEGAMOK_BUILD_DIRTY="0")
        self.assertEqual(build_info(self.root)["git_commit"], "a" * 40)
        os.environ["MEGAMOK_BUILD_COMMIT"] = "short"
        with self.assertRaises(ValueError):
            build_info(self.root)


if __name__ == "__main__":
    unittest.main()
