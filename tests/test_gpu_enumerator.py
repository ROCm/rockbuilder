import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lib_python.utils as utils


class InstalledGpuEnumeratorTest(unittest.TestCase):
    def test_sdk_enumerator_runs_without_sdk_on_path(self):
        with tempfile.TemporaryDirectory() as directory:
            sdk_bin = Path(directory) / "SDK with spaces" / "bin"
            sdk_bin.mkdir(parents=True)
            enumerator = sdk_bin / "rocm_agent_enumerator"
            enumerator.write_text("#!/bin/sh\nprintf 'gfx1201\\ngfx1201\\n'\n")
            enumerator.chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
                targets = utils.get_installed_gpu_list_str(sdk_bin)
        self.assertEqual(targets, "gfx1201")

    def test_relative_sdk_directory_resolves_before_chdir(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            sdk_bin = Path(directory) / "bin"
            sdk_bin.mkdir()
            enumerator = sdk_bin / "rocm_agent_enumerator"
            enumerator.write_text("#!/bin/sh\nprintf 'gfx1201\\n'\n")
            enumerator.chmod(0o755)
            relative_bin = sdk_bin.relative_to(Path.cwd())
            with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
                targets = utils.get_installed_gpu_list_str(relative_bin)
        self.assertEqual(targets, "gfx1201")
