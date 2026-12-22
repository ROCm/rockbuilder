import os
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lib_python.rcb_constants as rcb_const
from lib_python.package_artifacts import installed_wheel, recipe_directory
from lib_python.repo_management import RockProjectRepo
from lib_python.repo_management import get_gpu_artifact_id
from lib_python.repo_management import get_sdk_dir_name
from lib_python.repo_management import get_wheel_install_base_dir


class WheelArtifactPathTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_rocm_home(
        self,
        version="10.1.0",
        name="rocm_dev_10_1_0_4144ab3",
    ):
        rocm_home = self.temp_path / name
        version_file = rocm_home / ".info" / "version"
        version_file.parent.mkdir(parents=True)
        version_file.write_text(version + "\n", encoding="utf-8")
        return rocm_home

    def test_sdk_dir_name_matches_resolved_install_directory_name(self):
        rocm_home = self.create_rocm_home()

        self.assertEqual(
            get_sdk_dir_name(rocm_home),
            "rocm_dev_10_1_0_4144ab3",
        )

    def test_sdk_dir_name_does_not_require_installed_version_metadata(self):
        rocm_home = self.temp_path / "rocm_10_0_0"
        rocm_home.mkdir()

        self.assertEqual(
            get_sdk_dir_name(rocm_home),
            "rocm_10_0_0",
        )

    def test_sdk_dir_name_sanitizes_install_directory_name(self):
        rocm_home = self.create_rocm_home(
            name="rocm dev 10_2_0+abc",
        )

        self.assertEqual(
            get_sdk_dir_name(rocm_home),
            "rocm_dev_10_2_0plusabc",
        )

    def test_sdk_dir_name_supports_builds_without_rocm(self):
        self.assertEqual(
            get_sdk_dir_name(None),
            "no_rocm_sdk",
        )

    def test_gpu_id_is_sorted_unique_and_filesystem_safe(self):
        gpu_targets = (
            "gfx942;gfx90a:xnack+;gfx90a:xnack-;gfx942"
        )

        self.assertEqual(
            get_gpu_artifact_id(gpu_targets),
            "gfx90a_xnackminus_gfx90a_xnackplus_gfx942",
        )

    def test_gpu_id_handles_missing_targets(self):
        self.assertEqual(get_gpu_artifact_id(None), "cpu")
        self.assertEqual(get_gpu_artifact_id(""), "cpu")

    def test_wheel_sdk_versions_have_separate_output_roots(self):
        sdk = self.temp_path / "_rocm_sdk_devel"
        first = get_wheel_install_base_dir(self.temp_path, sdk, "gfx90a", "10.4.0+aaa")
        second = get_wheel_install_base_dir(self.temp_path, sdk, "gfx90a", "10.4.0+bbb")
        self.assertNotEqual(first, second)

    def test_custom_output_dir_is_contextual_base(self):
        rocm_home = self.create_rocm_home(
            "10.2.0-dev",
            "rocm_dev_10_2_0_abcdef0",
        )
        sdk_dir_name = get_sdk_dir_name(rocm_home)

        output_dir = get_wheel_install_base_dir(
            self.temp_path / "custom",
            rocm_home,
            ["gfx950", "gfx942"],
        )

        self.assertEqual(
            output_dir,
            self.temp_path
            / "custom"
            / sdk_dir_name
            / rcb_const.RCB__WHEEL_MULTIARCH_DIR_BASENAME
            / "gfx942_gfx950",
        )


class WheelArtifactCopyTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.source_dir = self.temp_path / "dist"
        self.source_dir.mkdir()
        self.wheel = self.source_dir / "torch-1.0-py3-none-any.whl"
        self.wheel.write_bytes(b"wheel")

        self.repo = object.__new__(RockProjectRepo)
        self.repo.wheel_install_base_dir = (
            self.temp_path
            / "packages"
            / "rocm_dev_10_1_0_4144ab3"
            / rcb_const.RCB__WHEEL_MULTIARCH_DIR_BASENAME
            / "gfx90a"
        )
        self.repo.app_name = "torch"
        self.repo.app_cfg_name = "torch_nightly"
        self.repo.app_exec_dir = self.temp_path
        self.repo.app_src_dir = self.temp_path
        self.repo.app_version_hashtag = "main"
        self.command = f"RCB_CALLBACK__INSTALL_PYTHON_WHEEL {self.source_dir}"
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_callback_copies_to_context_and_app_directory(self):
        with mock.patch.object(self.repo, "_exec_subprocess_cmd", side_effect=[False, True]) as execute:
            result = self.repo._handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(self.command)

        destination = self.repo.wheel_install_base_dir / "torch" / self.wheel.name
        self.assertTrue(result)
        self.assertEqual(destination.read_bytes(), b"wheel")
        wheel_arg = shlex.quote(str(self.wheel)) if os.name == "posix" else f'"{self.wheel}"'
        self.assertEqual(execute.call_args_list, [
            mock.call(f"pip uninstall -y {wheel_arg}", self.repo.app_exec_dir),
            mock.call(f"pip install {wheel_arg}", self.repo.app_exec_dir),
        ])
        self.assertEqual(installed_wheel(self.repo)[0], destination)
        destination.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed artifact"):
            installed_wheel(self.repo)

    def test_packaging_reads_old_export_until_next_install(self):
        wheels = self.repo.wheel_install_base_dir
        legacy = wheels.parent.with_name(rcb_const.RCB__WHEEL_DIR_BASENAME)
        with mock.patch.object(self.repo, "_exec_subprocess_cmd", return_value=True):
            self.assertTrue(self.repo._handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(self.command))
            wheels.parent.rename(legacy)
            old_wheel = legacy / wheels.name / "torch" / self.wheel.name
            self.assertEqual(installed_wheel(self.repo)[0], old_wheel)
            self.wheel.write_bytes(b"new wheel")
            self.assertTrue(self.repo._handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(self.command))
        self.assertEqual(installed_wheel(self.repo)[0], wheels / "torch" / self.wheel.name)
        self.assertEqual(old_wheel.read_bytes(), b"wheel")

    def test_callback_returns_false_for_missing_wheel_or_argument(self):
        self.wheel.unlink()
        with mock.patch.object(self.repo, "_exec_subprocess_cmd") as execute:
            for command in ("RCB_CALLBACK__INSTALL_PYTHON_WHEEL", self.command):
                with self.subTest(command=command):
                    self.assertIs(self.repo._handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(command), False)
            execute.assert_not_called()

    def test_failed_install_keeps_export_and_does_not_write_receipt(self):
        with mock.patch.object(self.repo, "_exec_subprocess_cmd", side_effect=[True, False]):
            self.assertIs(self.repo._handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(self.command), False)
        self.assertEqual((self.repo.wheel_install_base_dir / "torch" / self.wheel.name).read_bytes(), b"wheel")
        self.assertFalse((recipe_directory(self.repo) / "installed-wheel.json").exists())

    def test_callback_returns_false_on_copy_or_record_error(self):
        for helper in ("copy_wheel", "record_installed_wheel"):
            with self.subTest(helper=helper), mock.patch.object(self.repo, "_exec_subprocess_cmd", return_value=True):
                with mock.patch(f"lib_python.repo_management.{helper}", side_effect=OSError("write failed")):
                    self.assertIs(self.repo._handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(self.command), False)
        self.assertFalse((recipe_directory(self.repo) / "installed-wheel.json").exists())


if __name__ == "__main__":
    unittest.main()
