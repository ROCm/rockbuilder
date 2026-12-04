import configparser
import unittest
from pathlib import Path
from unittest import mock

import lib_python.utils as utils
from lib_python.utils import get_rocm_sdk_wheel_install_spec


class RocmSdkWheelInstallSpecTest(unittest.TestCase):
    def test_single_target_selects_one_device_package(self):
        selected_version = "chosen-version"
        package_spec, index_url = get_rocm_sdk_wheel_install_spec(
            "https://nightly.repo.amd.com/rocm/whl-next/",
            "gfx90a",
            selected_version,
        )

        self.assertEqual(
            package_spec,
            f"rocm[libraries,devel,device-gfx90a]=={selected_version}",
        )
        self.assertEqual(
            index_url,
            "https://nightly.repo.amd.com/rocm/whl-next/",
        )

    def test_multiple_targets_select_distinct_device_packages(self):
        selected_version = "chosen-version"
        package_spec, index_url = get_rocm_sdk_wheel_install_spec(
            "https://nightly.repo.amd.com/rocm/whl-next",
            ["gfx90a", "gfx1100", "gfx90a:xnack+"],
            selected_version,
        )

        self.assertEqual(
            package_spec,
            "rocm[libraries,devel,device-gfx90a,device-gfx1100]"
            f"=={selected_version}",
        )
        self.assertEqual(
            index_url,
            "https://nightly.repo.amd.com/rocm/whl-next/",
        )

    def test_multiple_configured_gpus_reach_one_pip_request(self):
        selected_version = "chosen-version"
        config = configparser.ConfigParser()
        config.read_string(
            "[rocm_sdk]\n"
            "rocm_sdk_whl_server = "
            "['https://nightly.repo.amd.com/rocm/whl-next/']\n"
            f"rocm_sdk_whl_version = {selected_version}\n"
            "[build_targets]\n"
            "gpus = ['gfx90a', 'gfx1100']\n"
        )
        sdk_home = Path("/tmp/test-rocm-sdk")
        with (
            mock.patch.object(
                utils, "exec_subprocess_cmd", return_value=True
            ) as run_command,
            mock.patch.object(
                utils,
                "get_last_rcb_config_file_mod_time",
                return_value=1,
            ),
            mock.patch.object(
                utils,
                "_write_rocm_sdk_wheel_install_stamp_key",
                return_value=True,
            ),
            mock.patch.object(
                utils,
                "get_rocm_home_from_python_wheel_rocm_sdk",
                return_value=sdk_home,
            ),
        ):
            result = utils.install_rocm_sdk_from_python_wheels(config)

        self.assertEqual(result, sdk_home)
        install_command = run_command.call_args_list[2].args[0]
        self.assertIn(
            "rocm[libraries,devel,device-gfx90a,device-gfx1100]"
            f"=={selected_version}",
            install_command,
        )
        self.assertEqual(run_command.call_count, 3)

    def test_pip_command_expands_configured_environment_variable(self):
        with (
            mock.patch.dict(
                utils.os.environ,
                {"RCB_TEST_WHEEL_INDEX": "https://example.com/wheels/"},
            ),
            mock.patch.object(
                utils.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout=None),
            ) as run_command,
        ):
            result = utils.exec_subprocess_cmd(
                ["python", "-m", "pip", "--index-url", "${RCB_TEST_WHEEL_INDEX}"],
                ".",
            )

        self.assertTrue(result)
        self.assertEqual(
            run_command.call_args.args[0][-1],
            "https://example.com/wheels/",
        )
        self.assertFalse(run_command.call_args.kwargs["shell"])

    def test_installed_target_output_accepts_multiple_lines(self):
        with mock.patch.object(
            utils, "_capture", return_value="gfx90a gfx1100\n"
        ):
            targets = utils.get_python_wheel_rocm_sdk_gpu_list_str()

        self.assertEqual(targets, "gfx90a;gfx1100")


if __name__ == "__main__":
    unittest.main()
