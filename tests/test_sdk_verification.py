import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lib_python.rcb_constants as rcb_const
import rockbuilder


class SdkVerificationTest(unittest.TestCase):
    def write_app_config(self, root, name, provides_sdk):
        apps_dir = root / "apps"
        apps_dir.mkdir(exist_ok=True)
        config_path = apps_dir / f"{name}.cfg"
        lines = [
            "[app_info]",
            f"APP_NAME={name}",
        ]
        if provides_sdk is not None:
            value = "YES" if provides_sdk else "NO"
            lines.append(f"PROP_PROVIDES_ROCM_SDK={value}")
        config_path.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )
        ret = config_path
        return ret

    def test_direct_therock_build_does_not_require_sdk(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = self.write_app_config(
                root,
                "therock_dev",
                True,
            )

            ret = rockbuilder.is_rocm_sdk_required(
                root,
                [config_path],
            )

        self.assertFalse(ret)

    def test_missing_sdk_property_defaults_to_required(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_app_config(root, "example", None)

            ret = rockbuilder.is_rocm_sdk_required(
                root,
                ["example"],
            )

        self.assertTrue(ret)

    def test_mixed_application_list_requires_sdk(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_app_config(root, "sdk_builder", True)
            self.write_app_config(root, "sdk_consumer", False)

            ret = rockbuilder.is_rocm_sdk_required(
                root,
                ["sdk_builder", "sdk_consumer"],
            )

        self.assertTrue(ret)

    def test_direct_therock_build_uses_configured_targets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = self.write_app_config(
                root,
                "therock_dev",
                True,
            )
            config_reader = mock.Mock()
            config_reader.get_therock_sanitizer.return_value = "NONE"
            config_reader.get_configured_gpu_list_str.return_value = (
                "gfx90a:xnack+;gfx1100"
            )
            app_manager = mock.Mock()
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(
                    rockbuilder,
                    "_check_distro_specific_environment_variables",
                ),
                mock.patch.object(
                    rockbuilder,
                    "_check_cpu_count_env_variable",
                ),
                mock.patch.object(
                    rockbuilder,
                    "verify_rocm_sdk_install",
                ) as verify_sdk,
            ):
                rockbuilder.prepare_build_environment(
                    config_reader,
                    app_manager,
                    root,
                    [config_path],
                )
                targets = os.environ[
                    rcb_const.RCB__ENV_VAR__AMDGPU_TARGETS
                ]
                base_targets = os.environ[
                    rcb_const.RCB__ENV_VAR__AMDGPU_BASE_TARGETS
                ]
                sanitizer = os.environ[
                    rcb_const.RCB__ENV_VAR__THEROCK_SANITIZER
                ]

        verify_sdk.assert_not_called()
        self.assertEqual(targets, "gfx90a:xnack+;gfx1100")
        self.assertEqual(base_targets, "gfx90a;gfx1100")
        self.assertEqual(sanitizer, "NONE")

    def test_sdk_consumer_verifies_sdk_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = self.write_app_config(
                root,
                "sdk_consumer",
                False,
            )
            config_reader = mock.Mock()
            config_reader.get_therock_sanitizer.return_value = "NONE"
            app_manager = mock.Mock()

            def set_verified_targets(*unused_arguments):
                os.environ[
                    rcb_const.RCB__ENV_VAR__AMDGPU_TARGETS
                ] = "gfx1100"

            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(
                    rockbuilder,
                    "_check_distro_specific_environment_variables",
                ),
                mock.patch.object(
                    rockbuilder,
                    "_check_cpu_count_env_variable",
                ),
                mock.patch.object(
                    rockbuilder,
                    "verify_rocm_sdk_install",
                    side_effect=set_verified_targets,
                ) as verify_sdk,
            ):
                rockbuilder.prepare_build_environment(
                    config_reader,
                    app_manager,
                    root,
                    [config_path],
                )
                base_targets = os.environ[
                    rcb_const.RCB__ENV_VAR__AMDGPU_BASE_TARGETS
                ]

        verify_sdk.assert_called_once_with(
            config_reader,
            app_manager,
            root,
        )
        self.assertEqual(base_targets, "gfx1100")

    def test_existing_sdk_home_wins_over_build_config(self):
        sdk_home = "/opt/rcb/rocm_dev_10_3_0_0e4724d"
        config_reader = mock.Mock()
        config_reader.get_configured_and_existing_rocm_sdk_home.return_value = (
            sdk_home
        )
        config_reader.get_rocm_sdk_build_config.return_value = "therock_retired"
        config_reader.get_configured_gpu_list_str.return_value = "gfx90a"
        app_manager = mock.Mock()

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(
                rockbuilder,
                "get_rocm_sdk_env_variables",
                return_value=[f"ROCM_HOME={sdk_home}"],
            ) as inspect_sdk,
            mock.patch.object(
                rockbuilder,
                "set_rocm_home_to_env_variables",
            ) as use_sdk,
            mock.patch.object(rockbuilder, "do_therock") as build_sdk,
        ):
            rockbuilder.verify_rocm_sdk_install(
                config_reader,
                app_manager,
                Path("/workspace"),
            )

        inspect_sdk.assert_called_once_with(Path(sdk_home), False, False)
        use_sdk.assert_called_once_with(sdk_home)
        build_sdk.assert_not_called()
        app_manager.get_rock_app_builder.assert_not_called()

    def test_targets_are_selected_before_installed_sdk_inspection(self):
        target_env = rcb_const.RCB__ENV_VAR__AMDGPU_TARGETS
        sdk_home = "/opt/rcb/test-sdk"
        configured_targets = "gfx90a:xnack+;gfx950"
        for override in (None, "gfx1201"):
            with self.subTest(override=override):
                config_reader = mock.Mock()
                config_reader.get_configured_and_existing_rocm_sdk_home.return_value = sdk_home
                config_reader.get_rocm_sdk_build_config.return_value = "therock_dev"
                config_reader.get_configured_gpu_list_str.return_value = configured_targets
                expected = override or configured_targets
                environment = {target_env: override} if override else {}
                observed = []

                def inspect_sdk(*unused_arguments):
                    observed.append(os.environ.get(target_env))
                    return [f"ROCM_HOME={sdk_home}"]

                with (
                    mock.patch.dict(os.environ, environment, clear=True),
                    mock.patch.object(rockbuilder, "get_rocm_sdk_env_variables", side_effect=inspect_sdk),
                    mock.patch.object(rockbuilder, "set_rocm_home_to_env_variables"),
                ):
                    rockbuilder.verify_rocm_sdk_install(config_reader, mock.Mock(), Path("/workspace"))
                    self.assertEqual(os.environ[target_env], expected)

                self.assertEqual(observed, [expected])
                if override:
                    config_reader.get_configured_gpu_list_str.assert_not_called()

    def test_disabled_sdk_check_allows_missing_config_reader(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = self.write_app_config(
                root,
                "test_app",
                True,
            )
            disable_env = rcb_const.RCB__ENV_VAR_DISABLE_ROCM_SDK_CHECK
            target_env = rcb_const.RCB__ENV_VAR__AMDGPU_TARGETS
            sanitizer_env = rcb_const.RCB__ENV_VAR__THEROCK_SANITIZER
            base_target_env = rcb_const.RCB__ENV_VAR__AMDGPU_BASE_TARGETS
            environment = {
                disable_env: "1",
                target_env: "gfx1100",
            }
            with (
                mock.patch.dict(os.environ, environment, clear=True),
                mock.patch.object(
                    rockbuilder,
                    "_check_distro_specific_environment_variables",
                ),
                mock.patch.object(
                    rockbuilder,
                    "_check_cpu_count_env_variable",
                ),
                mock.patch.object(
                    rockbuilder,
                    "configure_rockbuilder_hash_environment",
                ),
                mock.patch.object(
                    rockbuilder,
                    "configure_rockbuilder_dirty_environment",
                ),
            ):
                rockbuilder.prepare_build_environment(
                    None,
                    mock.Mock(),
                    root,
                    [config_path],
                )
                sanitizer = os.environ.get(sanitizer_env)
                base_targets = os.environ[base_target_env]

        self.assertIsNone(sanitizer)
        self.assertEqual(base_targets, "gfx1100")


if __name__ == "__main__":
    unittest.main()
