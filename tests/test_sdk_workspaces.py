import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lib_python.rcb_constants as rcb_const
from lib_python.app_builder import ConfigReader, RockProjectBuilder
from rockbuilder import get_workspace_sdk_dir_name, is_rocm_sdk_required, main


class SdkWorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src_root = self.root / rcb_const.RCB__APP_SRC_DIR_BASENAME
        self.build_root = self.root / rcb_const.RCB__APP_BUILD_DIR_BASENAME
        self.sdk_src_root = self.src_root / rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME
        self.sdk_build_root = self.build_root / rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.dict(os.environ, {"PATH": os.defpath}, clear=True))
        self.stack.enter_context(mock.patch.object(rcb_const, "RCB__APP_BUILD_ROOT_DIR", self.build_root))
        self.cfg = self.config("demo")

    def config(self, name, provider=None):
        cfg = self.root / f"{name}{rcb_const.RCB__APP_CFG_FILE_SUFFIX}"
        text = (f"[{rcb_const.RCB__APP_CFG__SECTION_APP_INFO}]\n"
                f"{rcb_const.RCB__APP_CFG__KEY__APP_NAME}=demo\n"
                f"{rcb_const.RCB__APP_CFG__KEY__APP_VERSION}=main\n")
        if provider is not None:
            text += f"{rcb_const.RCB__APP_CFG__KEY__PROP_PROVIDES_ROCM_SDK}={'YES' if provider else 'NO'}\n"
        cfg.write_text(text, encoding="utf-8")
        return cfg

    def builder(self, sdk="sdk_a", cfg=None, source=None):
        cfg = cfg or self.cfg
        return RockProjectBuilder(
            self.root, source or self.src_root / cfg.stem, cfg.stem, cfg,
            self.root / "packages", None, sdk_dir_name=sdk, preserve_source_dir=source is not None,
        )

    def test_default_property_is_not_provider(self):
        builder = self.builder()
        self.assertFalse(builder.provides_rocm_sdk)
        self.assertEqual(builder.app_src_dir_path, self.src_root / "sdk_a" / "demo")
        self.assertEqual(builder.app_build_dir_path, self.build_root / "sdk_a" / "demo")

    def test_package_stamp_without_a_command(self):
        builder = self.builder()
        stamp = builder.app_build_dir_path / "CMD_PACKAGE.done"
        with mock.patch("lib_python.app_packaging.produce") as produce:
            builder.package(False, True)
            self.assertEqual(stamp.read_bytes(), b"")
            os.utime(stamp, (1000, 1000))
            builder.package(False, False)
            self.assertEqual(stamp.stat().st_mtime, 1000)
            self.assertIsNone(builder.completed_package)
            produce.assert_not_called()

    def test_explicit_no_is_sdk_consumer(self):
        self.assertFalse(self.builder(cfg=self.config("consumer", False)).provides_rocm_sdk)

    def test_provider_has_dedicated_source_build_and_environment_roots(self):
        builder = self.builder(cfg=self.config("therock_10_3", True))
        self.assertTrue(builder.provides_rocm_sdk)
        self.assertEqual(builder.app_src_dir_path, self.sdk_src_root / "therock_10_3")
        self.assertEqual(builder.app_build_dir_path, self.sdk_build_root / "therock_10_3")
        self.assertEqual(os.environ["RCB_SRC_DIR"], str(self.sdk_src_root))
        self.assertEqual(os.environ["RCB_BUILD_DIR"], str(self.sdk_build_root))
        self.assertEqual(builder.app_repo.app_src_dir, builder.app_src_dir_path)
        self.assertEqual(builder.app_repo.app_build_dir, builder.app_build_dir_path)

    def test_provider_skips_sdk_environment_setup(self):
        builder = self.builder(cfg=self.config("provider", True))
        with mock.patch("lib_python.app_builder.get_rocm_sdk_env_variables") as inspect_sdk:
            with mock.patch.object(builder.app_repo, "do_env_setup", return_value=True) as setup:
                builder.do_env_setup()
        inspect_sdk.assert_not_called()
        setup.assert_called_once_with(None, builder.env_setup_cmd)

    def test_switching_sdk_keeps_source_build_and_stamp_state_separate(self):
        for sdk in ("sdk_a", "sdk_b"):
            builder = self.builder(sdk)
            builder.app_src_dir_path.mkdir(parents=True)
            (builder.app_src_dir_path / "sdk.txt").write_text(sdk)
            builder.app_build_dir_path.mkdir(parents=True)
            builder._get_cmd_phase_stamp_filename("CMD_BUILD").touch()
        for sdk in ("sdk_a", "sdk_b", "sdk_a"):
            builder = self.builder(sdk)
            self.assertEqual((builder.app_src_dir_path / "sdk.txt").read_text(), sdk)
            self.assertTrue(builder._get_cmd_phase_stamp_filename("CMD_BUILD").exists())
            self.assertEqual(os.environ["RCB_SRC_DIR"], str(self.src_root / sdk))

    def test_clean_separates_provider_from_sdk_with_same_name(self):
        provider = self.builder(cfg=self.config("therock_10_3", True))
        consumer = self.builder("therock_10_3")
        legacy = self.build_root / "demo"
        protected = [legacy, consumer.app_src_dir_path, consumer.app_build_dir_path, provider.app_src_dir_path]
        for directory in protected:
            directory.mkdir(parents=True)
            (directory / "keep.txt").write_text("keep")
        provider.app_build_dir_path.mkdir(parents=True)
        stamp = provider._get_cmd_phase_stamp_filename("CMD_BUILD")
        stamp.touch()
        # Construct again so the app-specific environment matches the command.
        provider = self.builder(cfg=provider.app_cfg_path)
        provider.clean(False, False)
        self.assertFalse(stamp.exists())
        for directory in protected:
            self.assertEqual((directory / "keep.txt").read_text(), "keep")
        provider_stamp = provider._get_cmd_phase_stamp_filename("CMD_BUILD")
        provider_stamp.touch()
        self.builder("therock_10_3").clean(False, False)
        self.assertTrue(provider_stamp.exists())

    def test_clean_preserves_other_sdk(self):
        a, b = self.builder("sdk_a"), self.builder("sdk_b")
        for builder in (a, b):
            builder.app_build_dir_path.mkdir(parents=True)
            builder._get_cmd_phase_stamp_filename("CMD_BUILD").touch()
        self.builder("sdk_a").clean(False, False)
        self.assertFalse(a._get_cmd_phase_stamp_filename("CMD_BUILD").exists())
        self.assertTrue(b._get_cmd_phase_stamp_filename("CMD_BUILD").exists())

    def test_package_stamp_is_reused_and_invalidated_by_install(self):
        builder = self.builder()
        builder.cmd_execution_dir = self.root
        builder.CMD_PACKAGE = 'echo output > "$RCB_PACKAGE_DIR/artifact"'
        stamp = builder._get_cmd_phase_stamp_filename("CMD_PACKAGE")
        builder.package(False, True)
        self.assertTrue(stamp.exists())
        first = builder.completed_package[0]
        builder.package(False, False)
        self.assertIsNone(builder.completed_package)
        (first / "artifact").unlink()
        builder.package(False, False)
        self.assertNotEqual(builder.completed_package[0], first)
        builder.install(False, True)
        self.assertFalse(stamp.exists())

    def test_exact_source_override_for_both_provider_and_consumer(self):
        source = self.root / "exact_checkout"
        for provider in (False, True):
            with self.subTest(provider=provider):
                builder = self.builder(cfg=self.config("custom", provider), source=source)
                self.assertEqual(builder.app_src_dir_path, source)
                group = rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME if provider else "sdk_a"
                self.assertEqual(builder.app_build_dir_path, self.build_root / group / "custom")

    def test_custom_source_base_is_parent_of_namespace(self):
        for provider in (False, True):
            cfg = self.config("custom", provider)
            builder = RockProjectBuilder(
                self.root, self.root / "custom_base" / cfg.stem, cfg.stem, cfg,
                self.root / "packages", None, sdk_dir_name="sdk_a",
            )
            group = rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME if provider else "sdk_a"
            self.assertEqual(builder.app_src_dir_path, self.root / "custom_base" / group / "custom")

    def test_reserved_config_name_is_rejected_by_reader_and_builder(self):
        reserved_name = rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME
        for name in (reserved_name, reserved_name.upper()):
            cfg = self.config(name, True)
            with self.assertRaisesRegex(ValueError, "reserved"):
                ConfigReader(cfg)
            with self.assertRaisesRegex(ValueError, "reserved"):
                self.builder(cfg=cfg)

    def test_reserved_name_does_not_forbid_application_list(self):
        apps = self.root / f"{rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME}{rcb_const.RCB__APP_LIST_CFG_FILE_SUFFIX}"
        apps.write_text("[apps]\napp_list=demo\n", encoding="utf-8")
        self.assertTrue(ConfigReader(apps).is_app_list_config())

    def test_shipped_sdk_configs_and_test_fixtures_are_providers(self):
        root = Path(__file__).resolve().parents[1]
        apps_dir = root / rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME
        configs = sorted(apps_dir.glob(rcb_const.RCB__THEROCK_CFG_FILE_PATTERN))
        self.assertTrue(configs)
        fixtures_dir = root / "tests" / rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME
        configs.extend(fixtures_dir / f"testapp_0{index}.cfg" for index in (1, 2, 3))
        self.assertFalse(is_rocm_sdk_required(root, configs))
        for cfg in configs:
            with self.subTest(cfg=cfg.name):
                builder = self.builder(cfg=cfg)
                self.assertTrue(builder.provides_rocm_sdk)
                self.assertEqual(builder.app_src_dir_path, self.sdk_src_root / cfg.stem)
                self.assertEqual(builder.app_build_dir_path, self.sdk_build_root / cfg.stem)

    def test_reserved_sdk_install_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.builder(rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME)

    def reader(self, home=None, wheel=None):
        reader = mock.Mock()
        reader.get_configured_and_existing_rocm_sdk_home.return_value = home
        reader.get_python_wheel_rocm_sdk_server_url.return_value = wheel
        return reader

    def test_clean_prefers_configured_sdk_over_old_shell_sdk(self):
        reader = self.reader(self.root / "sdk_selected")
        with mock.patch.dict(os.environ, {"ROCM_HOME": str(self.root / "sdk_old_shell")}):
            self.assertEqual(get_workspace_sdk_dir_name(reader, clean_only=True), "sdk_selected")
            self.assertEqual(get_workspace_sdk_dir_name(reader), "sdk_old_shell")
        reader.get_python_wheel_rocm_sdk_server_url.assert_not_called()

    def test_symlink_uses_resolved_sdk_install_name(self):
        home = self.root / "sdk_real"
        home.mkdir()
        alias = self.root / "sdk_alias"
        alias.symlink_to(home, target_is_directory=True)
        self.assertEqual(get_workspace_sdk_dir_name(self.reader(alias), clean_only=True), "sdk_real")

    def test_wheel_sdk_lookup_only_reads_installed_sdk(self):
        with mock.patch("rockbuilder.get_rocm_home_from_python_wheel_rocm_sdk") as lookup:
            lookup.return_value = self.root / "sdk_wheel"
            self.assertEqual(
                get_workspace_sdk_dir_name(self.reader(wheel="url"), clean_only=True), "sdk_wheel"
            )
            lookup.assert_called_once_with()

    def run_clean_cli(self, config, extra_args=()):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch("sys.argv", ["rockbuilder.py", str(config), "--clean", *extra_args]))
            stack.enter_context(mock.patch("rockbuilder.get_config_reader", return_value=self.reader("/opt/sdk_cli")))
            for name in ("verify_env__python", "verify_git_identity", "verify_rockbuilder_config"):
                stack.enter_context(mock.patch("rockbuilder." + name))
            stack.enter_context(mock.patch.object(rcb_const, "get_rock_builder_root_dir", return_value=self.root))
            stack.enter_context(
                mock.patch.object(rcb_const, "get_app_src_base_dir", return_value=self.src_root)
            )
            stack.enter_context(
                mock.patch.object(rcb_const, "get_app_build_base_dir", return_value=self.build_root)
            )
            stack.enter_context(mock.patch("rockbuilder.time.sleep"))
            prepare = stack.enter_context(mock.patch("rockbuilder.prepare_build_environment"))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            main()
            prepare.assert_not_called()

    def test_clean_cli_single_application(self):
        self.run_clean_cli(self.cfg)
        self.assertTrue((self.build_root / "sdk_cli" / "demo").is_dir())
        self.assertFalse((self.build_root / "demo").exists())

    def test_clean_cli_explicit_source_override(self):
        source = self.root / "explicit_source"
        self.cfg.write_text(self.cfg.read_text() + "CMD_CLEAN=echo cleaned > clean.txt\n")
        source.mkdir()
        self.run_clean_cli(self.cfg, ["--src-dir", str(source)])
        self.assertEqual((source / "clean.txt").read_text(), "cleaned\n")
        self.assertTrue((self.build_root / "sdk_cli" / "demo").is_dir())

    def test_clean_cli_mixed_provider_and_consumer_list(self):
        provider = self.config("provider", True)
        apps = self.root / "demo.apps"
        apps.write_text(f"[apps]\napp_list=\n    {self.cfg}\n    {provider}\n", encoding="utf-8")
        self.run_clean_cli(apps)
        self.assertTrue((self.build_root / "sdk_cli" / "demo").is_dir())
        self.assertTrue((self.sdk_build_root / "provider").is_dir())

    def test_clean_cli_provider_does_not_inspect_selected_sdk(self):
        with mock.patch("rockbuilder.get_workspace_sdk_dir_name") as lookup:
            self.run_clean_cli(self.config("provider", True))
        lookup.assert_not_called()
        self.assertTrue((self.sdk_build_root / "provider").is_dir())


if __name__ == "__main__":
    unittest.main()
