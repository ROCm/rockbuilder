import configparser
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lib_python.rcb_constants as rcb_const
import rockbuilder
import rockbuilder_cfg


class SdkConfigDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.root = rcb_const.RCB__ROOT_DIR
        self.apps = self.root / rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME
        self.candidates = sorted(self.apps.glob(rcb_const.RCB__THEROCK_CFG_FILE_PATTERN))
        self.assertTrue(self.candidates, "No shipped TheRock configurations found")
        self.configs = rockbuilder_cfg.discover_therock_build_configs(self.apps)
        self.assertTrue(self.configs, "No shipped SDK providers found")

    def test_discovers_shipped_providers_and_filters_other_apps(self):
        expected = []
        for path in self.apps.glob(f"*{rcb_const.RCB__APP_CFG_FILE_SUFFIX}"):
            config = configparser.ConfigParser(allow_no_value=True, interpolation=None)
            config.read(path, encoding="utf-8")
            section = rcb_const.RCB__APP_CFG__SECTION_APP_INFO
            app = config.get(section, rcb_const.RCB__APP_CFG__KEY__APP_NAME, fallback="")
            provider = config.get(section, rcb_const.RCB__APP_CFG__KEY__PROP_PROVIDES_ROCM_SDK, fallback="")
            if (
                path.name.startswith(rcb_const.RCB__THEROCK_APP_NAME)
                and app == rcb_const.RCB__THEROCK_APP_NAME
                and (provider or "").strip().upper() == "YES"
            ):
                expected.append(path.stem)
        self.assertTrue(expected, "No shipped SDK providers found")
        self.assertCountEqual(self.configs, expected)

    def test_provider_flag_is_required_and_case_insensitive(self):
        cases = [(rcb_const.RCB__THEROCK_APP_NAME, flag) for flag in ("YES", "yes", "NO", "", None)]
        for app, flag in cases + [("consumer", "YES")]:
            with self.subTest(app=app, flag=flag):
                values = {rcb_const.RCB__APP_CFG__KEY__APP_NAME: app,
                          rcb_const.RCB__APP_CFG__KEY__PROP_PROVIDES_ROCM_SDK: flag}
                with mock.patch.object(
                    configparser.ConfigParser, "get", side_effect=lambda section, key, **kwargs: values[key]
                ):
                    configs = rockbuilder_cfg.discover_therock_build_configs(self.apps)
                expected = []
                if app == rcb_const.RCB__THEROCK_APP_NAME and flag in ("YES", "yes"):
                    expected = [p.stem for p in self.candidates]
                self.assertCountEqual(configs, expected)

    def test_orders_available_numbered_releases_numerically_before_dev(self):
        versions = []
        numbered = []
        for name in self.configs:
            parts = name.removeprefix(f"{rcb_const.RCB__THEROCK_APP_NAME}_").split("_")
            if all(part.isdigit() for part in parts):
                versions.append(tuple(map(int, parts)))
                numbered.append(name)
        self.assertEqual(versions, sorted(versions))
        self.assertEqual(self.configs[:len(numbered)], numbered)
        dev = rcb_const.RCB__THEROCK_DEV_BASENAME
        if dev in self.configs:
            self.assertEqual(self.configs[-1], dev)

    def test_empty_config_directory_has_no_build_choices(self):
        with mock.patch.object(Path, "glob", return_value=iter(())):
            self.assertEqual(rockbuilder_cfg.discover_therock_build_configs(self.apps), [])

    def test_invalid_candidate_reports_its_file(self):
        path = self.candidates[0]
        opened = mock.mock_open(read_data="not an ini file\n")
        opened.return_value.name = str(path)
        with mock.patch.object(Path, "open", opened):
            with self.assertRaises(configparser.MissingSectionHeaderError) as error:
                rockbuilder_cfg.discover_therock_build_configs(self.apps)
        self.assertIn(str(path), str(error.exception))

    def test_menu_offers_all_shipped_providers(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(rockbuilder_cfg, "discover_rocm_sdk_installs", return_value=[]),
        ):
            selection = rockbuilder_cfg.SDKSelectionList(mock.Mock())
        builds = [item for item in selection.item_list
                  if item.get_key() == rcb_const.RCB__CFG__KEY__ROCM_SDK_BUILD_CONFIG]
        self.assertEqual([item.get_value() for item in builds], self.configs)
        self.assertTrue(builds[0].is_selected())
        for item in builds:
            filename = f"{item.get_value()}{rcb_const.RCB__APP_CFG_FILE_SUFFIX}"
            path = Path(rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME) / filename
            self.assertTrue(item.get_name().endswith(f"({path.as_posix()})"))

    def test_build_dispatch_checks_current_provider_flag(self):
        with mock.patch.object(rockbuilder_cfg.subprocess, "run", return_value=mock.Mock(returncode=0)) as build:
            for name in self.configs:
                with self.subTest(config=name):
                    build.reset_mock()
                    self.assertTrue(rockbuilder_cfg.process_therock_rocm_sdk_build(name))
                    filename = f"{name}{rcb_const.RCB__APP_CFG_FILE_SUFFIX}"
                    path = Path(rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME) / filename
                    self.assertEqual(Path(build.call_args.args[0][-1]), path)
            build.reset_mock()
            values = {rcb_const.RCB__APP_CFG__KEY__APP_NAME: rcb_const.RCB__THEROCK_APP_NAME,
                      rcb_const.RCB__APP_CFG__KEY__PROP_PROVIDES_ROCM_SDK: "NO"}
            with mock.patch.object(
                configparser.ConfigParser, "get", side_effect=lambda section, key, **kwargs: values[key]
            ):
                self.assertFalse(rockbuilder_cfg.process_therock_rocm_sdk_build(self.configs[0]))
            build.assert_not_called()
            self.assertFalse(rockbuilder_cfg.process_therock_rocm_sdk_build("../" + self.configs[0]))
            build.assert_not_called()

    def test_sdk_verification_rejects_non_provider_before_building(self):
        reader = mock.Mock()
        reader.get_configured_and_existing_rocm_sdk_home.return_value = None
        reader.get_rocm_sdk_build_config.return_value = self.configs[0]
        with (
            mock.patch.object(rockbuilder_cfg, "discover_therock_build_configs", return_value=[]),
            mock.patch.object(rockbuilder, "do_therock") as build,
        ):
            with self.assertRaisesRegex(ValueError, f"{rcb_const.RCB__APP_CFG__KEY__PROP_PROVIDES_ROCM_SDK}=YES"):
                rockbuilder.verify_rocm_sdk_install(reader, mock.Mock(), self.root)
        build.assert_not_called()

    def test_phase_invalidation_includes_all_shipped_providers(self):
        # Only phase stamps need a temporary directory; cfg files remain the shipped files.
        with tempfile.TemporaryDirectory() as temp_dir:
            build_root = Path(temp_dir)
            workspace = build_root / rcb_const.RCB__SDK_WORKSPACE_DIR_BASENAME
            stamp_name = f"{rcb_const.RCB__APP_CFG__KEY__CMD_CONFIG}.done"
            stamps = [workspace / name / stamp_name for name in self.configs]
            ignored = workspace / "not_an_sdk" / stamp_name
            for stamp in [*stamps, ignored]:
                stamp.parent.mkdir(parents=True)
                stamp.touch()
            rockbuilder_cfg.invalidate_therock_phase_stamps(build_root)
            self.assertFalse(any(stamp.exists() for stamp in stamps))
            self.assertTrue(ignored.exists())


if __name__ == "__main__":
    unittest.main()
