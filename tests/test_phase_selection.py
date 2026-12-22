import unittest
from argparse import Namespace
from unittest import mock

from rockbuilder import do_therock, parse_build_arguments


PHASES = (
    "init", "checkout", "hipify", "pre_config", "config", "post_config", "build", "install", "post_install", "package"
)


class PhaseSelectionTest(unittest.TestCase):
    def parse(self, selected=(), single_phase=False):
        values = {phase: phase in selected for phase in PHASES}
        values.update(clean=False, single_phase=single_phase)
        parser = mock.Mock()
        parser.parse_args.return_value = Namespace(**values)
        return parse_build_arguments(parser)

    def test_default_build_runs_package_after_post_install(self):
        args = self.parse()
        builder = mock.Mock(app_cfg_base_name="demo")
        do_therock(builder, args)
        self.assertEqual([call[0] for call in builder.method_calls if call[0] in PHASES], list(PHASES))
        builder.package.assert_called_once_with(False, False)

    def test_install_failure_stops_default_packaging(self):
        for phase in ("install", "post_install"):
            with self.subTest(phase=phase):
                builder = mock.Mock()
                getattr(builder, phase).side_effect = SystemExit(1)
                with self.assertRaises(SystemExit):
                    do_therock(builder, self.parse())
                builder.package.assert_not_called()

    def test_default_build_without_package_command_succeeds(self):
        builder = mock.Mock(app_cfg_base_name="demo")
        builder.CMD_PACKAGE = None
        self.assertTrue(do_therock(builder, self.parse()))
        builder.package.assert_called_once_with(False, False)

    def test_requested_install_stops_at_install(self):
        args = self.parse(("install",))
        self.assertTrue(args.install)
        self.assertFalse(args.post_install)
        self.assertFalse(args.package)

    def test_pre_config_runs_prerequisites_and_stops(self):
        args = self.parse(("pre_config",))
        self.assertEqual([phase for phase in PHASES if getattr(args, phase)], list(PHASES[:4]))

        builder = mock.Mock()
        builder.is_build_enabled_on_current_os.return_value = True
        builder.app_cfg_base_name = "example"
        do_therock(builder, args)

        self.assertEqual(
            [call[0] for call in builder.method_calls if call[0] in PHASES],
            list(PHASES[:4]),
        )
        builder.checkout.assert_called_once_with(False, False)
        builder.pre_config.assert_called_once_with(False, True)
        builder.config.assert_not_called()

    def test_single_phase_skips_prerequisites(self):
        args = self.parse(("pre_config",), single_phase=True)
        self.assertEqual([phase for phase in PHASES if getattr(args, phase)], ["pre_config"])

        builder = mock.Mock()
        builder.is_build_enabled_on_current_os.return_value = True
        builder.app_cfg_base_name = "example"
        do_therock(builder, args)
        builder.init.assert_not_called()
        builder.checkout.assert_not_called()
        builder.pre_config.assert_called_once_with(False, True)
        builder.config.assert_not_called()

    def test_build_does_not_select_install(self):
        args = self.parse(("build",))
        self.assertTrue(args.checkout)
        self.assertTrue(args.build)
        self.assertFalse(args.install)


if __name__ == "__main__":
    unittest.main()
