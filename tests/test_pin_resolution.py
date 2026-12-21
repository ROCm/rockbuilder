import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lib_python.pin_resolution import AppPinResolver, parse_pin
from rockbuilder import prepare_pin_source_checkout


FLYDSL_COMMIT = "97677775dc0ea8fa8d8c47c6955d817915bd2e02"
AOTRITON_COMMIT = "a" * 40
TORCH_COMMIT = "b" * 40


class PinResolutionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prepared = []

    def config(self, name, version=None, pin=None, origin="https://github.com/ROCm/FlyDSL.git"):
        parts = ["[app_info]", f"REPO_URL={origin}"]
        if version:
            parts.append(f"APP_VERSION={version}")
        if pin:
            parts.append(f"APP_VERSION_FROM_PIN={pin}")
        (self.root / f"{name}.cfg").write_text("\n".join(parts) + "\n")

    def resolver(self):
        def prepare(name, version):
            self.prepared.append((name, version))
            return self.root / name

        return AppPinResolver(lambda name: self.root / f"{name}.cfg", prepare)

    def test_recursive_pins_use_patched_source_content(self):
        self.config("torch_nightly", version="nightly")
        self.config("aotriton_main", pin="torch_nightly:ci/pins/aotriton.txt",
                    origin="https://github.com/ROCm/aotriton.git")
        self.config("flydsl", pin="aotriton_main:third_party/flydsl-compiler.txt")
        (self.root / "torch_nightly/ci/pins").mkdir(parents=True)
        (self.root / "torch_nightly/ci/pins/aotriton.txt").write_text(AOTRITON_COMMIT + "\n")
        (self.root / "aotriton_main/third_party").mkdir(parents=True)
        (self.root / "aotriton_main/third_party/flydsl-compiler.txt").write_text(
            f"# patched pin\nflydsl @ git+https://github.com/ROCm/FlyDSL@{FLYDSL_COMMIT}\n"
        )

        self.assertEqual(self.resolver().resolve("flydsl"), FLYDSL_COMMIT)
        self.assertEqual(self.prepared, [("torch_nightly", "nightly"), ("aotriton_main", AOTRITON_COMMIT)])

    def test_pin_with_branch_and_commit_fragment(self):
        pin = f"triton @ git+https://github.com/ROCm/triton@aotriton/0.14/rc0#{TORCH_COMMIT}"
        self.assertEqual(parse_pin(pin, Path("triton.txt")), (TORCH_COMMIT, "https://github.com/ROCm/triton"))

    def test_cycle_is_reported(self):
        self.config("a", pin="b:pin.txt")
        self.config("b", pin="a:pin.txt")
        with self.assertRaisesRegex(ValueError, "a -> b -> a"):
            self.resolver().resolve("a")

    def test_rejects_unpinned_ref(self):
        with self.assertRaisesRegex(ValueError, "exact 40-character Git commit"):
            parse_pin("flydsl @ git+https://github.com/ROCm/FlyDSL@main", Path("pin.txt"))

    def test_rejects_path_escape(self):
        self.config("flydsl", pin="aotriton_main:../pin.txt")
        with self.assertRaisesRegex(ValueError, "invalid APP_VERSION_FROM_PIN"):
            self.resolver().resolve("flydsl")

    def test_rejects_version_override_of_pinned_app(self):
        self.config("flydsl", pin="aotriton_main:third_party/flydsl-compiler.txt")
        resolver = AppPinResolver(
            lambda name: self.root / f"{name}.cfg", lambda name, version: self.root / name,
            {"flydsl": "main"},
        )
        with self.assertRaisesRegex(ValueError, "cannot both be set"):
            resolver.resolve("flydsl")

    def test_checkout_fingerprint_tracks_patch_changes(self):
        self.config("aotriton_main", version="main")
        patch_dir = self.root / "patches"
        patch_dir.mkdir()
        patch = patch_dir / "0001.patch"
        patch.write_text("first patch\n")
        builder = mock.Mock()
        builder.repo_url = "https://github.com/ROCm/aotriton.git"
        builder.app_cfg_base_name = "aotriton_main"
        builder.app_cfg_path = self.root / "aotriton_main.cfg"
        builder.app_version = "main"
        builder.change_dir_root_arr = [self.root]
        builder.app_name = "aotriton"
        builder.app_patch_dir_base_name = "main"
        builder.app_src_dir_path = self.root / "aotriton_main"
        builder.app_build_dir_path = self.root / "build"
        builder.app_build_dir_path.mkdir()
        builder.app_repo.get_app_patch_dir_root.return_value = patch_dir
        builder.app_repo.get_repo_file_source_dirs.return_value = []

        def checkout(_init_force, _phase_force):
            (builder.app_src_dir_path / ".git").mkdir(parents=True, exist_ok=True)
            (builder.app_build_dir_path / "CMD_CHECKOUT.done").touch()

        builder.checkout.side_effect = checkout
        prepare_pin_source_checkout(builder)
        prepare_pin_source_checkout(builder)
        self.assertEqual(builder.checkout.call_count, 1)
        patch.write_text("changed patch\n")
        prepare_pin_source_checkout(builder)
        self.assertEqual(builder.checkout.call_count, 2)


if __name__ == "__main__":
    unittest.main()
