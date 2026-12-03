import unittest

from lib_python.utils import get_rocm_sdk_wheel_install_spec


class RocmSdkWheelInstallSpecTest(unittest.TestCase):
    def test_multi_arch_nightly_selects_device_package(self):
        package_spec, index_url = get_rocm_sdk_wheel_install_spec(
            "https://nightly.repo.amd.com/rocm/whl-next/",
            "gfx90a",
            "10.3.0a20261203",
        )

        self.assertEqual(
            package_spec,
            "rocm[libraries,devel,device-gfx90a]==10.3.0a20261203",
        )
        self.assertEqual(
            index_url,
            "https://nightly.repo.amd.com/rocm/whl-next/",
        )

    def test_legacy_index_keeps_per_family_install(self):
        package_spec, index_url = get_rocm_sdk_wheel_install_spec(
            "https://rocm.nightlies.amd.com/v2/",
            "gfx90a",
            "7.13.0a20260501",
        )

        self.assertEqual(
            package_spec,
            "rocm[libraries,devel]==7.13.0a20260501",
        )
        self.assertEqual(
            index_url,
            "https://rocm.nightlies.amd.com/v2/gfx90a",
        )


if __name__ == "__main__":
    unittest.main()
