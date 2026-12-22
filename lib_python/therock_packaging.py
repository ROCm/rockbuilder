"""Split application wheels with the selected SDK and build SDK wheels with TheRock's checkout."""
import configparser
from email import message_from_bytes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.tags import parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from lib_python.wheel_record import verify_split_record


def targets():
    ret_arr = sorted({item.split(":")[0] for item in os.environ.get("RCB_AMDGPU_TARGETS", "").split(";") if item})
    if not ret_arr:
        raise ValueError("Packaging requires configured GPU targets")
    return ret_arr


def build_record(home):
    record = configparser.ConfigParser(interpolation=None)
    with (home / "rcb_therock.txt").open(encoding="utf-8") as stream:
        record.read_file(stream)
    ret = record["therock"]
    return ret


def tool_environment(*, sdk=None):
    python = Path(os.environ.get("RCB_PACKAGE_PYTHON", sys.executable)).absolute()
    if not python.is_file():
        raise FileNotFoundError(f"Missing packaging interpreter: {python}")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PATH=str(python.parent) + os.pathsep + os.environ["PATH"])
    env.pop("PYTHONPATH", None)
    if sdk is not None:
        kpack = sdk / "share/rocm-kpack/python"
        bootstrap = sdk / "share/rocm-bootstrap/python"
        splitter = kpack / "rocm_kpack/tools/split_python_wheels.py"
        for file in (splitter, bootstrap / "rocm_bootstrap/package_metadata.py"):
            if not file.is_file():
                raise FileNotFoundError(
                    f"Missing {file}. Application packaging requires a development SDK with the kpack Python tools."
                )
        env["PYTHONPATH"] = os.pathsep.join(map(str, (kpack, bootstrap)))
    env.pop("PYTHONHOME", None)
    ret = (python, env)
    return ret


def wheel_metadata(path):
    name, version, _, tags = parse_wheel_filename(path.name)
    with ZipFile(path) as archive:
        (entry,) = [item for item in archive.namelist() if item.endswith(".dist-info/METADATA")]
        metadata = message_from_bytes(archive.read(entry))
        info = entry.rsplit("/", 1)[0]
        wheel = message_from_bytes(archive.read(info + "/WHEEL"))
        internal_tags = {tag for value in wheel.get_all("Tag", []) for tag in parse_tag(value)}
        if internal_tags != tags:
            raise ValueError(f"Wheel tags differ from filename: {path.name}")
    if canonicalize_name(metadata["Name"]) != name or Version(metadata["Version"]) != version:
        raise ValueError(f"Wheel filename and metadata differ: {path.name}")
    return metadata


def validate_split(dist, host, prefix, selected, sdk_version=None):
    metadata = wheel_metadata(dist / host.name)
    host_name, version, _, host_tags = parse_wheel_filename(host.name)
    extras = set(metadata.get_all("Provides-Extra", []))
    requirements = [Requirement(item) for item in metadata.get_all("Requires-Dist", [])]
    devices = {}
    for wheel in dist.glob("*.whl"):
        if wheel.name != host.name:
            name, device_version, _, tags = parse_wheel_filename(wheel.name)
            if device_version != version or not name.startswith(canonicalize_name(prefix) + "-"):
                raise ValueError(f"Unexpected device wheel: {wheel.name}")
            if not {tag.platform for tag in tags}.intersection(tag.platform for tag in host_tags):
                raise ValueError(f"Device wheel platform mismatch: {wheel.name}")
            device = wheel_metadata(wheel)
            dependencies = {Requirement(item) for item in device.get_all("Requires-Dist", [])}
            if Requirement(f"{host_name} == {version}") not in dependencies:
                raise ValueError(f"{wheel.name} does not require the matching host wheel")
            target = name.removeprefix(canonicalize_name(prefix) + "-")
            if target in selected and sdk_version:
                if Requirement(f"rocm-sdk-device-{target} == {sdk_version}") not in dependencies:
                    raise ValueError(f"{wheel.name} does not require the selected SDK device wheel")
            devices[name] = device_version
    for target in [*selected, "all"]:
        extra = "device-" + target
        needed = [req for req in requirements if canonicalize_name(req.name).startswith(canonicalize_name(prefix) + "-")
                  and req.marker and req.marker.evaluate({"extra": extra})]
        if extra not in extras or not needed:
            raise ValueError(f"{host.name}: missing device coverage for {target}")
        for req in needed:
            name = canonicalize_name(req.name)
            if name not in devices or not req.specifier.contains(devices[name], prereleases=True):
                raise ValueError(f"{extra} requires missing or incompatible {req}")
        if target == "all" and {canonicalize_name(req.name) for req in needed} != devices.keys():
            raise ValueError(f"{host.name}: device-all does not cover every device wheel")


def split_wheel(sdk, wheel, dist, options, sdk_wheel_version):
    if len(options) not in (2, 4) or (len(options) == 4 and options[2] != "--wheel-type"):
        raise ValueError("Expected [OVERLAY_ROOT [DEVICE_PREFIX]] [--wheel-type PRESET]")
    python, env = tool_environment(sdk=sdk)
    bundler = sdk / "llvm/bin/clang-offload-bundler"
    if not bundler.is_file():
        raise FileNotFoundError(f"Missing selected SDK tool: {bundler}")
    args = [python, "-m", "rocm_kpack.tools.split_python_wheels"]
    args += ["--input", wheel, "--output-dir", dist, "--overlay-root", options[0],
             "--device-package-prefix", options[1], "--clang-offload-bundler", bundler, *options[2:]]
    if sdk_wheel_version:
        args += ["--device-requires-dist", f"rocm-sdk-device-@GFXARCH@ == {sdk_wheel_version}"]
    subprocess.run(args, env=env, cwd=dist, check=True)
    for output in dist.glob("*.whl"):
        verify_split_record(output)
    validate_split(dist, wheel, options[1], targets(), sdk_wheel_version)


def validate_elf_headers(wheel):
    with ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as directory:
        elf = Path(directory) / "elf"
        for entry in archive.infolist():
            with archive.open(entry) as stream:
                magic = stream.read(4)
                if magic == b"\x7fELF":
                    with elf.open("wb") as output:
                        output.write(magic)
                        shutil.copyfileobj(stream, output)
                    result = subprocess.run(["readelf", "-lW", elf], capture_output=True, text=True)
                    if result.returncode or result.stderr.strip():
                        raise ValueError(f"{wheel.name}/{entry.filename}: {result.stderr.strip()}")


def package_sdk(source, sdk, dist):
    source = source.resolve()
    packager = source / "build_tools/build_python_packages.py"
    if not packager.is_file():
        raise FileNotFoundError(f"Missing TheRock SDK packager: {packager}. Use --src-dir for the build's checkout.")
    selected = targets()
    record = build_record(sdk)
    prepared_build = os.environ.get("RCB_PACKAGE_THEROCK_BUILD")
    build = Path(prepared_build).resolve() if prepared_build else source / "build"
    if dict(build_record(build)) != dict(record):
        raise ValueError("SDK install record does not match the TheRock build")
    rocm_version = (sdk / ".info/version").read_text(encoding="utf-8").strip()
    version = Version(os.environ.get("RCB_SDK_PACKAGE_VERSION") or f"{rocm_version}+{record['build_hash'][:8]}")
    python, env = tool_environment()
    env["ROCM_HOME"] = str(sdk)
    env["THEROCK_PACKAGING_KPACK_OBJCOPY"] = str(sdk / "llvm/bin/llvm-objcopy")
    if not prepared_build:
        subprocess.run(["cmake", "--build", build, "--target", "therock-artifacts"], cwd=build, env=env, check=True)
    artifacts = build / "artifacts"
    info = artifacts / "base_lib_generic/base/aux-overlay/stage/share/therock"
    manifest = json.loads((info / "therock_manifest.json").read_text())
    actual = json.loads((info / "dist_info.json").read_text())["dist_amdgpu_targets"].split(";")
    if manifest["the_rock_commit"] != record["build_hash"] or manifest["flags"]["KPACK_SPLIT_ARTIFACTS"] is not True:
        raise ValueError("SDK artifacts do not identify a matching kpack-split build")
    if set(actual) != set(selected):
        raise ValueError(f"SDK artifact targets {actual} differ from requested targets {selected}")
    with tempfile.TemporaryDirectory(dir=dist.parent) as directory:
        args = [python, packager, "--artifact-dir", artifacts, "--dest-dir", directory,
                "--version", str(version), "--linux-amdgpu-families", ",".join(selected)]
        subprocess.run(args, cwd=build, env=env, check=True)
        for file in (Path(directory) / "dist").iterdir():
            if file.suffix == ".whl":
                validate_elf_headers(file)
            if file.is_file():
                file.rename(dist / file.name)
    selector = f"rocm-{version}.tar.gz"
    if not (dist / selector).is_file() or not list(dist.glob(f"rocm_sdk_core-{version}-*.whl")):
        raise ValueError("TheRock did not produce the SDK selector and core wheel")
    return selector
