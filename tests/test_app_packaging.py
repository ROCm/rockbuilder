import errno
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zipfile import ZipFile

import pytest

import lib_python.rcb_constants as rcb_const
from lib_python import app_packaging, therock_packaging
from lib_python.package_artifacts import (
    atomic_json, current_package, installed_wheel, recipe_directory, sha256, source_identity,
)
from lib_python.repo_management import get_wheel_install_base_dir
from lib_python.wheel_record import verify_split_record
from rockbuilder import create_argument_parser_with_basic_options, parse_build_arguments, verify_rocm_sdk_install


def builder_at(root):
    wheels = get_wheel_install_base_dir(root, root / "sdk", "gfx90a")
    repo = SimpleNamespace(wheel_install_base_dir=wheels, app_name="demo", app_cfg_name="nightly")
    ret = SimpleNamespace(app_repo=repo, cmd_execution_dir=root, resolved_rocm_sdk_install_dir=None,
                          sdk_wheel_version=None)
    return ret


@pytest.mark.parametrize(("arguments", "expected"), [
    ("", ["torch/", "amd-torch-device"]),
    ("other/", ["other/", "amd-torch-device"]),
    ("other/ vendor-device", ["other/", "vendor-device"]),
    ("--wheel-type torch-fat", ["torch/", "amd-torch-device", "--wheel-type", "torch-fat"]),
    ("other/ vendor-device --wheel-type torch-fat", ["other/", "vendor-device", "--wheel-type", "torch-fat"]),
])
def test_split_wheel_options(arguments, expected):
    command = f"{app_packaging.SPLIT} {arguments}"
    assert app_packaging.split_wheel_options(command, "torch") == expected


def test_package_selection(tmp_path):
    parser = create_argument_parser_with_basic_options(tmp_path, tmp_path)
    index = parse_build_arguments(parser, ["demo.cfg", "--package-index"])
    assert index.index_only and not index.build and not index.package
    args = parse_build_arguments(parser, ["demo.cfg", "--package"])
    assert args.package and args.post_install and args.package_index is None
    assert args.forced_phases == {"package"}
    single = parse_build_arguments(parser, ["demo.cfg", "--single-phase", "--package"])
    assert single.package and not single.build and not single.post_install
    opt_out = parse_build_arguments(parser, ["demo.cfg", "--package", "--no-package-index"])
    assert opt_out.package and opt_out.package_index is False
    assert opt_out.forced_phases == {"package"}


@pytest.mark.parametrize("force", [False, True])
def test_selected_index_includes_installed_and_packaged_distributions(tmp_path, force):
    packaged = builder_at(tmp_path)
    packaged.CMD_PACKAGE = (
        'echo host > "$RCB_PACKAGE_DIR/host-1-py3-none-any.whl"\n'
        'echo selector > "$RCB_PACKAGE_DIR/selector-1.tar.gz"'
    )
    dist, manifest = app_packaging.produce(packaged, packaged.CMD_PACKAGE)
    packaged.completed_package = None if force else (dist, manifest)

    installed = builder_at(tmp_path)
    installed.app_repo.app_cfg_name = "dependency"
    installed.CMD_PACKAGE = installed.completed_package = None
    installed.CMD_INSTALL = "RCB_CALLBACK__INSTALL_PYTHON_WHEEL dist"
    root = recipe_directory(installed.app_repo)
    root.mkdir()
    wheel = root.parent / "dependency-1-py3-none-any.whl"
    wheel.write_bytes(b"installed")
    digest = sha256(wheel)
    atomic_json(root / "installed-wheel.json", {"filename": wheel.name, "sha256": digest})

    with mock.patch.object(app_packaging, "publish_index") as publish:
        app_packaging.publish_selected_index([installed, packaged], force=force)
    files = [(dist / name, sha) for name, sha in manifest["files"].items()]
    base = tmp_path / "sdk" / rcb_const.RCB__WHEEL_DIR_BASENAME / "gfx90a"
    publish.assert_called_once()
    index_base, inputs = publish.call_args.args
    assert index_base == base
    assert list(inputs) == [(wheel, digest), *files]


def test_auto_index_skips_run_without_new_wheels(tmp_path):
    native = builder_at(tmp_path)
    native.completed_package = (tmp_path, {"files": {"library.so": "digest", "selector-1.tar.gz": "digest"}})
    installed = builder_at(tmp_path)
    installed.completed_package = None
    with mock.patch.object(app_packaging, "index_inputs") as inputs:
        app_packaging.publish_selected_index([native, installed], force=False)
    inputs.assert_not_called()



def test_wheel_sdk_respects_targets_already_selected(tmp_path, monkeypatch):
    monkeypatch.setenv("RCB_AMDGPU_TARGETS", "gfx1100")
    reader = mock.Mock()
    reader.get_configured_and_existing_rocm_sdk_home.return_value = None
    reader.get_rocm_sdk_build_config.return_value = None
    reader.is_python_wheel_rocm_sdk_install_needed.return_value = False
    with (
        mock.patch("rockbuilder.get_rocm_home_from_python_wheel_rocm_sdk", return_value=tmp_path),
        mock.patch("rockbuilder.set_rocm_home_to_env_variables") as set_sdk,
    ):
        verify_rocm_sdk_install(reader, None, tmp_path)
    set_sdk.assert_called_once_with(tmp_path.as_posix())
    reader.get_configured_gpu_list_str.assert_not_called()


def test_package_failure_retry_and_manifest(tmp_path):
    builder = builder_at(tmp_path)
    cmd = """python -c "import os, pathlib; pathlib.Path(os.environ['RCB_PACKAGE_DIR'], 'data').write_bytes(b'one')" """
    first = app_packaging.produce(builder, cmd)
    with pytest.raises(subprocess.CalledProcessError):
        app_packaging.produce(builder, cmd + "\nexit 1")
    assert current_package(builder.app_repo) == first
    second = app_packaging.produce(builder, cmd.replace("one", "two"))
    assert (first[0] / "data").read_bytes() == b"one"
    assert current_package(builder.app_repo) == second
    (second[0] / "data").unlink()
    with pytest.raises(ValueError, match="changed artifact"):
        current_package(builder.app_repo)


@pytest.mark.parametrize("leaves_staging", [True, False])
def test_split_publishes_direct_app_path_and_preserves_last_success(tmp_path, monkeypatch, leaves_staging):
    builder = builder_at(tmp_path)
    repo = builder.app_repo
    repo.app_src_dir = tmp_path
    repo.app_version_hashtag = "main"
    builder.resolved_rocm_sdk_install_dir = tmp_path
    monkeypatch.setenv("RCB_AMDGPU_TARGETS", "gfx90a")
    old = tmp_path / "sdk/gfx90a/demo/nightly"
    old.mkdir(parents=True)
    wheel = old.parent / "demo-1-py3-none-any.whl"
    wheel.write_bytes(b"original")
    receipt = {"filename": wheel.name, "sha256": sha256(wheel), "source": source_identity(repo)}
    atomic_json(old / "installed-wheel.json", receipt)
    assert installed_wheel(repo)[0] == wheel

    device_name = "demo_device_gfx90a-1-py3-none-any.whl"

    def split(sdk, private, dist, options, version):
        assert private.read_bytes() == b"original"
        (dist / wheel.name).write_bytes(b"split")
        (dist / device_name).write_bytes(b"gfx90a")
        if leaves_staging:
            staging = dist / ".kpack_staging"
            staging.mkdir()
            (staging / "demo_gfx90a.kpack").write_bytes(b"gfx90a")

    base = tmp_path / "sdk" / rcb_const.RCB__WHEEL_DIR_BASENAME / "gfx90a"
    public_host = base / "demo" / wheel.name
    with mock.patch.object(app_packaging.therock, "split_wheel", side_effect=split):
        with mock.patch.object(app_packaging.os, "link", side_effect=OSError(errno.EXDEV, "cross-device link")):
            dist, manifest = app_packaging.produce(builder, app_packaging.SPLIT)
        assert dist == public_host.parent and not dist.is_symlink()
        assert not (base.parent / f".rockbuilder-{base.name}.lock").exists()
        assert not (base / ".packages").exists()
        assert public_host.read_bytes() == b"split"
        assert not (public_host.parent / ".kpack_staging").exists()
        assert set(manifest["files"]) == {wheel.name, device_name}
        assert current_package(repo, kpack=True) == (dist, manifest)
        assert wheel.read_bytes() == b"original"

        repo.app_cfg_name = "release"
        other = recipe_directory(repo)
        other.mkdir(parents=True)
        (other.parent / wheel.name).write_bytes(wheel.read_bytes())
        atomic_json(other / "installed-wheel.json", receipt)
        release = app_packaging.produce(builder, app_packaging.SPLIT)
        assert release[0] == dist
        assert current_package(repo, kpack=True) == release
        repo.app_cfg_name = "nightly"
        assert current_package(repo, kpack=True) == (dist, manifest)

    with mock.patch.object(app_packaging.therock, "split_wheel", side_effect=ValueError("split failed")):
        with pytest.raises(ValueError, match="split failed"):
            app_packaging.produce(builder, app_packaging.SPLIT)
    assert public_host.resolve().parent == dist
    assert current_package(repo, kpack=True) == (dist, manifest)


def test_two_recipes_keep_separate_generations(tmp_path):
    first = builder_at(tmp_path)
    second = builder_at(tmp_path)
    second.app_repo.app_cfg_name = "release"
    assert recipe_directory(first.app_repo) != recipe_directory(second.app_repo)


def test_kpack_recipes_share_app_directory_and_replace_only_their_files(tmp_path, monkeypatch):
    builder = builder_at(tmp_path)
    repo = builder.app_repo
    builder.resolved_rocm_sdk_install_dir = builder.app_src_dir_path = tmp_path
    monkeypatch.setenv("RCB_AMDGPU_TARGETS", "gfx90a")
    wheel = "demo-1-py3-none-any.whl"
    selector = "demo-1.tar.gz"
    outputs = {wheel: b"first"}

    def package_sdk(source, sdk, dist):
        for name, content in outputs.items():
            (dist / name).write_bytes(content)
        return next(iter(outputs))

    monkeypatch.setattr(therock_packaging, "package_sdk", package_sdk)
    first = app_packaging.produce(builder, app_packaging.SDK)
    repo.app_cfg_name = "release"
    outputs[selector] = b"selector"
    outputs[wheel] = b"different"
    with pytest.raises(ValueError, match="Conflicting distributions"):
        app_packaging.produce(builder, app_packaging.SDK)
    dist = first[0]
    assert (dist / wheel).read_bytes() == b"first"
    assert not (dist / selector).exists()
    outputs[wheel] = b"first"
    release = app_packaging.produce(builder, app_packaging.SDK)
    repo.app_cfg_name = "nightly"
    assert current_package(repo, kpack=True) == first
    outputs = {"demo-2-py3-none-any.whl": b"second"}
    app_packaging.produce(builder, app_packaging.SDK)
    repo.app_cfg_name = "release"
    assert current_package(repo, kpack=True) == release
    outputs = {"demo-2.tar.gz": b"updated selector"}
    app_packaging.produce(builder, app_packaging.SDK)
    published = {p.name for p in dist.iterdir() if not p.name.startswith(".")}
    assert published == {"demo-2-py3-none-any.whl", "demo-2.tar.gz"}
    assert not list(dist.parent.glob("package-*"))


@pytest.mark.parametrize("portable_rename", [False, True])
def test_republish_legacy_package_and_index_as_directories(tmp_path, monkeypatch, portable_rename):
    builder = builder_at(tmp_path)
    repo = builder.app_repo
    builder.CMD_PACKAGE = app_packaging.SDK
    builder.completed_package = None
    builder.resolved_rocm_sdk_install_dir = builder.app_src_dir_path = tmp_path
    monkeypatch.setenv("RCB_AMDGPU_TARGETS", "gfx90a")
    if portable_rename:
        monkeypatch.setattr(app_packaging, "exchange_directories", lambda staged, public: False)
    base = tmp_path / "sdk" / rcb_const.RCB__WHEEL_DIR_BASENAME / "gfx90a"
    legacy = base / ".packages/demo/nightly"
    old = legacy / "package-first/dist"
    old.mkdir(parents=True)
    filename = "demo-1-py3-none-any.whl"
    (old / filename).write_bytes(b"old")
    manifest = {"recipe": "nightly", "files": {filename: sha256(old / filename)}}
    atomic_json(old.parent / "manifest.json", manifest)
    (legacy / "dist").symlink_to("package-first/dist", target_is_directory=True)
    public = base / "demo"
    public.symlink_to(".packages/demo/nightly/dist", target_is_directory=True)
    app_packaging.publish_selected_index([builder], force=True)
    indexed = base / "demo" / filename
    assert indexed.read_bytes() == b"old" and not public.is_symlink()
    assert (base / "index.html").is_file()

    def package_sdk(source, sdk, dist):
        (dist / filename).write_bytes(b"new")
        return filename

    monkeypatch.setattr(therock_packaging, "package_sdk", package_sdk)
    builder.completed_package = app_packaging.produce(builder, builder.CMD_PACKAGE)
    assert current_package(repo, kpack=True) == builder.completed_package
    assert (public / filename).read_bytes() == b"new" and not public.is_symlink()
    assert (public / ".indexed" / filename).read_bytes() == b"old"
    assert ".indexed/" in (public / "index.html").read_text()
    if portable_rename:
        # Simulate an interrupted target-directory switch, then retry publication.
        builder.completed_package = None
        base.rename(base.with_name(f".rockbuilder-{base.name}.previous"))
    app_packaging.publish_selected_index([builder], force=True)
    assert indexed.read_bytes() == b"new"
    assert ".indexed/" not in (public / "index.html").read_text()
    assert not (public / ".indexed").exists()
    assert not base.with_name(f".rockbuilder-{base.name}.previous").exists()


def test_reindex_preserves_unselected_app_wheels(tmp_path):
    root = tmp_path / "target"
    app = root / "demo"
    app.mkdir(parents=True)
    wheel = app / "demo-1-py3-none-any.whl"
    wheel.write_bytes(b"packaged")
    atomic_json(app / app_packaging.KPACK_MANIFEST, {"recipe": {"files": {wheel.name: sha256(wheel)}}})
    dependency = tmp_path / "dependency-1-py3-none-any.whl"
    dependency.write_bytes(b"installed")
    app_packaging.publish_index(root, [(wheel, sha256(wheel)), (dependency, sha256(dependency))])
    assert wheel.name in (app / "index.html").read_text()
    with pytest.raises(ValueError, match="changed artifact"):
        app_packaging.publish_index(root, [(dependency, "incorrect")])
    assert wheel.name in (app / "index.html").read_text()

    app_packaging.publish_index(root, [(dependency, sha256(dependency))])
    assert wheel.read_bytes() == b"packaged"
    assert "demo/" not in (root / "index.html").read_text()
    assert "href=" not in (app / "index.html").read_text()


def test_index_collision_keeps_previous_snapshot(tmp_path):
    files = []
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "demo-1-py3-none-any.whl"
        path.write_bytes(name.encode())
        files.append((path, sha256(path)))
    root = tmp_path / "repo"
    app_packaging.publish_index(root, files[:1])
    original = (root / "demo/index.html").read_bytes()
    with pytest.raises(ValueError, match="Conflicting distributions"):
        app_packaging.publish_index(root, files)
    assert (root / "demo/index.html").read_bytes() == original
    assert (root / "demo" / files[0][0].name).read_bytes() == b"one"


def test_missing_sdk_checkout_reports_packager_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_tools/build_python_packages.py.*--src-dir"):
        therock_packaging.package_sdk(tmp_path, tmp_path / "sdk", tmp_path / "dist")


def test_prepared_sdk_build_must_match_install(tmp_path, monkeypatch):
    (tmp_path / "build_tools").mkdir()
    (tmp_path / "build_tools/build_python_packages.py").touch()
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "rcb_therock.txt").write_text("[therock]\nbuild_hash = installed\n")
    (tmp_path / "rcb_therock.txt").write_text("[therock]\nbuild_hash = different\n")
    monkeypatch.setenv("RCB_AMDGPU_TARGETS", "gfx90a")
    monkeypatch.setenv("RCB_PACKAGE_THEROCK_BUILD", str(tmp_path))
    with pytest.raises(ValueError, match="does not match"):
        therock_packaging.package_sdk(tmp_path, sdk, tmp_path)


@pytest.mark.parametrize("prepared", [False, True])
def test_sdk_packager_uses_recipe_checkout(tmp_path, monkeypatch, prepared):
    source = tmp_path / "TheRock"
    sdk = tmp_path / "sdk"
    dist = tmp_path / "output"
    build = tmp_path / "artifacts-build" if prepared else source / "build"
    for directory in (source / "build_tools", sdk / ".info", build, dist):
        directory.mkdir(parents=True)
    for directory in (sdk, build):
        (directory / "rcb_therock.txt").write_text("[therock]\nbuild_hash=abcdef01\n")
    (sdk / ".info/version").write_text("10.4.0")
    info = build / "artifacts/base_lib_generic/base/aux-overlay/stage/share/therock"
    info.mkdir(parents=True)
    (info / "therock_manifest.json").write_text('{"the_rock_commit":"abcdef01","flags":{"KPACK_SPLIT_ARTIFACTS":true}}')
    (info / "dist_info.json").write_text('{"dist_amdgpu_targets":"gfx90a;gfx1100"}')
    packager = source / "build_tools/build_python_packages.py"
    packager.touch()
    monkeypatch.setenv("RCB_AMDGPU_TARGETS", "gfx90a;gfx1100")
    monkeypatch.delenv("RCB_SDK_PACKAGE_VERSION", raising=False)
    monkeypatch.delenv("RCB_PACKAGE_THEROCK_BUILD", raising=False)
    if prepared:
        monkeypatch.setenv("RCB_PACKAGE_THEROCK_BUILD", str(build))

    def run(args, *, env, cwd, check):
        assert cwd == build and check
        if args[0] == "cmake":
            assert args == ["cmake", "--build", build, "--target", "therock-artifacts"]
        else:
            assert args[1:4] == [packager, "--artifact-dir", build / "artifacts"]
            assert args[6:] == ["--version", "10.4.0+abcdef01", "--linux-amdgpu-families", "gfx1100,gfx90a"]
            assert env["THEROCK_PACKAGING_KPACK_OBJCOPY"] == str(sdk / "llvm/bin/llvm-objcopy")
            assert "PYTHONPATH" not in env
            output = Path(args[5]) / "dist"
            output.mkdir()
            (output / "rocm-10.4.0+abcdef01.tar.gz").touch()
            with ZipFile(output / "rocm_sdk_core-10.4.0+abcdef01-py3-none-any.whl", "w"):
                pass

    with mock.patch.object(subprocess, "run", side_effect=run) as runner:
        assert therock_packaging.package_sdk(source, sdk, dist) == "rocm-10.4.0+abcdef01.tar.gz"
    assert runner.call_count == (1 if prepared else 2)


def test_splitter_uses_selected_sdk_python_modules(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    kpack = sdk / "share/rocm-kpack/python"
    bootstrap = sdk / "share/rocm-bootstrap/python"
    command = kpack / "rocm_kpack/tools/split_python_wheels.py"
    command.parent.mkdir(parents=True)
    (kpack / "rocm_kpack/__init__.py").touch()
    command.write_text("from rocm_bootstrap.package_metadata import package_owner\nprint(package_owner)\n")
    metadata = bootstrap / "rocm_bootstrap/package_metadata.py"
    metadata.parent.mkdir(parents=True)
    (metadata.parent / "__init__.py").touch()
    metadata.write_text("package_owner = 'from selected SDK'\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "other"))
    python, env = therock_packaging.tool_environment(sdk=sdk)
    output = subprocess.check_output([python, "-m", "rocm_kpack.tools.split_python_wheels"], cwd=tmp_path, env=env)
    assert output.strip() == b"from selected SDK"
    metadata.unlink()
    with pytest.raises(FileNotFoundError, match="rocm-bootstrap.*development SDK"):
        therock_packaging.tool_environment(sdk=sdk)
    command.unlink()
    with pytest.raises(FileNotFoundError, match="split_python_wheels.py.*development SDK"):
        therock_packaging.tool_environment(sdk=sdk)


def test_publish_index_without_sdk_or_checkout(tmp_path):
    wheel = tmp_path / "demo-1+local-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    base = tmp_path / "wheels"
    app_packaging.publish_index(base, [(wheel, sha256(wheel))])
    assert not (base / "index").exists() and not (base / "simple").exists()
    assert not (base.parent / f".rockbuilder-{base.name}.lock").exists()
    assert (base / "demo" / wheel.name).read_bytes() == b"wheel"
    assert 'href="demo/"' in (base / "index.html").read_text()
    assert f'{wheel.name.replace("+", "%2B")}#sha256={sha256(wheel)}' in (base / "demo/index.html").read_text()
    other = tmp_path / "Other_Pkg-1.tar.gz"
    other.write_bytes(b"source")
    app_packaging.publish_index(base, [(other, sha256(other))])
    assert not (base / "demo").exists()
    assert 'href="other-pkg/"' in (base / "index.html").read_text()
    assert 'Other_Pkg-1.tar.gz#sha256=' in (base / "other-pkg/index.html").read_text()


def test_readelf_error_even_when_exit_status_is_zero(tmp_path):
    wheel = tmp_path / "sdk.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("bin/sample", b"\x7fELF")
    result = subprocess.CompletedProcess([], 0, "", "the PHDR segment is not covered by a LOAD segment")
    with mock.patch.object(subprocess, "run", return_value=result):
        with pytest.raises(ValueError, match="PHDR"):
            therock_packaging.validate_elf_headers(wheel)


def test_legacy_record_and_damaged_payload(tmp_path):
    wheel = tmp_path / "demo.whl"
    record = "demo-1.dist-info/RECORD"
    for payload in (b"good", b"oops"):
        with ZipFile(wheel, "w") as archive:
            archive.writestr("data", payload)
            digest = hashlib.sha256(b"good").hexdigest()
            archive.writestr(record, f"data,sha256={digest},4\n")
        if payload == b"good":
            verify_split_record(wheel)
            original = wheel.read_bytes()
            verify_split_record(wheel)
            assert wheel.read_bytes() == original
            with ZipFile(wheel) as archive:
                assert f"{record},,\n".encode() in archive.read(record)
        else:
            with pytest.raises(ValueError, match="checksum"):
                verify_split_record(wheel)


def test_stale_or_missing_device_dependency(tmp_path):
    host = tmp_path / "demo-1.0-py3-none-linux_x86_64.whl"
    metadata = {"Provides-Extra": ["device-gfx1100", "device-all"],
                "Requires-Dist": ['demo-device-gfx1100 == 1.0; extra == "device-gfx1100"']}
    with mock.patch.object(therock_packaging, "wheel_metadata") as read:
        read.return_value.get_all.side_effect = lambda key, default: metadata.get(key, default)
        with pytest.raises(ValueError, match="missing or incompatible"):
            therock_packaging.validate_split(tmp_path, host, "demo-device", ["gfx1100"])
        with pytest.raises(ValueError, match="missing device coverage"):
            therock_packaging.validate_split(tmp_path, host, "demo-device", ["gfx90a"])
