"""Locate and verify installed wheels and packaged outputs for a recipe."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import lib_python.rcb_constants as rcb_const


KPACK_MANIFEST = ".rockbuilder-packages.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    ret = digest.hexdigest()
    return ret


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def kpack_base_directory(repo):
    original = repo.wheel_install_base_dir
    ret = original.parent.with_name(rcb_const.RCB__WHEEL_DIR_BASENAME) / original.name
    return ret


def recipe_directory(repo, *, kpack=False):
    # Only older kpack publications use a separate per-recipe directory.
    base = kpack_base_directory(repo) / ".packages" if kpack else repo.wheel_install_base_dir
    ret = (base / repo.app_name / repo.app_cfg_name).resolve()
    return ret


def existing_recipe_file(repo, filename, *, kpack=False):
    ret = recipe_directory(repo, kpack=kpack) / filename
    if not ret.is_file():
        wheels = repo.wheel_install_base_dir
        sdk = wheels.parent.parent
        base = sdk.parent
        # The old default included whl in --output-dir. An explicit output directory was used as supplied.
        old_sdk_dirs = [sdk]
        if base.resolve() == Path(__file__).resolve().parents[1] / "packages":
            old_sdk_dirs.insert(0, base / rcb_const.RCB__WHEEL_DIR_BASENAME / sdk.name)
        if not kpack:
            old_sdk_dirs.insert(0, sdk / rcb_const.RCB__WHEEL_DIR_BASENAME)
        for old_sdk in old_sdk_dirs:
            old = old_sdk / wheels.name / repo.app_name / repo.app_cfg_name / filename
            if old.is_file():
                ret = old.resolve()
                break
    return ret


def source_identity(repo):
    revision = None
    if (repo.app_src_dir / ".git").exists():
        revision = subprocess.check_output(["git", "-C", repo.app_src_dir, "rev-parse", "HEAD"], text=True).strip()
    sdk = os.environ.get("ROCM_HOME")
    sdk_record = Path(sdk) / "rcb_therock.txt" if sdk else None
    ret = {"revision": revision, "version": repo.app_version_hashtag, "python": sys.implementation.cache_tag,
           "sdk_record": sha256(sdk_record) if sdk_record and sdk_record.is_file() else None}
    return ret


def read_record(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run --single-phase --install to record the input wheel.")
    ret = json.loads(path.read_text(encoding="utf-8"))
    return ret


def verified_file(path, digest):
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Missing or changed artifact: {path}")
    return path


def installed_wheel(repo, check_source=True):
    record = existing_recipe_file(repo, "installed-wheel.json")
    receipt = read_record(record)
    if check_source and receipt["source"] != source_identity(repo):
        raise ValueError(f"{repo.app_cfg_name}: checkout or Python changed since wheel install. Rerun --install.")
    wheel = verified_file(record.parent.parent / receipt["filename"], receipt["sha256"])
    ret = (wheel, receipt)
    return ret


def copy_wheel(source, target_dir):
    # Replace the file as a whole because an active package phase may have hard-linked the previous wheel.
    with tempfile.TemporaryDirectory(dir=target_dir) as directory:
        wheel = Path(shutil.copy2(source, directory))
        ret = sha256(wheel)
        wheel.replace(target_dir / wheel.name)
    return ret


def record_installed_wheel(repo, filename, digest):
    root = recipe_directory(repo)
    root.mkdir(parents=True, exist_ok=True)
    receipt = {"filename": filename, "sha256": digest, "source": source_identity(repo)}
    atomic_json(root / "installed-wheel.json", receipt)


def recorded_generation(repo, kpack):
    latest = recipe_directory(repo, kpack=kpack) / "dist"
    if kpack and latest.is_symlink():
        generation = latest.resolve(strict=True).parent
    else:
        pointer = existing_recipe_file(repo, "current.json", kpack=kpack)
        if not pointer.is_file():
            raise FileNotFoundError(f"{repo.app_cfg_name}: no completed package in {pointer.parent}. Run --package.")
        generation = pointer.parent / read_record(pointer)["generation"]
    manifest = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
    ret = (generation / "dist", manifest)
    return ret


def current_package(repo, *, kpack=False, verify_contents=True):
    manifest = None
    if kpack:
        dist = kpack_base_directory(repo).resolve() / repo.app_name
        record = dist / KPACK_MANIFEST
        if not dist.is_symlink() and record.is_file():
            manifest = read_record(record).get(repo.app_cfg_name)
    if manifest is None:
        dist, manifest = recorded_generation(repo, kpack)
    receipt = existing_recipe_file(repo, "installed-wheel.json")
    if manifest.get("input") and receipt.exists() and read_record(receipt) != manifest["input"]:
        raise ValueError(f"{repo.app_cfg_name}: installed wheel changed. Rerun --package.")
    for name, digest in manifest["files"].items():
        path = dist / name
        if verify_contents:
            verified_file(path, digest)
        elif not path.is_file():
            raise FileNotFoundError(path)
    ret = (dist, manifest)
    return ret
