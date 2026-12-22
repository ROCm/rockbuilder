"""Produce packages in a private directory and publish validated distributions together."""
import ctypes
import errno
import os
from pathlib import Path
from html import escape
import shlex
import shutil
import sys
import tempfile
from urllib.parse import quote

from packaging.utils import parse_sdist_filename, parse_wheel_filename

from lib_python import therock_packaging as therock
from lib_python.utils import run_hook
from lib_python.package_artifacts import (
    KPACK_MANIFEST, atomic_json, current_package, installed_wheel, kpack_base_directory, read_record, recipe_directory,
    sha256, verified_file,
)

SPLIT = "RCB_CALLBACK__KPACK_SPLIT_PYTHON_WHEEL"
SDK = "RCB_CALLBACK__PACKAGE_THEROCK_SDK"
INDEX_RECORD = ".rockbuilder-index.json"


def split_wheel_options(command, app_name):
    """Fill omitted overlay and device package names before any splitter flags."""
    ret_arr = shlex.split(command)[1:]
    if not ret_arr or ret_arr[0].startswith("--"):
        ret_arr.insert(0, f"{app_name}/")
    if len(ret_arr) == 1 or ret_arr[1].startswith("--"):
        ret_arr.insert(1, f"amd-{app_name}-device")
    return ret_arr


def retain_other_recipes(dist, public, manifest):
    """Keep other recipes' distributions when publishing into a shared app directory."""
    records = {}
    if not public.is_symlink() and public.is_dir() and any(public.iterdir()):
        if (public / KPACK_MANIFEST).is_file():
            records = read_record(public / KPACK_MANIFEST)
        else:
            # An index-created project directory can later become an app's package directory.
            owned = {public / INDEX_RECORD, public / "index.html"}
            for source, _ in indexed_files(public):
                owned.update((source, source.parent))
            if not (public / INDEX_RECORD).is_file() or any(path not in owned for path in public.rglob("*")):
                raise ValueError(f"Cannot replace {public}: files outside the package or index records")
    records.pop(manifest["recipe"], None)
    retained = {name: digest for record in records.values() for name, digest in record["files"].items()}
    for name, digest in retained.items():
        if name in manifest["files"]:
            if manifest["files"][name] != digest:
                raise ValueError(f"Conflicting distributions named {name} in {public}")
        else:
            source = verified_file(public / name, digest)
            dest = dist / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(source, dest)
    records[manifest["recipe"]] = manifest
    atomic_json(dist / KPACK_MANIFEST, records)


def exchange_directories(staged, public):
    """Use Linux's atomic directory exchange when the OS and filesystem support it."""
    ret = False
    if sys.platform == "linux":
        exchange = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if exchange is not None:
            at_fdcwd, rename_exchange = -100, 2
            ret = exchange(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(public), rename_exchange) == 0
            error = ctypes.get_errno()
            if not ret and error not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                raise OSError(error, os.strerror(error), str(public))
    return ret


def link_or_copy(source, dest):
    """Keep index entries on the same inode where supported, including large device wheels."""
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def recover_directory(public, temporary):
    previous = public.with_name(f".rockbuilder-{public.name}.previous")
    if os.path.lexists(previous):
        if os.path.lexists(public):
            previous.rename(temporary / f".superseded-{public.name}")
        else:
            previous.rename(public)


def replace_directory(staged, public):
    if not os.path.lexists(public):
        staged.rename(public)
    elif not exchange_directories(staged, public):
        previous = public.with_name(f".rockbuilder-{public.name}.previous")
        public.rename(previous)
        try:
            staged.rename(public)
        except BaseException:
            previous.rename(public)
            raise
        previous.rename(staged)


def publish_package_directory(staged, public, manifest):
    base = public.parent
    recover_directory(base, staged.parent)
    base.mkdir(exist_ok=True)
    recover_directory(public, staged.parent)
    if not public.is_symlink() and public.exists() and not public.is_dir():
        raise ValueError(f"Expected a publication directory at {public}")
    retain_other_recipes(staged, public, manifest)
    # The project page may share the app directory. Keep the last indexed wheels available
    # until the entire selected build succeeds, including when --no-package-index is used.
    if (base / "index.html").is_file() or (public / INDEX_RECORD).is_file():
        write_project_index(staged, indexed_files(public), base)
    replace_directory(staged, public)


def produce(builder, command):
    repo = builder.app_repo
    callback = command.split()[0]
    kpack = callback in (SPLIT, SDK)
    root = kpack_base_directory(repo).resolve() if kpack else recipe_directory(repo)
    work = root.parent if kpack else root
    work.mkdir(parents=True, exist_ok=True)
    generation = Path(tempfile.mkdtemp(prefix="package-", dir=work))
    dist = generation / "dist"
    dist.mkdir()
    manifest = {"recipe": repo.app_cfg_name, "targets": [], "host": None, "input": None}
    try:
        if kpack:
            sdk = builder.resolved_rocm_sdk_install_dir or Path(os.environ["ROCM_HOME"])
            manifest["targets"] = therock.targets()
            if (sdk / "rcb_therock.txt").is_file():
                manifest["therock"] = therock.build_record(sdk)["build_hash"]
            if callback == SPLIT:
                wheel, receipt = installed_wheel(repo)
                # Pin the inode for the duration of the split, including concurrent installs.
                private = generation / wheel.name
                try:
                    os.link(wheel, private)
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
                    shutil.copyfile(wheel, private)
                verified_file(private, receipt["sha256"])
                options = split_wheel_options(command, repo.app_name)
                therock.split_wheel(sdk, private, dist, options, builder.sdk_wheel_version)
                staging = dist / ".kpack_staging"
                if staging.is_dir():
                    shutil.rmtree(staging)
                private.unlink()
                manifest.update(host=wheel.name, input=receipt, sdk_wheel_version=builder.sdk_wheel_version)
            else:
                manifest["host"] = therock.package_sdk(builder.app_src_dir_path, sdk, dist)
        else:
            run_hook(command, Path(os.path.expandvars(str(builder.cmd_execution_dir))),
                     dict(os.environ, RCB_PACKAGE_DIR=str(dist)))
        files = sorted(dist.rglob("*"))
        if any(file.is_symlink() for file in files):
            raise ValueError("Package commands must stage self-contained files")
        manifest["files"] = {file.relative_to(dist).as_posix(): sha256(file) for file in files if file.is_file()}
        if not manifest["files"]:
            raise ValueError(f"{repo.app_cfg_name}: CMD_PACKAGE produced no files in {dist}")
        if kpack:
            public = root / repo.app_name
            publish_package_directory(dist, public, manifest)
        else:
            public = dist
            atomic_json(generation / "manifest.json", manifest)
            atomic_json(root / "current.json", {"generation": generation.name})
    except BaseException:
        shutil.rmtree(generation)
        raise
    if kpack:
        shutil.rmtree(generation)
    print(f"Packaged {repo.app_cfg_name} in {public}")
    ret = (public, manifest)
    return ret


def index_inputs(builders):
    for builder in builders:
        if builder.CMD_PACKAGE:
            kpack = builder.CMD_PACKAGE.split()[0] in (SPLIT, SDK)
            dist, manifest = builder.completed_package or current_package(builder.app_repo, kpack=kpack)
            for name, digest in manifest["files"].items():
                yield dist / name, digest
        else:
            wheel, receipt = installed_wheel(builder.app_repo, check_source=False)
            yield wheel, receipt["sha256"]


def publish_selected_index(builders, *, force):
    """Publish the selected recipes together if this run produced a wheel or the user requested an index."""
    if force or any(
        name.endswith(".whl")
        for builder in builders if builder.completed_package
        for name in builder.completed_package[1]["files"]
    ):
        selected = [
            builder for builder in builders
            if builder.CMD_PACKAGE or
            (builder.CMD_INSTALL and "RCB_CALLBACK__INSTALL_PYTHON_WHEEL" in builder.CMD_INSTALL.split())
        ]
        roots = {kpack_base_directory(builder.app_repo) for builder in selected}
        if len(roots) != 1:
            raise ValueError(f"Expected outputs for one SDK and target set, found {sorted(roots)}")
        publish_index(roots.pop(), index_inputs(selected))


def write_index_page(directory, links):
    lines = [f'<a href="{escape(href)}">{escape(label)}</a><br>' for label, href in sorted(links)]
    html = "\n".join(["<!DOCTYPE html>", "<html><body>", *lines, "</body></html>", ""])
    page = directory / "index.html"
    # An existing page in the staging tree can be hard-linked to the live export.
    page.unlink(missing_ok=True)
    page.write_text(html, encoding="utf-8")


def indexed_files(project):
    ret_arr = []
    if (project / INDEX_RECORD).is_file():
        for path, digest in read_record(project / INDEX_RECORD).items():
            relative = Path(path)
            if relative.parent not in (Path("."), Path(".indexed")) or not path.endswith((".whl", ".tar.gz", ".zip")):
                raise ValueError(f"Invalid distribution path in {project / INDEX_RECORD}: {path}")
            source = project / relative
            if source.is_symlink() or source.parent.is_symlink():
                raise ValueError(f"Expected an indexed distribution inside {project}: {path}")
            ret_arr.append((source, digest))
    return ret_arr


def packaged_files(project):
    package = project / KPACK_MANIFEST
    records = read_record(package) if package.is_file() else {}
    ret = {name: digest for record in records.values() for name, digest in record["files"].items()}
    return ret


def write_project_index(project, inputs, base):
    """Publish verified wheel/sdist links at the normalized project URL."""
    project.mkdir(exist_ok=True)
    owned = packaged_files(project)
    record = {}
    links = []
    for source, digest in inputs:
        dest = project / source.name
        # A package-only run can replace an app wheel while the index still serves its previous bytes.
        if os.path.lexists(dest) and owned.get(source.name) != digest:
            dest = project / ".indexed" / source.name
            if dest.parent.is_symlink():
                raise ValueError(f"Expected an index directory inside {project}")
            dest.parent.mkdir(exist_ok=True)
        if dest.is_symlink():
            raise ValueError(f"Expected a regular distribution file: {dest}")
        if not dest.exists():
            if source.is_relative_to(base):
                link_or_copy(source, dest)
            else:
                shutil.copyfile(source, dest)
        verified_file(dest, digest)
        path = dest.relative_to(project).as_posix()
        record[path] = digest
        links.append((source.name, f"{quote(path)}#sha256={digest}"))
    write_index_page(project, links)
    atomic_json(project / INDEX_RECORD, record)


def clear_project_index(project):
    """Remove the previous selection from staging, keeping distributions owned by app recipes."""
    owned = packaged_files(project)
    for path, _ in indexed_files(project):
        if path.relative_to(project).as_posix() not in owned:
            path.unlink(missing_ok=True)
    (project / INDEX_RECORD).unlink()
    (project / "index.html").unlink(missing_ok=True)
    archived = project / ".indexed"
    if archived.is_dir() and not any(archived.iterdir()):
        archived.rmdir()
    if not any(project.iterdir()):
        project.rmdir()


def publish_index(base, inputs):
    """Publish the target directory itself as a self-contained PEP 503 index."""
    base = base.resolve()
    base.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base.parent) as temporary:
        work = Path(temporary)
        recover_directory(base, work)
        staged = work / "target"
        projects = {}
        for source, digest in inputs:
            source = source.resolve(strict=True)
            if source.suffix == ".whl":
                name = parse_wheel_filename(source.name)[0]
            elif source.name.endswith((".tar.gz", ".zip")):
                name = parse_sdist_filename(source.name)[0]
            else:
                continue
            files = projects.setdefault(name, {})
            if source.name in files and files[source.name][1] != digest:
                raise ValueError(f"Conflicting distributions named {source.name}")
            files[source.name] = (source, digest)
        if not projects:
            raise ValueError("No Python distributions selected for the index")
        if base.exists():
            shutil.copytree(base, staged, symlinks=True, copy_function=link_or_copy)
            for record in staged.glob(f"*/{INDEX_RECORD}"):
                if not record.parent.is_symlink():
                    clear_project_index(record.parent)
        else:
            staged.mkdir()
        for name, files in projects.items():
            project = staged / name
            if project.is_symlink():
                project.unlink()
            write_project_index(project, files.values(), base)
        # pip requests project URLs directly. Prevent static servers from listing unselected app wheels.
        indexed_dirs = {staged / name for name in projects}
        for package in staged.glob(f"*/{KPACK_MANIFEST}"):
            if package.parent not in indexed_dirs and not package.parent.is_symlink():
                write_project_index(package.parent, [], base)
        write_index_page(staged, [(name, quote(name) + "/") for name in projects])
        replace_directory(staged, base)
    print(f"Package index: {base.as_uri()}/")
