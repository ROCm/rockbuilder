import argparse
import shlex
import shutil
import subprocess
import sys
import os
import glob
import platform
import re
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse, urlunparse, quote
import subprocess
import lib_python.rcb_constants as rcb_const
from lib_python.package_artifacts import copy_wheel, record_installed_wheel
from lib_python.utils import truncate_string

TAG_CHECKOUT = "RCB_TAG_CHECKOUT"
TAG_FILE_COPY = "RCB_TAG_FILE_COPY"
TAG_HIPIFY_DIFFBASE = "THEROCK_HIPIFY_DIFFBASE"
FILE_COPY_COMMIT_MESSAGE = "DO NOT SUBMIT: ROCKBUILDER FILE COPY"
HIPIFY_COMMIT_MESSAGE = "DO NOT SUBMIT: HIPIFY"


# Convert one metadata value into a filesystem-safe directory component.
# Input: an arbitrary string, such as "gfx90a:xnack+".
# Returns: a non-empty string containing only safe filename characters.
# Example: "gfx90a:xnack+" returns "gfx90a_xnackplus".
def _sanitize_artifact_path_component(value: str) -> str:
    ret = value.strip()
    ret = ret.replace(":xnack+", "_xnackplus")
    ret = ret.replace(":xnack-", "_xnackminus")
    ret = ret.replace(":", "_").replace("+", "plus")
    ret = re.sub(r"[^A-Za-z0-9._-]+", "_", ret)
    ret = ret.strip("._")
    if not ret:
        raise ValueError("Artifact path component must not be empty")
    return ret


# Get the sanitized name of the resolved ROCm SDK installation directory.
# Input: the ROCm SDK root directory, or None when no ROCm SDK is used.
# Returns: the filesystem-safe directory name or "no_rocm_sdk".
# Example: "/opt/rcb/rocm_dev_10_1_0_4144ab3" returns
# "rocm_dev_10_1_0_4144ab3".
def get_sdk_dir_name(rocm_home: Path | None) -> str:
    ret = "no_rocm_sdk"
    if rocm_home is not None:
        rocm_home = Path(rocm_home).resolve()
        ret = _sanitize_artifact_path_component(rocm_home.name)
    return ret


# Describe the GPU target set used to build an artifact.
# Input: a semicolon-separated string, a list of targets, or None.
# Returns: normalized targets joined by underscores, or "cpu" when empty.
# Example: "gfx90a;gfx1100" returns "gfx1100_gfx90a".
def get_gpu_artifact_id(gpu_targets: str | list[str] | None) -> str:
    ret = "cpu"
    if gpu_targets is not None:
        if isinstance(gpu_targets, str):
            gpu_targets = gpu_targets.split(";")

        normalized_targets = {
            _sanitize_artifact_path_component(target)
            for target in gpu_targets
            if target.strip()
        }
        if normalized_targets:
            ret = "_".join(sorted(normalized_targets))
    return ret


def get_wheel_install_base_dir(
    output_dir: Path,
    rocm_home: Path | None,
    gpu_targets: str | list[str] | None,
    sdk_wheel_version: str | None = None,
) -> Path:
    sdk = get_sdk_dir_name(rocm_home)
    if sdk_wheel_version:
        # Wheel SDKs of different versions all use the same _rocm_sdk_devel basename.
        sdk += "-" + _sanitize_artifact_path_component(sdk_wheel_version)
    ret = (
        Path(output_dir)
        / sdk
        / rcb_const.RCB__WHEEL_MULTIARCH_DIR_BASENAME
        / get_gpu_artifact_id(gpu_targets)
    )
    return ret


class RockProjectRepo:
    def __init__(
        self,
        wheel_install_base_dir: Path,
        app_name: str,
        app_cfg_name: str,
        app_root_dir: Path,
        app_src_dir: Path,
        app_build_dir: Path,
        app_exec_dir: Path,
        app_repo_url:str,
        app_version_hashtag:str,
        app_patch_dir_base_name: str,
        change_dir_root_arr: list[Path],
    ):
        self.wheel_install_base_dir = wheel_install_base_dir
        self.app_name = app_name
        self.app_cfg_name = app_cfg_name
        self.app_src_dir = Path(app_src_dir)
        self.app_build_dir = Path(app_build_dir)
        self.app_exec_dir = Path(app_exec_dir)
        self.app_repo_url = app_repo_url
        self.app_version_hashtag = app_version_hashtag
        self.app_patch_dir_base_name = app_patch_dir_base_name
        self.change_dir_root_arr = change_dir_root_arr
        self.orig_env_variables_hashtable = dict()
        self.is_posix = not any(platform.win32_ver())
        os.environ[rcb_const.RCB__ENV_VAR__APP_SRC_DIR] = app_src_dir.as_posix()
        os.environ[rcb_const.RCB__ENV_VAR__APP_BUILD_DIR] = app_build_dir.as_posix()
        if app_version_hashtag:
            os.environ[rcb_const.RCB__ENV_VAR__APP_VERSION] = truncate_string(app_version_hashtag, 8)
        else:
            os.environ[rcb_const.RCB__ENV_VAR__APP_VERSION] = ""

    # private methods
    def _exec_subprocess_cmd(self, exec_cmd, exec_dir, fail_fast=False):
        ret = True
        if exec_cmd is not None:
            exec_dir = self._replace_env_variables(exec_dir)
            first_token = exec_cmd.split()[0] if exec_cmd.strip() else ""
            if first_token.endswith(".py"):
                python_cmd = "python" if self.is_posix == False else "python3"
                exec_cmd = python_cmd + " " + exec_cmd
            print("exec_cmd: " + exec_cmd + ", exec_dir: " + exec_dir)
            if fail_fast and self.is_posix:
                command = ["bash", "-e", "-o", "pipefail", "-c", exec_cmd]
                result = subprocess.run(
                    command,
                    cwd=exec_dir,
                    shell=False,
                    capture_output=False,
                    text=True,
                )
            else:
                result = subprocess.run(
                    exec_cmd,
                    cwd=exec_dir,
                    # Build configurations are executable input and require shell syntax.
                    shell=True,  # nosec B602
                    capture_output=False,
                    text=True,
                )
            if result.returncode == 0:
                if result.stdout:
                    print(result.stdout)
            else:
                ret = False
                print("Operation failed")
                if result.stdout:
                    print(result.stdout)
                if result.stderr:
                    print(f"Error1: {result.stderr}")
        return ret

    def _exec_subprocess_batch_file(self, batch_file):
        ret = True
        if batch_file is not None:
            print("batch_file: " + batch_file)
            # capture_output=True --> can print output after process exist, not possible to see the output during the build time
            # capture_output=False --> can print output only during build time
            # result = subprocess.run(exec_cmd, shell=True, capture_output=True, text=True)
            result = subprocess.run(
                # Execute the batch script generated from the selected build configuration.
                [batch_file], shell=True, capture_output=False, text=True,  # nosec B602
            )
            if result.returncode == 0:
                if result.stdout:
                    print(result.stdout)
            else:
                ret = False
                print("Batch file operation failed")
                if result.stderr:
                    print(f"Error2: {result.stderr}")
        return ret

    @staticmethod
    def _get_fail_fast_batch_script(exec_cmd):
        ret_arr = ["@echo off"]
        for command in exec_cmd.splitlines():
            if command.strip():
                ret_arr.append(command)
                ret_arr.append(
                    "if errorlevel 1 exit /b %errorlevel%"
                )
        ret = "\n".join(ret_arr) + "\n"
        return ret

    def _replace_env_variables(self, cmd_str):
        ret = os.path.expandvars(cmd_str)
        # print("orig: " + cmd_str)
        # print("new: " + ret)
        return ret

    def _get_latest_file(self, path, extension=None):
        ret = None
        if path is not None:
            search_key = path.rstrip()
            if not (
                (search_key.endswith("\\"))
                or (search_key.endswith("/"))
                or (search_key.endswith("*"))
            ):
                search_key = search_key + "/"
            if extension is not None:
                search_key = search_key + extension
            list_of_files = glob.glob(search_key)
            if len(list_of_files) > 0:
                ret = max(list_of_files, key=os.path.getctime)
        print(ret)
        return ret

    def _handle_subprocess_exec_RCB_CALLBACK__RESET_APP_SRC_REPOSITORY(self, repo_path, command):
        ret = True
        try:
            result = subprocess.run(
                command,
                cwd=repo_path,
                # Only fixed Git cleanup commands from the reset callback reach this helper.
                shell=True,  # nosec B602
                check=True,         # CalledProcessError if the command fails
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True           # Decode output as text (str)
            )
            print(f"{command} success: {repo_path}")
        except subprocess.CalledProcessError as e:
            print(f"{command} failed with return code {e.returncode}")
            print("STDOUT:", e.stdout)
            print("STDERR:", e.stderr)
            ret = False
        except FileNotFoundError:
            # This catches if 'git' itself isn't found in the system's PATH
            print("Error: 'git' executable not found. Make sure Git is installed and in your system's PATH.")
            ret = False
        return ret


    def _handle_RCB_CALLBACK__RESET_APP_SRC_REPOSITORY(self, repo_path):
        ret = True
        print(rcb_const.RCB_CALLBACK__RESET_APP_SRC_REPOSITORY + ": " + str(repo_path))
        if os.path.isdir(repo_path):
            cmd_arr = [
			    "git reset --hard",
			    "git clean -xfd",
			    "git submodule foreach --recursive 'git reset --hard'",
			    "git submodule foreach --recursive 'git clean -xfd'"
			]
            for cmd in cmd_arr:
                ret = self._handle_subprocess_exec_RCB_CALLBACK__RESET_APP_SRC_REPOSITORY(repo_path, cmd)
                if not ret:
                    break
        else:
            print(f"Error: Repository path not found: '{repo_path}'")
            ret = False
        return ret

    def _handle_RCB_CALLBACK__DELETE_APP_SRC_SUBDIR(self, delete_cmd):
        ret = True
        print(delete_cmd)
        cmd_arr = delete_cmd.split()
        if len(cmd_arr) > 1:
            try:
                for item_to_delete in cmd_arr[1:]:
                    #print("file_or_dir_to_delete: " + item_to_delete)
                    item_to_delete = self.app_src_dir / item_to_delete
                    print("Deleting: " + str(item_to_delete))
                    if item_to_delete.exists():
                        if item_to_delete.is_file():
                            item_to_delete.unlink()
                        elif item_to_delete.is_dir():
                            shutil.rmtree(item_to_delete)
            except PermissionError:
                print(f"Error: Permission denied to delete: {item_to_delete}")
                ret = False
            except OSError as e:
                print(f"Error deleting: {item_to_delete}")
                ret = False
        return ret

    # 1) search the latest wheel file from certain directory
    # 2) copy wheel below the configured wheel output directory
    # 3) install wheel to current python environment
    def _handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(self, CMD_INSTALL):
        ret = False
        CMD_INSTALL_arr = CMD_INSTALL.split(maxsplit=1)
        # wheels will be installed to appname specific subfolder under base install dir
        wheel_install_target_dir = self.wheel_install_base_dir / self.app_name
        print("len(CMD_INSTALL_arr): " + str(len(CMD_INSTALL_arr)))
        if len(CMD_INSTALL_arr) == 2:
            wheel_search_path = CMD_INSTALL_arr[1].strip().strip('"')
            wheel_search_path = self._replace_env_variables(wheel_search_path)
            print("wheel_search_path: " + wheel_search_path)
            try:
                print("wheel_install_dir: " + wheel_install_target_dir.resolve().as_posix())
                # 1) search the wheel
                latest_whl = self._get_latest_file(wheel_search_path, "*.whl")
            except (OSError, RuntimeError, ValueError) as error:
                print(error)
                latest_whl = None
            if latest_whl:
                # shutil.copy will throw exception in error cases
                try:
                    print("latest_whl: " + latest_whl)
                    # 2) copy wheel
                    ret = wheel_install_target_dir.is_dir()
                    if not ret:
                        wheel_install_target_dir.mkdir(parents=True, exist_ok=True)
                    ret = wheel_install_target_dir.is_dir()
                    if ret:
                        digest = copy_wheel(Path(latest_whl), wheel_install_target_dir)
                    # 3) install wheel
                    os.environ["PIP_BREAK_SYSTEM_PACKAGES"] = "1"
                    # res = subprocess.call([ "pip", "install", latest_whl])
                    wheel_arg = shlex.quote(latest_whl) if os.name == "posix" else f'"{latest_whl}"'
                    inst_cmd = "pip uninstall -y " + wheel_arg
                    # we do not check the uninstall fails by purpose because the
                    # reason for failure is most likely that the previous version of wheel
                    # is not installed. But in cases that we do multiple builds for same
                    # wheel version with little changes, we need to do the uninstall first
                    # before we do the install for the package with same wheel version.
                    self._exec_subprocess_cmd(inst_cmd, self.app_exec_dir)
                    inst_cmd = "pip install " + wheel_arg
                    ret = self._exec_subprocess_cmd(inst_cmd, self.app_exec_dir)
                    if not ret:
                        print("Install failed for " + self.app_cfg_name)
                        print("Failed command: " + CMD_INSTALL)
                        ret = False
                    else:
                        record_installed_wheel(self, Path(latest_whl).name, digest)
                except Exception:
                    print("Python wheel copy or install failed for project: " +
                          self.app_cfg_name)
                    ret = False
            else:
                # no wheel found
                print("Failed to find python wheel from project: " + self.app_cfg_name)
                ret = False
        return ret

    def _handle_command_exec(self,
                             exec_phase_name,
                             exec_cmd,
                             cmd_exec_dir):
        ret = True
        if exec_cmd:
            exec_cmd = os.path.expandvars(exec_cmd)
            cmd_exec_dir = Path(os.path.expandvars(str(cmd_exec_dir)))
            if cmd_exec_dir:
                cmd_exec_dir = os.path.expandvars(cmd_exec_dir)
                ret = Path(cmd_exec_dir).is_dir()
        # Handle first special API command or commands:
        #  - Special commands are keywords that will trigger the execution
        #    of internal python function.
        #  - Special commands needs to be the first commands executed
        #
        #  TODO: it should be possible to have special commands also in the middle of
        #        of other commands. Instead of single windows bat file, there would be multiple
        #        bat files splitted by these special commands.
        while ((ret == True) and
               (exec_cmd is not None) and
               ((exec_cmd.startswith(rcb_const.RCB_CALLBACK__INSTALL_PYTHON_WHEEL)) or
                (exec_cmd.startswith(rcb_const.RCB_CALLBACK__DELETE_APP_SRC_SUBDIR)) or
                (exec_cmd.startswith(rcb_const.RCB_CALLBACK__RESET_APP_SRC_REPOSITORY)))):
            line_arr = exec_cmd.splitlines(True)
            special_cmd = line_arr[0]
            # then concat rest of the lines for next command to be executed
            if len(line_arr) > 1:
                exec_cmd = "".join(line_arr[1:])
            else:
                exec_cmd = None
            if special_cmd.startswith(rcb_const.RCB_CALLBACK__INSTALL_PYTHON_WHEEL):
                ret = self._handle_RCB_CALLBACK__INSTALL_PYTHON_WHEEL(special_cmd)
            elif special_cmd.startswith(rcb_const.RCB_CALLBACK__DELETE_APP_SRC_SUBDIR):
                ret = self._handle_RCB_CALLBACK__DELETE_APP_SRC_SUBDIR(special_cmd)
            elif special_cmd.startswith(rcb_const.RCB_CALLBACK__RESET_APP_SRC_REPOSITORY):
                ret = self._handle_RCB_CALLBACK__RESET_APP_SRC_REPOSITORY(self.app_src_dir)

        # then handle regular command or multiple commands
        if (ret == True) and (exec_cmd is not None):
            is_multiline = self.is_multiline_text(exec_cmd)
            if is_multiline:
                is_WINDOWS = any(platform.win32_ver())
                if is_WINDOWS:
                    # subprocess.run does not handle the execution of multiple
                    # commands together in same in dos-prompt based command shell
                    # and instead they would each need to be separated with &&
                    # which would cause each of them to be run on own shell.
                    # Therefore in case of multiple commands, we need to write them
                    # first to bat-file and then execute that bat-file.
                    os.makedirs(self.app_build_dir, exist_ok=True)
                    CMD_BUILD_file = os.path.join(
                        self.app_build_dir, exec_phase_name + ".bat"
                    )
                    batch_script = self._get_fail_fast_batch_script(exec_cmd)
                    with open(
                        CMD_BUILD_file,
                        "w",
                        encoding="utf-8",
                        newline="\n",
                    ) as file:
                        file.write(batch_script)
                    ret = self._exec_subprocess_batch_file(str(CMD_BUILD_file))
                else:
                    # bash can execute multiple commands in same subprocess.run process
                    print("------ " + exec_phase_name + " start ----------")
                    self._exec_subprocess_cmd("env", cmd_exec_dir)
                    print("------ " + exec_phase_name + " end ----------")
                    time.sleep(1)
                    ret = self._exec_subprocess_cmd(
                        exec_cmd,
                        cmd_exec_dir,
                        fail_fast=True,
                    )
            else:
                # execute just a single command
                print("------ " + exec_phase_name + " start ----------")
                self._exec_subprocess_cmd("env", cmd_exec_dir)
                print("------ " + exec_phase_name + " end ----------")
                time.sleep(1)
                ret = self._exec_subprocess_cmd(exec_cmd, cmd_exec_dir)
        return ret

    # public methods
    def exec(self, args: list[str | Path], cwd: Path, *, stdout_devnull: bool = False):
        args = [str(arg) for arg in args]
        print(f"++ Exec [{cwd}]$ {shlex.join(args)}")
        subprocess.check_call(
            args,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if stdout_devnull else None,
        )

    @staticmethod
    def rev_parse(repo_path: Path, rev: str) -> str | None:
        """Parses a revision to a commit hash, returning None if not found."""
        try:
            raw_output = subprocess.check_output(
                ["git", "rev-parse", rev], cwd=str(repo_path), stderr=subprocess.DEVNULL
            )
        except subprocess.CalledProcessError:
            return None
        return raw_output.decode().strip()

    @staticmethod
    def rev_list(repo_path: Path, revlist: str) -> list[str]:
        raw_output = subprocess.check_output(
            ["git", "rev-list", revlist], cwd=str(repo_path)
        )
        return raw_output.decode().splitlines()

    def list_submodules(
        self, repo_path: Path, *, relative: bool = False, recursive: bool = True
    ) -> list[Path]:
        """Gets paths of all submodules (recursively) in the repository."""
        recursive_args = ["--recursive"] if recursive else []
        raw_output = subprocess.check_output(
            ["git", "submodule", "status"] + recursive_args,
            cwd=str(repo_path),
        )
        lines = raw_output.decode().splitlines()
        relative_paths = [PurePosixPath(line.strip().split()[1]) for line in lines]
        if relative:
            return relative_paths
        return [repo_path / p for p in relative_paths]

    def recover_submodules_if_empty_and_index_missing(self, repo_path: Path) -> int:
        """Restore interrupted clones and return 0 on success or 1 on failure.

        Only restore missing-index, empty worktrees. Existing indexes and files
        may contain intentional changes. Report errors without propagating them.
        """
        ret = 0
        try:
            repo_path = Path(repo_path)
            modules_file = repo_path / ".gitmodules"
            if modules_file.is_file():
                result = subprocess.run(
                    ["git", "config", "--null", "--file", str(modules_file),
                     "--get-regexp", r"^submodule\..*\.path$"],
                    cwd=repo_path, capture_output=True, text=True,
                )
                if result.returncode not in (0, 1):
                    print(f"Could not read submodules in {repo_path}: {result.stderr.strip()}")
                    ret = 1
                else:
                    for record in result.stdout.split("\0"):
                        if not record:
                            continue
                        relative_path = record.split("\n", 1)[1]
                        submodule_path = repo_path / relative_path
                        resolved_path = submodule_path.resolve()
                        if resolved_path == repo_path.resolve() or not resolved_path.is_relative_to(repo_path.resolve()):
                            print(f"Submodule path escapes its repository: {submodule_path}")
                            ret = 1
                        elif (submodule_path / ".git").exists():
                            index_output = subprocess.check_output(
                                ["git", "rev-parse", "--git-path", "index"], cwd=submodule_path, text=True,
                            ).strip()
                            index_path = Path(index_output)
                            if not index_path.is_absolute():
                                index_path = submodule_path / index_path
                            if not index_path.exists():
                                if any(entry.name != ".git" for entry in submodule_path.iterdir()):
                                    print(
                                        f"Incomplete submodule checkout {submodule_path} has no index but contains files; "
                                        "inspect it manually to preserve local changes"
                                    )
                                    ret = 1
                                elif index_path.with_name(index_path.name + ".lock").exists():
                                    print(f"Incomplete submodule checkout has a Git index lock: {submodule_path}")
                                    ret = 1
                                elif self._get_in_progress_git_operation(submodule_path) is not None:
                                    print(f"Incomplete submodule checkout has an unfinished Git operation: {submodule_path}")
                                    ret = 1
                                else:
                                    print(f"Restoring interrupted submodule checkout: {submodule_path}")
                                    self.exec(
                                        ["git", "restore", "--source=HEAD", "--staged", "--worktree", "--", "."],
                                        cwd=submodule_path,
                                    )
                                    if not index_path.exists():
                                        print(f"Submodule recovery did not create its index: {submodule_path}")
                                        ret = 1
                            if ret == 0:
                                ret = self.recover_submodules_if_empty_and_index_missing(submodule_path)
                        # Uninitialized optional submodules are intentionally left alone.
                        if ret != 0:
                            break
        except Exception as error:
            print(f"Submodule checkout recovery failed in {repo_path}: {error}")
            ret = 1
        return ret

    def list_status(self, repo_path: Path) -> list[tuple[str, str]]:
        """Gets the status as a list of (status_type, relative_path)."""
        raw_output = subprocess.check_output(
            ["git", "status", "--porcelain", "-u", "--ignore-submodules"],
            cwd=str(repo_path),
        )
        lines = raw_output.decode().splitlines()
        return [tuple(line.strip().split()) for line in lines]

    def get_all_repositories(self, root_path: Path) -> list[Path]:
        """Gets all repository paths, starting with the root and then including all
        recursive submodules."""
        all_paths = self.list_submodules(root_path)
        all_paths.insert(0, root_path)
        return all_paths

    def git_config_ignore_submodules(self, repo_path: Path):
        """Sets the `submodule.<name>.ignore = true` git config option for all submodules.
        This causes all submodules to not show up in status or diff reports, which is
        appropriate for our case, since we make arbitrary changes and patches to them.
        Note that pytorch seems to somewhat arbitrarily have some already set this way.
        We just set them all.
        """
        file_path = repo_path / ".gitmodules"
        if file_path.exists():
            try:
                config_names = (
                    subprocess.check_output(
                        [
                            "git",
                            "config",
                            "--file",
                            ".gitmodules",
                            "--name-only",
                            "--get-regexp",
                            "\\.path$",
                        ],
                        cwd=str(repo_path),
                    )
                    .decode()
                    .splitlines()
                )
                for config_name in config_names:
                    ignore_name = config_name.removesuffix(".path") + ".ignore"
                    self.exec(["git", "config", ignore_name, "all"], cwd=repo_path)
                submodule_paths = self.list_submodules(
                    repo_path, relative=True, recursive=False
                )
                self.exec(
                    ["git", "update-index", "--skip-worktree"] + submodule_paths,
                    cwd=repo_path,
                )
            except Exception as e:
                # pytorch audio has empty .gitmodules file which can cause exception
                pass

    def save_repo_patches(self, repo_path: Path, patches_path: Path):
        """Updates the patches directory with any patches committed to the repository."""
        if patches_path.exists():
            shutil.rmtree(patches_path)
        # Get key revisions.
        file_copy_rev = self.rev_parse(repo_path, TAG_FILE_COPY)
        hipify_rev = self.rev_parse(repo_path, TAG_HIPIFY_DIFFBASE)
        if file_copy_rev is None:
            print(
                f"error: Could not find file-copy tag {TAG_FILE_COPY}"
            )
            sys.exit(1)
        hipified_count = 0
        if hipify_rev:
            hipified_revlist = f"{hipify_rev}..HEAD"
            base_revlist = f"{file_copy_rev}..{hipify_rev}^"
            hipified_count = len(
                self.rev_list(repo_path, hipified_revlist)
            )
        else:
            hipified_revlist = None
            base_revlist = f"{file_copy_rev}..HEAD"
        base_count = len(self.rev_list(repo_path, base_revlist))
        if hipified_count == 0 and base_count == 0:
            return
        print(
            f"Saving {patches_path} patches: {base_count} base, {hipified_count} hipified"
        )
        if base_count > 0:
            base_path = patches_path / "base"
            base_path.mkdir(parents=True, exist_ok=True)
            self.exec(
                ["git", "format-patch", "-o", base_path, base_revlist], cwd=repo_path
            )
        if hipified_count > 0:
            hipified_path = patches_path / "hipified"
            hipified_path.mkdir(parents=True, exist_ok=True)
            self.exec(
                ["git", "format-patch", "-o", hipified_path, hipified_revlist],
                cwd=repo_path,
            )

    def run_git_command(self, args, cwd=None):
        """Helper to run git commands and return output/success."""
        try:
            result = subprocess.run(
                ['git'] + args,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False
            )
            return result
        except FileNotFoundError:
            print("Error: 'git' command not found.")
            return None

    def _get_in_progress_git_operation(self, repo_path="."):
        """Return the active patch-related Git operation and state path."""
        ret = None
        for state_name in ("rebase-apply", "rebase-merge"):
            res = self.run_git_command(
                ["rev-parse", "--git-path", state_name],
                cwd=repo_path,
            )
            if res is None or res.returncode != 0:
                raise RuntimeError(
                    f"Could not inspect Git state in {repo_path}"
                )
            state_path = Path(res.stdout.strip())
            if not state_path.is_absolute():
                state_path = Path(repo_path) / state_path
            if state_path.is_dir():
                operation = "rebase"
                if (
                    state_name == "rebase-apply"
                    and not (state_path / "rebasing").exists()
                ):
                    operation = "am"
                ret = (operation, state_path.resolve())
                break
        return ret

    def check_and_resolve_in_progress_git_operation(
        self,
        repo_path=".",
    ):
        """Ask before aborting an operation that blocks patch application."""
        ret = False
        operation_info = self._get_in_progress_git_operation(repo_path)
        if operation_info is not None:
            ret = True
            operation, state_path = operation_info
            repo_path = Path(repo_path).resolve()
            abort_args = [operation, "--abort"]
            abort_command = (
                f"git -C {shlex.quote(str(repo_path))} "
                f"{operation} --abort"
            )
            print(
                f"Detected unfinished git {operation} operation in "
                f"{repo_path}"
            )
            print(f"Git operation state: {state_path}")
            if not sys.stdin.isatty():
                raise RuntimeError(
                    "Cannot apply patches with an unfinished Git operation. "
                    f"Review the repository and run `{abort_command}`."
                )
            answer = input(
                f"Abort the operation with `{abort_command}`? [y/N]: "
            )
            if answer.strip().lower() not in ("y", "yes"):
                raise RuntimeError(
                    "Patch application cancelled because the unfinished "
                    "Git operation was not aborted."
                )
            abort_res = self.run_git_command(
                abort_args,
                cwd=repo_path,
            )
            if abort_res is None or abort_res.returncode != 0:
                stderr = ""
                if abort_res is not None:
                    stderr = abort_res.stderr.strip()
                raise RuntimeError(
                    f"Failed to run `{abort_command}`: {stderr}"
                )
            operation_info = self._get_in_progress_git_operation(repo_path)
            if operation_info is not None:
                raise RuntimeError(
                    "Git operation state still exists after running "
                    f"`{abort_command}`."
                )
            print(f"Successfully ran `{abort_command}`")
        return ret

    def apply_repo_patches(self, repo_path: Path, patch_dir: Path):
        """Applies patches to a repository from the given patches directory."""
        patch_cnt = 0
        patch_files = list(patch_dir.glob("*.patch"))
        print("repo_dir: " + str(repo_path) + ", patch_dir: " + str(patch_dir))
        if patch_files:
            patch_cnt = len(patch_files)
            if patch_cnt > 0:
                # Resolve unfinished Git operations before applying patches.
                self.check_and_resolve_in_progress_git_operation(
                    str(repo_path)
                )
                # then start applying patches
                patch_files.sort(key=lambda p: p.name)
                self.exec(
                    [
                        "git",
                        "am",
                        "--ignore-whitespace",
                        "--committer-date-is-author-date",
                        "--no-gpg-sign",
                    ]
                    + patch_files,
                    cwd=repo_path,
                )
        print(f"patch count: {patch_cnt}")


    def apply_main_repository_patches(
        self, root_repo_path: Path, patches_path: Path, repo_name: str, patchset_name: str
    ):
        # Apply patches to main repository.
        self.apply_repo_patches(root_repo_path, patches_path / repo_name / patchset_name)


    def apply_submodule_patches(
        self, root_repo_path: Path, patches_path: Path, repo_name: str, patchset_name: str
    ):
        relative_sm_paths = self.list_submodules(root_repo_path, relative=True)
        for relative_sm_path in relative_sm_paths:
            self.apply_repo_patches(
                root_repo_path / relative_sm_path,
                patches_path / relative_sm_path / patchset_name,
            )


    def apply_all_patches(
        self, root_repo_path: Path, patches_path: Path, repo_name: str, patchset_name: str
    ):
        self.apply_main_repository_patches(
            root_repo_path, patches_path, repo_name, patchset_name
        )
        self.apply_submodule_patches(root_repo_path, patches_path, repo_name, patchset_name)


    # repo_hashtag_to_patches_dir_name examples:
    #
    #     "2.7.0-rc9"    --> "2.7.0"
    #     "releases/2.7" --> "releases_2.7"
    def repo_hashtag_to_patches_dir_name(self, version_ref: str) -> str:
        version_ref = version_ref.replace("/", "_")
        pos = version_ref.find("-")
        if pos != -1:
            return version_ref[:pos]
        return version_ref

    # repo_hashtag_to_patches_dir_name('2.7.0-rc9') -> '2.7.0'
    def get_app_patch_dir_root(self,
                  change_dir_root: Path,
                  app_name: str,
                  app_patch_dir_name: str) -> Path:
        app_patch_dir_name = self.repo_hashtag_to_patches_dir_name(app_patch_dir_name)
        return Path(
            change_dir_root
            / rcb_const.RCB__APP_PATCHES_DIR_BASENAME
            / app_name
            / app_patch_dir_name
        )

    def force_tag(self, repo_path: Path, tag_name: str):
        """Move a Rockbuilder-managed tag to the repository HEAD."""
        self.exec(
            ["git", "tag", "-f", tag_name, "--no-sign"],
            cwd=repo_path,
        )

    def delete_tag_if_present(self, repo_path: Path, tag_name: str):
        """Delete a stale Rockbuilder-managed tag when it exists."""
        result = self.run_git_command(
            ["rev-parse", "--verify", f"refs/tags/{tag_name}"],
            cwd=repo_path,
        )
        if result is None:
            raise RuntimeError(f"Failed to check Git tag {tag_name}")
        if result.returncode == 0:
            self.exec(
                ["git", "tag", "--delete", tag_name],
                cwd=repo_path,
            )

    def get_repo_update_path(self, repo_path: Path) -> Path:
        """Return the repository path used below changes files and patches."""
        if repo_path.resolve() == self.app_src_dir.resolve():
            return Path(self.app_name)
        return repo_path.resolve().relative_to(self.app_src_dir.resolve())

    def get_repo_file_source_dirs(self, repo_path: Path) -> list[Path]:
        """Find common and version-specific file trees for a repository."""
        repo_update_path = self.get_repo_update_path(repo_path)
        version_dir_name = self.repo_hashtag_to_patches_dir_name(
            self.app_patch_dir_base_name
        )
        for change_dir_root in self.change_dir_root_arr:
            app_files_root = (
                change_dir_root
                / rcb_const.RCB__APP_FILES_DIR_BASENAME
                / self.app_name
            )
            source_dirs = [
                app_files_root / "common" / repo_update_path,
                app_files_root / version_dir_name / repo_update_path,
            ]
            existing_dirs = [
                source_dir
                for source_dir in source_dirs
                if source_dir.is_dir()
            ]
            if existing_dirs:
                return existing_dirs
        return []

    def copy_repo_files(self, repo_path: Path) -> int:
        """Copy selected new files, commit them, and tag the result."""
        selected_files = {}
        for source_dir in self.get_repo_file_source_dirs(repo_path):
            for source_path in source_dir.rglob("*"):
                if not source_path.is_file():
                    continue
                if (
                    "__pycache__" in source_path.parts
                    or source_path.suffix == ".pyc"
                ):
                    continue
                relative_path = source_path.relative_to(source_dir)
                if ".git" in relative_path.parts:
                    raise ValueError(
                        f"File update path cannot contain .git: {source_path}"
                    )
                selected_files[relative_path] = source_path

        for relative_path in selected_files:
            destination_path = repo_path / relative_path
            if destination_path.exists():
                raise FileExistsError(
                    "File update destination already exists: "
                    f"{destination_path}"
                )

        for relative_path, source_path in selected_files.items():
            destination_path = repo_path / relative_path
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination_path)

        if selected_files:
            copied_paths = [str(path) for path in selected_files]
            self.exec(
                ["git", "add", "--"] + copied_paths,
                cwd=repo_path,
            )
            self.exec(
                [
                    "git",
                    "-c",
                    "user.name=Rockbuilder",
                    "-c",
                    "user.email=rockbuilder@localhost",
                    "commit",
                    "--no-gpg-sign",
                    "-m",
                    FILE_COPY_COMMIT_MESSAGE,
                ],
                cwd=repo_path,
            )
        self.force_tag(repo_path, TAG_FILE_COPY)
        return len(selected_files)

    def do_env_setup(self, rocm_sdk_setup_cmd_list, prj_env_setup_cmd_list):
        env_setup_cmd_list = []
        if rocm_sdk_setup_cmd_list:
            env_setup_cmd_list = rocm_sdk_setup_cmd_list
        if prj_env_setup_cmd_list:
            env_setup_cmd_list = env_setup_cmd_list + prj_env_setup_cmd_list
        if env_setup_cmd_list:
            #print(rocm_sdk_setup_cmd_list)
            #print(prj_env_setup_cmd_list)
            #print(env_setup_cmd_list)
            for key_value_str in env_setup_cmd_list:
                print(key_value_str)
                key_value_arr = key_value_str.split("=", 1)
                if len(key_value_arr) == 2:
                    env_var_key = key_value_arr[0].strip()
                    env_var_new_value = key_value_arr[1].strip()
                    env_var_old_value = os.environ.get(env_var_key)
                    if env_var_new_value:
                        # replace ${ENV_SYNTAX} with it's real values on string
                        expanded_new_value = os.path.expandvars(env_var_new_value)
                        # print("key: " + env_var_key)
                        # print("new value: " + env_var_new_value)
                        # print("new expanded value: " + expanded_new_value)
                        os.environ[env_var_key] = expanded_new_value
                    self.orig_env_variables_hashtable[env_var_key] = env_var_old_value
                else:
                    print(
                        "Error, Invalid environment variable key-value pair in project: "
                        + self.app_cfg_name
                    )
                    print("Key: " + key_value_str)
                    sys.exit(1)
        else:
            print("No environment settings specified")
        print("------ env-settings start ----------")
        self._exec_subprocess_cmd("env", ".")
        print("------ env-settings end ----------")

        # create build dir
        cur_p = Path(self.app_build_dir)
        cur_p.mkdir(parents=True, exist_ok=True)
        ret = cur_p.is_dir()
        return ret

    def undo_env_setup(self):
        #print("undo_env_setup")
        for (
            env_var_key,
            orig_env_var_value,
        ) in self.orig_env_variables_hashtable.items():
            # print("stored restore key: " + env_var_key)
            if orig_env_var_value is None:
                # print("delete: " + env_var_key)
                if env_var_key in os.environ:
                    del os.environ[env_var_key]
            else:
                # print("restore: " + env_var_key)
                # print("value: " + orig_env_var_value)
                os.environ[env_var_key] = orig_env_var_value
        return True

    def is_multiline_text(self, exec_cmd):
        return len(exec_cmd.splitlines()) > 1

    def do_init(self, CMD_INIT):
        cur_p = Path(self.app_build_dir)
        cur_p.mkdir(parents=True, exist_ok=True)
        ret = cur_p.is_dir()
        if ret:
            ret = self._handle_command_exec("init", CMD_INIT, self.app_exec_dir)
        return ret

    def do_clean(self, CMD_CLEAN):
        ret = True
        # we want to return true for the clean command even if the project has not been checked out yet
        if self.app_src_dir.is_dir() == True:
            ret = self._handle_command_exec("clean", CMD_CLEAN, self.app_exec_dir)
        return ret

    def do_checkout(
        self,
        repo_fetch_depth=1,
        repo_fetch_tags=False,
        repo_fetch_job_cnt=1,
        apply_patches_enabled=1,
        hipify_enabled=1,
        repo_remote_name="origin",
    ):
        ret = True
        print("do_checkout started")
        dot_git_subdir = self.app_src_dir / ".git"
        if dot_git_subdir.exists():
            # print(f"Not cloning repository ({dot_git_subdir} exists)")
            pass
        else:
            print(f"Cloning repository at {self.app_version_hashtag}")
            self.app_src_dir.mkdir(parents=True, exist_ok=True)
            self.exec(
                ["git", "init", "--initial-branch=main"], cwd=self.app_src_dir
            )
            self.exec(
                ["git", "config", "advice.detachedHead", "false"],
                cwd=self.app_src_dir,
            )
            self.exec(
                ["git", "remote", "add", "origin", self.app_repo_url],
                cwd=self.app_src_dir,
            )

        # fetch and checkout
        fetch_args = []
        fetch_args_main_prj_only = []
        if repo_fetch_depth:
            fetch_args.extend(["--depth", str(repo_fetch_depth)])
        if repo_fetch_tags:
            # can not go to submodule fetch
            # fetch also tags when full fetch is wanted because
            # full fetch may be wanted for apps which will checkout tags
            fetch_args_main_prj_only.extend(["--tags"])
        if repo_fetch_job_cnt:
            fetch_args.extend(["-j", str(repo_fetch_job_cnt)])
        self.exec(["git", "reset", "--hard"], cwd=self.app_src_dir)
        try:
            self.exec(
                ["git", "fetch", "--force"]
                + fetch_args + fetch_args_main_prj_only
                + ["origin", "tag", self.app_version_hashtag],
                cwd=self.app_src_dir,
            )
            self.exec(
                ["git", "checkout", self.app_version_hashtag],
                cwd=self.app_src_dir,
            )
        except:
            try:
                # no git tag available, fetch and checkout other way
                self.exec(
                    ["git", "fetch", "--force"]
                    + fetch_args + fetch_args_main_prj_only
                    + ["origin", self.app_version_hashtag],
                    cwd=self.app_src_dir,
                )
                self.exec(["git", "checkout", "FETCH_HEAD"], cwd=self.app_src_dir)
            except:
                print("Failed to checkout source code.")
                sys.exit(1)
        self.force_tag(self.app_src_dir, TAG_CHECKOUT)
        self.delete_tag_if_present(
            self.app_src_dir,
            TAG_HIPIFY_DIFFBASE,
        )
        self.copy_repo_files(self.app_src_dir)

        if apply_patches_enabled:
            # Apply base patches to main repository. Patches to
            # submodules will be applied later. This enables patches
            # to modify submodule version to be checked out.
            print("    do_checkout, app_src_dir: " + str(self.app_src_dir))
            for change_dir_root in self.change_dir_root_arr:
                full_patch_dir = self.get_app_patch_dir_root(change_dir_root,
                                                            self.app_name,
                                                            self.app_patch_dir_base_name)
                print("    do_checkout, full patch dir: " + str(full_patch_dir))
                if full_patch_dir.is_dir():
                    self.apply_main_repository_patches(
                        self.app_src_dir,
                        full_patch_dir,
                        self.app_name,
                        "base",
                    )
                    # apply patches only from the first directory that exist
                    break

        try:
            self.exec(
                ["git", "submodule", "update", "--init", "--recursive"] + fetch_args,
                cwd=self.app_src_dir,
            )
        except subprocess.CalledProcessError:
            print("    do_checkout, failed to fetch git submodules, trying to reset them first")
            try:
                self.exec(
                    ["git", "submodule", "foreach", "git", "reset", "--hard"],
                    cwd=self.app_src_dir,
                )
                self.exec(
                    ["git", "submodule", "update", "--init", "--recursive"] + fetch_args,
                    cwd=self.app_src_dir,
                )
            except subprocess.CalledProcessError:
                print("    do_checkout, failed to fetch git submodules even after resetting them")
                sys.exit(1)
        print("    do_checkout, tagging git submodules")
        for submodule_path in self.list_submodules(self.app_src_dir):
            self.force_tag(submodule_path, TAG_CHECKOUT)
            self.delete_tag_if_present(
                submodule_path,
                TAG_HIPIFY_DIFFBASE,
            )
            self.copy_repo_files(submodule_path)
        self.git_config_ignore_submodules(self.app_src_dir)
        if apply_patches_enabled:
            print(f"    do_checkout, applying patches for {self.app_name} submodules")
            for change_dir_root in self.change_dir_root_arr:
                full_patch_dir = self.get_app_patch_dir_root(change_dir_root,
                                                            self.app_name,
                                                            self.app_patch_dir_base_name)
                print("    do_checkout, submodule patch dir: " + str(full_patch_dir))
                if full_patch_dir.is_dir():
                    # Apply base patches to submodules.
                    self.apply_submodule_patches(
                        self.app_src_dir,
                        full_patch_dir,
                        self.app_name,
                        "base",
                    )
                    # apply patches only from the first directory that exist
                    break
        return ret

    def do_hipify(self, CMD_HIPIFY):
        ret = True
        print("do_hipify started")
        if CMD_HIPIFY:
            ret = self._exec_subprocess_cmd(CMD_HIPIFY, self.app_exec_dir)
            # Iterate over the base repository and all submodules. Because we process
            # the root repo first, it will not add submodule changes.
            repo_dir: Path = self.app_src_dir
            all_paths = self.get_all_repositories(repo_dir)
            for module_path in all_paths:
                status = self.list_status(module_path)
                if not status:
                    # if no changes in repo, do not try to add and commit
                    continue
                print(f"HIPIFY made changes to {module_path}: Committing")
                self.exec(["git", "add", "-A"], cwd=module_path)
                self.exec(
                    ["git", "commit", "-m", HIPIFY_COMMIT_MESSAGE, "--no-gpg-sign"],
                    cwd=module_path,
                )
                self.exec(
                    ["git", "tag", "-f", TAG_HIPIFY_DIFFBASE, "--no-sign"],
                    cwd=module_path,
                )
            print("    do_hipify, committed changes to hipified files")
        # always apply the patches from hipified directory. (even if CMD_HIPIFY was not specified in config file for project)
        print(f"    do_hipify, applying patches for {self.app_name} submodules")
        for change_dir_root in self.change_dir_root_arr:
            full_patch_dir = self.get_app_patch_dir_root(change_dir_root,
                                                        self.app_name,
                                                        self.app_patch_dir_base_name)
            print("    do_hipify, submodule patch dir: " + str(full_patch_dir))
            if full_patch_dir.is_dir():
                self.apply_all_patches(
                    self.app_src_dir,
                    full_patch_dir,
                    self.app_name,
                    "hipified",
                )
                print("    do_hipify, patches applied for submodule")
                # apply patches only from the first directory that exist
                break

        return ret

    def do_pre_config(self, CMD_PRE_CONFIG):
        return self._handle_command_exec("pre_config", CMD_PRE_CONFIG, self.app_exec_dir)

    def do_config(self, CMD_CONFIG):
        return self._handle_command_exec("config", CMD_CONFIG, self.app_exec_dir)

    def do_CMD_CMAKE_CONFIG(self, CMD_CMAKE_CONFIG):
        ret = True
        if CMD_CMAKE_CONFIG:
            CMD_CMAKE_CONFIG = os.path.expandvars(str(CMD_CMAKE_CONFIG))
            CMD_CMAKE_CONFIG = " ".join(
                line.strip()
                for line in CMD_CMAKE_CONFIG.splitlines()
                if line.strip()
            )
            CMD_CMAKE_CONFIG = "cmake -GNinja " + CMD_CMAKE_CONFIG
            ret = self._handle_command_exec(
                "CMD_CMAKE_CONFIG", CMD_CMAKE_CONFIG, self.app_build_dir
            )
        return ret

    def do_post_config(self, CMD_POST_CONFIG):
        return self._handle_command_exec(
            "post_config", CMD_POST_CONFIG, self.app_exec_dir
        )

    def do_cmake_build(self, CMD_CMAKE_CONFIG):
        ret = True
        if CMD_CMAKE_CONFIG:
            CMD_BUILD = "cmake --build " + self.app_build_dir.as_posix()
            ret = self._handle_command_exec(
                "cmake build", CMD_BUILD, self.app_build_dir
            )
        return ret

    def do_build(self, CMD_BUILD):
        return self._handle_command_exec("build", CMD_BUILD, self.app_exec_dir)

    def do_install(self, CMD_INSTALL):
        return self._handle_command_exec("install", CMD_INSTALL, self.app_exec_dir)

    # do cmake install call if there is cmake config command
    def do_cmake_install(self):
        CMD_INSTALL = "cmake --install " + self.app_build_dir.as_posix()
        ret = self._handle_command_exec(
            "cmake install", CMD_INSTALL, self.app_build_dir
        )
        return ret

    def do_post_install(self, CMD_POST_INSTALL):
        ret = self._handle_command_exec("post_install",
                            CMD_POST_INSTALL,
                            self.app_exec_dir)
        return ret

    def do_save_patches(self):
        ret = True
        # Patches are always saved under the first changes root.
        change_dir_root = self.change_dir_root_arr[0]
        full_patch_dir = self.get_app_patch_dir_root(change_dir_root,
                                                    self.app_name,
                                                    self.app_patch_dir_base_name)
        self.save_repo_patches(self.app_src_dir, full_patch_dir / self.app_name)
        relative_sm_paths = self.list_submodules(self.app_src_dir, relative=True)
        for relative_sm_path in relative_sm_paths:
            self.save_repo_patches(
                self.app_src_dir / relative_sm_path, full_patch_dir / relative_sm_path
            )
        return ret
