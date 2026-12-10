#!/usr/bin/env python

import argparse
import configparser
from email.errors import HeaderParseError
from email.headerregistry import Address
import sys
import os
import time
import platform
import math
import shutil
import subprocess
import lib_python.app_builder as app_builder
import rockbuilder_cfg as rcb_cfg_writer
import lib_python.rcb_cfg_reader as rcb_cfg_reader
import lib_python.rcb_constants as rcb_const
from lib_python.utils import get_rocm_home_from_python_wheel_rocm_sdk
from lib_python.utils import set_rocm_home_to_env_variables
from lib_python.utils import install_rocm_sdk_from_python_wheels
from lib_python.utils import get_rocm_sdk_env_variables
from lib_python.utils import verify_env__python
from lib_python.utils import get_python_wheel_rocm_sdk_gpu_list_str
from lib_python.utils import get_os_memory_info
from lib_python.repo_management import get_sdk_dir_name, get_wheel_install_base_dir
from pathlib import Path, PurePosixPath


def printout_rock_builder_info():
    print("RockBuilder " + rcb_const.RCB__VERSION)
    print("")
    print("RCB_HOME_DIR: " + os.environ["RCB_HOME_DIR"])
    print("RCB_SRC_DIR: " + os.environ["RCB_SRC_DIR"])
    print("RCB_BUILD_DIR: " + os.environ["RCB_BUILD_DIR"])


def printout_build_env_info():
    printout_rock_builder_info()
    print("Build environment:")
    print("-----------------------------")
    if rcb_const.RCB__ENV_VAR__ROCM_SDK_ROCM_HOME_DIR in os.environ:
        print(rcb_const.RCB__ENV_VAR__ROCM_SDK_ROCM_HOME_DIR + ": " +
              os.environ[rcb_const.RCB__ENV_VAR__ROCM_SDK_ROCM_HOME_DIR])
    else:
        print(rcb_const.RCB__ENV_VAR__ROCM_SDK_ROCM_HOME_DIR + ": not defined")
    if "RCB_PYTHON_PATH" in os.environ:
        print("RCB_PYTHON_PATH: " + os.environ["RCB_PYTHON_PATH"])
    else:
        print("RCB_PYTHON_PATH: not defined")
    print("PATH: " + os.environ["PATH"])
    print("-----------------------------")
    time.sleep(1)


# if the app_name is full path to cfg file, return it
# othetwise assume that project name is "apps/app_name.cfg"
def get_app_cfg_path(rock_builder_home_dir: Path, fname: str):
    ret = None
    if fname:
        if fname.endswith(rcb_const.RCB__APP_CFG_FILE_SUFFIX):
            ret = Path(fname)
        else:
            fname_base = f"{fname}" + rcb_const.RCB__APP_CFG_FILE_SUFFIX
            ret = (
                Path(rock_builder_home_dir) /
                     rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME /
                     fname_base
            )
        ret = ret.resolve()
    return ret


# if the fname is full path to cfg file, return it
# othetwise assume that project name is "apps/fname.cfg"
def get_app_list_cfg_path(rock_builder_home_dir: Path, fname: str):
    ret = None
    if fname:
        if fname.endswith(rcb_const.RCB__APP_LIST_CFG_FILE_SUFFIX):
            ret = Path(fname)
        else:
            fname_base = f"{fname}" + rcb_const.RCB__APP_LIST_CFG_FILE_SUFFIX
            ret = (
                Path(rock_builder_home_dir) /
                     rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME /
                     fname_base
            )
        ret = ret.resolve()
    return ret


def get_app_or_app_list_config(rock_builder_home_dir: Path, fname: str):
    ret = None

    cfg_path = get_app_cfg_path(rock_builder_home_dir, fname)
    if not cfg_path or not cfg_path.exists():
        cfg_path = get_app_list_cfg_path(rock_builder_home_dir, fname)
    if cfg_path:
        ret = app_builder.ConfigReader(cfg_path)
    return ret

def create_argument_parser_with_basic_options(rock_builder_home_dir,
                                              default_src_base_dir: Path):
    # create an argument parser object
    parser = argparse.ArgumentParser(description="ROCKBuilder")

    # add non-positional arguments requiring a "--flag"
    parser.add_argument(
        "--init",
        action="store_true",
        help="Execute applications init command to initialize the project. Executed by default always",
        default=False,
    )
    parser.add_argument(
        "--clean", action="store_true", help="Execute applications clean command to remove build files", default=False
    )
    parser.add_argument(
        "--checkout",
        action="store_true",
        help="Execute applications checkout command to get source files",
        default=False,
    )
    parser.add_argument(
        "--hipify",
        action="store_true",
        help="Execute applications hipify command to modify source files after checkout",
        default=False,
    )
    parser.add_argument(
        "--pre_config",
        action="store_true",
        help="Execute applications pre-config command",
        default=False,
    )
    parser.add_argument(
        "--config",
        action="store_true",
        help="Execute applications config command",
        default=False,
    )
    parser.add_argument(
        "--post_config",
        action="store_true",
        help="Execute applications post-config command",
        default=False,
    )
    parser.add_argument(
        "--build", action="store_true", help="Execute applications build command", default=False
    )
    parser.add_argument(
        "--install", action="store_true", help="Execute applications install command", default=False
    )
    parser.add_argument(
        "--post_install",
        action="store_true",
        help="Execute applications post-install command",
        default=False,
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        help="Specify exact directory where to checkout source code for app config is specified instead of application list.",
        default=None,
    )
    parser.add_argument(
        "--src-base-dir",
        type=Path,
        help=("Source base; SDK providers use <BASE>/sdks/<APP_CONFIG_NAME>, "
              "other apps use <BASE>/<SDK_DIR_NAME>/<APP_CONFIG_NAME>."),
        default=default_src_base_dir,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Base directory for SDK- and GPU-specific wheel output",
        default=rock_builder_home_dir / "packages" / "whl",
    )
    # add positional arguments not requiring a "--flag"
    parser.add_argument("config_file", type=str, help="Specify path to a app or app_list config file that specify which apps are build. For example: apps/pytorch.apps ")
    return parser


# This argument parser is used to parse the project list.
# This is needed to do first before parsing other arguments
# because we need to add the --<project-name>-version arguments for the second parser that
# is used to parse all possible parameters.
def get_app_list_manager(rock_builder_home_dir: Path, default_src_base_dir: Path):
    ret = None

    parser = create_argument_parser_with_basic_options(rock_builder_home_dir, default_src_base_dir)
    args, unknown = parser.parse_known_args()
    if not args.config_file:
	    args.config_file = rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME / "core.apps"
    cfg_info = get_app_or_app_list_config(rock_builder_home_dir, args.config_file)
    ret = app_builder.RockExternalProjectListManager(rock_builder_home_dir,
                                                     cfg_info)
    return ret

def get_app_cfg_base_name_without_extension(fname: str):
    ret = os.path.basename(fname)
    ret = os.path.splitext(ret)[0]
    return ret

# create user parameter parser
def create_build_argument_parser(
    rock_builder_home_dir, default_src_base_dir: Path, app_list
):
    parser = create_argument_parser_with_basic_options(rock_builder_home_dir, default_src_base_dir)
    # add application version arguments 
    for ii, prj_item in enumerate(app_list):
        base_name = get_app_cfg_base_name_without_extension(prj_item)
        arg_name = "--" + base_name + "-version"
        # print("arg_name: " + arg_name)
        parser.add_argument(
            "--" + base_name + "-version",
            help = base_name + " version used for the operations",
            default=None,
        )
    return parser


def parse_build_arguments(parser):
    # parse command line parameters
    args = parser.parse_args()
    if (
        ("--checkout" in sys.argv)
        or ("--clean" in sys.argv)
        or ("--init" in sys.argv)
        or ("--hipify" in sys.argv)
        or ("--pre_config" in sys.argv)
        or ("--config" in sys.argv)
        or ("--post_config" in sys.argv)
        or ("--build" in sys.argv)
        or ("--install" in sys.argv)
        or ("--post_install" in sys.argv)
    ):
        # If cmd_phase argument is specified:
        #
        # 1) we will execute the command even if the stamp file exist.
        # 2) we will clean all cmd-phase stamps remaining that phase.
        #    Because init function is always called, we need to have
        #    separate flag to indicate whether "--init" was given as a parameter.
        if ("--init" in sys.argv):
            args.cmd_init_force_exec = True
        else:
            args.cmd_init_force_exec = False
        args.cmd_any_force_exec = True
        print("checkout/init/clean/hipify/pre_config/config/post_config/build/install/post_install argument specified")
    else:
        args.cmd_init_force_exec = False
        args.cmd_any_force_exec = False
        # print("Action not specified.(checkout/init/clean/hipify/pre_config/config/post_config/build/install/post_install)")
        # print("Using default values")
        # enable everything except clean
        args.clean = False
        args.init = True
        args.checkout = True
        args.hipify = True
        args.pre_config = True
        args.config = True
        args.post_config = True
        args.build = True
        args.install = True
        args.post_install = True
    # force the hipify step always as a part of the checkout
    if args.checkout:
        args.hipify = True

    return args


# Check whether clean is the only explicitly enabled build action.
# Input: parsed command-line arguments containing all build action flags.
# Returns: True only for a clean-only invocation.
# Example: "--clean" returns True while "--clean --build" returns False.
def is_clean_only(args):
    other_actions = (
        args.init,
        args.checkout,
        args.hipify,
        args.pre_config,
        args.config,
        args.post_config,
        args.build,
        args.install,
        args.post_install,
    )
    ret = args.clean and not any(other_actions)
    return ret


def printout_build_arguments(args):
    # printout arguments enabled
    print("Actions Enabled: ")
    print("    clean:        ", args.clean)
    print("    init:         ", args.init)
    print("    checkout:     ", args.checkout)
    print("    hipify:       ", args.hipify)
    print("    pre_config:   ", args.pre_config)
    print("    config:       ", args.config)
    print("    post_config:  ", args.post_config)
    print("    build:        ", args.build)
    print("    install:      ", args.install)
    print("    post_install: ", args.post_install)
    print("Application: ", args.config_file)


def get_config_reader(rock_builder_home_dir: Path,
                     rock_builder_build_dir: Path):
    # read and set up env based on to rockbuilder.cfg file if it exist
    ret = None
    try:
        ret = rcb_cfg_reader.RCBConfigReader(rock_builder_home_dir,
                                             rock_builder_build_dir)
    except:
        # it's ok to not to find the config
        pass
    return ret


# do all build steps for given process
def do_therock(prj_builder, args):
    ret = False
    if prj_builder is not None:
        if prj_builder.is_build_enabled_on_current_os():
            # setup first the project specific environment variables
            prj_builder.printout("start")
            clean_only = is_clean_only(args)
            if not clean_only:
                prj_builder.do_env_setup()
            exec_next_phase = False
            # print("do_env_setup done")

            # then do all possible commands requested for the project
            # multiple steps possible, so do not use else's here

            # init command differs from others
            # and will be executed always even if not arg flag is specified
            # It can be used to execute a script that can be used for example
            # to set an environment variable for the revision to be checked out
            if not clean_only:
                prj_builder.printout("init")
                prj_builder.init(
                    args.cmd_init_force_exec,
                    args.cmd_any_force_exec,
                )
                if args.cmd_init_force_exec:
                    exec_next_phase = True
            if args.clean:
                prj_builder.printout("clean")
                prj_builder.clean(args.cmd_init_force_exec, args.cmd_any_force_exec)
            if args.checkout or exec_next_phase:
                prj_builder.printout("checkout")
                prj_builder.checkout(args.cmd_init_force_exec, args.cmd_any_force_exec)
                # enable hipify always when doing the code checkout
                # even if it is not requested explicitly to be it's own command
                args.hipify = True
                #if args.cmd_any_force_exec: exec_next_phase = True
            if args.hipify or exec_next_phase:
                prj_builder.printout("hipify")
                prj_builder.hipify(args.cmd_init_force_exec, args.cmd_any_force_exec)
                #if args.cmd_any_force_exec: exec_next_phase = True
            if args.pre_config or exec_next_phase:
                prj_builder.printout("pre_config")
                prj_builder.pre_config(args.cmd_init_force_exec, args.cmd_any_force_exec)
                if args.cmd_any_force_exec: exec_next_phase = True
            if args.config or exec_next_phase:
                prj_builder.printout("config")
                prj_builder.config(args.cmd_init_force_exec, args.cmd_any_force_exec)
                if args.cmd_any_force_exec: exec_next_phase = True
            if args.post_config or exec_next_phase:
                prj_builder.printout("post_config")
                prj_builder.post_config(args.cmd_init_force_exec, args.cmd_any_force_exec)
                if args.cmd_any_force_exec: exec_next_phase = True
            if args.build or exec_next_phase:
                prj_builder.printout("build")
                prj_builder.build(args.cmd_init_force_exec, args.cmd_any_force_exec)
                if args.cmd_any_force_exec: exec_next_phase = True
            if args.install or exec_next_phase:
                prj_builder.printout("install")
                prj_builder.install(args.cmd_init_force_exec, args.cmd_any_force_exec)
                if args.cmd_any_force_exec: exec_next_phase = True
            if args.post_install or exec_next_phase:
                prj_builder.printout("post_install")
                prj_builder.post_install(args.cmd_init_force_exec, args.cmd_any_force_exec)
                if args.cmd_any_force_exec: exec_next_phase = True
            # in the end restore original environment variables
            # so that they do not cause problem for next possible project handled
            if not clean_only:
                prj_builder.undo_env_setup()
            #prj_builder.printout("done")
            print("Success: " + prj_builder.app_cfg_base_name)
            ret = True
        else:
            print("Builing of project disabled in applications config file")
            print("by using one of the following properties:")
            print("    " + rcb_const.RCB__APP_CFG__KEY__PROP_BUILD_DISABLE)
            print("    " + rcb_const.RCB__APP_CFG__KEY__PROP_BUILD_DISABLE_LINUX)
            print("    " + rcb_const.RCB__APP_CFG__KEY__PROP_BUILD_DISABLE_WINDOWS)
            prj_builder.printout("skip")
            ret = True
    return ret

def verify_rockbuilder_config(rcb_cfg_reader):
    if rcb_cfg_reader:
        gpu_list = rcb_cfg_reader.get_configured_gpu_list()
    if not rcb_cfg_reader or not gpu_list:
        if rcb_const.RCB__ENV_VAR_DISABLE_ROCM_SDK_CHECK in os.environ:
            return
        print("Rockbuilder is not yet configured, launching config UI")
        time.sleep(1)
        saved_cfg = rcb_cfg_writer.show_and_process_selections()
        if saved_cfg:
            print("ROCM SDK and target GPU configured ok.")
        else:
            print("ROCM SDK and target GPU configure failed.")
            sys.exit(1)


def is_valid_git_user_name(value):
    """Return whether a Git user name contains meaningful printable text."""
    normalized_value = value.strip() if isinstance(value, str) else ""
    ret = bool(normalized_value) and all(
        character.isprintable() for character in normalized_value
    )
    return ret


def is_valid_git_user_email(value):
    """Return whether a Git email is a complete RFC-style address."""
    normalized_value = value.strip() if isinstance(value, str) else ""
    ret = False
    if normalized_value and not any(
        character.isspace() for character in normalized_value
    ):
        try:
            parsed_address = Address(addr_spec=normalized_value)
            ret = parsed_address.addr_spec == normalized_value
        except (HeaderParseError, ValueError):
            ret = False
    return ret


def get_global_git_config_value(key):
    """Return a global Git configuration value, or None when it is unset."""
    result = subprocess.run(
        ["git", "config", "--global", "--get", key],
        capture_output=True,
        text=True,
    )
    ret = None
    if result.returncode == 0:
        ret = result.stdout.strip()
    elif result.returncode != 1:
        error_message = result.stderr.strip()
        raise RuntimeError(
            f"Failed to read global Git configuration {key}: "
            f"{error_message}"
        )
    return ret


def set_global_git_config_value(key, value):
    """Set a global Git configuration value."""
    result = subprocess.run(
        ["git", "config", "--global", key, value],
        capture_output=True,
        text=True,
    )
    ret = result.returncode == 0
    if not ret:
        error_message = result.stderr.strip()
        print(
            f"Failed to set global Git configuration {key}: "
            f"{error_message}"
        )
    return ret


def verify_git_identity():
    """Ensure Git has a valid global identity before repositories are used."""
    user_name = get_global_git_config_value("user.name")
    user_email = get_global_git_config_value("user.email")
    name_is_valid = is_valid_git_user_name(user_name)
    email_is_valid = is_valid_git_user_email(user_email)
    ret = name_is_valid and email_is_valid

    if not ret:
        print(
            "Git user.name and user.email must be configured before "
            "RockBuilder can continue."
        )
        if not sys.stdin.isatty():
            print(
                "RockBuilder cannot prompt for Git identity in a "
                "non-interactive session."
            )
            print("Configure it with:")
            print('    git config --global user.name "Your Name"')
            print('    git config --global user.email "you@example.com"')
            sys.exit(1)

        try:
            if not name_is_valid:
                user_name = input("Git user.name: ").strip()
            if not email_is_valid:
                user_email = input("Git user.email: ").strip()
        except EOFError:
            print("Git identity configuration cancelled: no input received.")
            sys.exit(1)

        if not is_valid_git_user_name(user_name):
            print(
                "Git identity configuration cancelled: user.name must "
                "contain printable non-whitespace characters."
            )
            sys.exit(1)
        if not is_valid_git_user_email(user_email):
            print(
                "Git identity configuration cancelled: user.email must "
                "be a valid email address without whitespace."
            )
            sys.exit(1)

        values_to_set = []
        if not name_is_valid:
            values_to_set.append(("user.name", user_name))
        if not email_is_valid:
            values_to_set.append(("user.email", user_email))
        for key, value in values_to_set:
            if not set_global_git_config_value(key, value):
                sys.exit(1)
        print("Global Git identity configured successfully.")
        ret = True
    return ret


def _check_cpu_count_env_variable():
    # default values
    cpu_cnt_total = os.cpu_count()
    if cpu_cnt_total <= 0:
        cpu_cnt_total = 8
    # min amount of mem reserved per build process
    moderate_min_mem_gb_per_cpu_job = 1.5
    safe_min_mem_gb_per_cpu_job = 2.5
    # cpu count available on the system
    mem_total, mem_free = get_os_memory_info()
    if mem_free:
        moderate_cpu_job_cnt_build = math.floor(mem_free / moderate_min_mem_gb_per_cpu_job)
        safe_cpu_job_cnt_build = math.floor(mem_free / safe_min_mem_gb_per_cpu_job)
    else:
        moderate_cpu_job_cnt_build = cpu_cnt_total
        safe_cpu_job_cnt_build = cpu_cnt_total

    moderate_cpu_job_cnt_build = min(moderate_cpu_job_cnt_build, cpu_cnt_total)
    moderate_cpu_job_cnt_link = math.floor(moderate_cpu_job_cnt_build / 4)
    moderate_cpu_job_cnt_link = max(1, moderate_cpu_job_cnt_link)
    safe_cpu_job_cnt_build = min(safe_cpu_job_cnt_build, cpu_cnt_total)
    safe_cpu_job_cnt_link = math.floor(safe_cpu_job_cnt_build / 5)
    safe_cpu_job_cnt_link = max(1, safe_cpu_job_cnt_link)

    os.environ[rcb_const.RCB__ENV_VAR__MODERATE_CPU_JOB_COUNT_COMPILE] = str(moderate_cpu_job_cnt_build)
    os.environ[rcb_const.RCB__ENV_VAR__MODERATE_CPU_JOB_COUNT_LINK] = str(moderate_cpu_job_cnt_link)
    os.environ[rcb_const.RCB__ENV_VAR__SAFE_CPU_JOB_COUNT_COMPILE] = str(safe_cpu_job_cnt_build)
    os.environ[rcb_const.RCB__ENV_VAR__SAFE_CPU_JOB_COUNT_LINK] = str(safe_cpu_job_cnt_link)
    print(f"os.environ[\"{rcb_const.RCB__ENV_VAR__MODERATE_CPU_JOB_COUNT_COMPILE}\"] = " + os.environ[rcb_const.RCB__ENV_VAR__MODERATE_CPU_JOB_COUNT_COMPILE])
    print(f"os.environ[\"{rcb_const.RCB__ENV_VAR__MODERATE_CPU_JOB_COUNT_LINK}\"] = " + os.environ[rcb_const.RCB__ENV_VAR__MODERATE_CPU_JOB_COUNT_LINK])
    print(f"os.environ[\"{rcb_const.RCB__ENV_VAR__SAFE_CPU_JOB_COUNT_COMPILE}\"] = " + os.environ[rcb_const.RCB__ENV_VAR__SAFE_CPU_JOB_COUNT_COMPILE])
    print(f"os.environ[\"{rcb_const.RCB__ENV_VAR__SAFE_CPU_JOB_COUNT_LINK}\"] = " + os.environ[rcb_const.RCB__ENV_VAR__SAFE_CPU_JOB_COUNT_LINK])


def _check_linux_cargo_installation():
    """Verify that Cargo is installed and available on PATH."""
    cargo_path = shutil.which("cargo")
    ret = False
    if cargo_path:
        result = subprocess.run(
            [cargo_path, "--version"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print("Error, Cargo is present but failed to run:")
            print(f"    {cargo_path} --version")
            print(result.stderr.strip())
            sys.exit(1)
        print("Cargo detected: " + result.stdout.strip())
        ret = True
    else:
        user_cargo_path = Path.home() / ".cargo" / "bin" / "cargo"
        print("Error, Cargo is not installed or not available on PATH.")
        if user_cargo_path.is_file():
            print(f"Cargo was found at: {user_cargo_path}")
            print("Load the Rust environment in the current shell:")
            print('    source "$HOME/.cargo/env"')
            print("Or add Cargo to PATH directly:")
            print('    export PATH="$HOME/.cargo/bin:$PATH"')
        else:
            print("Install Rust and Cargo for the current user with curl:")
            print(
                "    curl --proto '=https' --tlsv1.2 -sSf "
                "https://sh.rustup.rs | sh -s -- -y --profile minimal"
            )
            print("Or install them with wget:")
            print(
                "    wget -qO- https://sh.rustup.rs | "
                "sh -s -- -y --profile minimal"
            )
            print("Then load Cargo into the current shell PATH:")
            print('    source "$HOME/.cargo/env"')
            print("Or add Cargo to PATH directly:")
            print('    export PATH="$HOME/.cargo/bin:$PATH"')
        sys.exit(1)
    return ret


def _check_distro_specific_environment_variables():
    is_posix = not any(platform.win32_ver())
    distro_info = {}
    if is_posix:
        if platform.system() == "Linux":
            _check_linux_cargo_installation()
        try:
            default_gcc_target_triple = "x86_64-linux-gnu"
            # Run the command and capture output as text
            result = subprocess.run(
                ["gcc", "-dumpmachine"], 
                capture_output=True, 
                text=True, 
                check=True
            )
            # Strip trailing newlines/spaces
            cur_gcc_target_triple  = result.stdout.strip()
            if cur_gcc_target_triple != default_gcc_target_triple:
                print(f"gcc's target triple detected: {cur_gcc_target_triple}")
                if "ROCM_SDK_TARGET_TRIPLE" not in os.environ:
                    print(f"This differs from the default value: {default_gcc_target_triple}")
                    print(f"Using {cur_gcc_target_triple} if building amd-llvm for therock")
                    print(f"This is required for files in directory: /usr/libc/gcc/{cur_gcc_target_triple}")
                    os.environ["ROCM_SDK_TARGET_TRIPLE"] = cur_gcc_target_triple
                else:
                    print(f"env variable {ROCM_SDK_TARGET_TRIPLE} set, will use this for gcc target triple:")
                    print(f"    " +  os.environ["ROCM_SDK_TARGET_TRIPLE"])
            else:
                print(f"Using default gcc target triple for amd-clang build: {default_gcc_target_triple}")
        except subprocess.CalledProcessError as e:
            print("Error, failed to find the the gcc's target triple with command:")
            print("    gcc -dumpmachine")
            print(f"Error code: {e}")
            sys.exit(1)
        except FileNotFoundError:
            print("Error, gcc is not installed or not in PATH.")
            sys.exit(1)

def is_rocm_sdk_required(rock_builder_home_dir, app_list):
    """Return whether any requested application uses the ROCm SDK.

    Example:
        For only therock_dev.cfg, this returns False because that
        configuration sets PROP_PROVIDES_ROCM_SDK=YES.
    """
    ret = False
    for app_name in app_list:
        app_cfg_path = get_app_cfg_path(
            rock_builder_home_dir,
            str(app_name),
        )
        app_config = app_builder.ConfigReader(app_cfg_path)
        if not app_config.is_app_config():
            raise ValueError(
                "Expected an application configuration file: "
                + app_cfg_path.as_posix()
            )
        ret = not app_config.getboolean(
            rcb_const.RCB__APP_CFG__SECTION_APP_INFO,
            rcb_const.RCB__APP_CFG__KEY__PROP_PROVIDES_ROCM_SDK,
            fallback=False,
        )
        if ret:
            break
    return ret


def get_rockbuilder_hash(rock_builder_home_dir):
    """Return the full Git object ID for the RockBuilder revision."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD^{commit}"],
        cwd=rock_builder_home_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Could not resolve the RockBuilder Git hash: "
            + result.stderr.strip()
        )
    ret = result.stdout.strip()
    if not ret:
        raise RuntimeError("RockBuilder returned an empty Git hash")
    return ret


def configure_rockbuilder_hash_environment(rock_builder_home_dir):
    hash_env = rcb_const.RCB__ENV_VAR__ROCKBUILDER_HASH
    if hash_env not in os.environ:
        os.environ[hash_env] = get_rockbuilder_hash(
            rock_builder_home_dir
        )


def get_rockbuilder_dirty(rock_builder_home_dir):
    """Return whether the RockBuilder working tree has local changes."""
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=rock_builder_home_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Could not inspect the RockBuilder working tree: "
            + result.stderr.strip()
        )
    ret = bool(result.stdout.strip())
    return ret


def configure_rockbuilder_dirty_environment(rock_builder_home_dir):
    dirty_env = rcb_const.RCB__ENV_VAR__ROCKBUILDER_DIRTY
    if dirty_env not in os.environ:
        dirty = get_rockbuilder_dirty(rock_builder_home_dir)
        os.environ[dirty_env] = str(dirty).lower()


def configure_common_build_environment(rcb_cfg_reader):
    """Configure build settings that do not require an installed ROCm SDK."""
    _check_distro_specific_environment_variables()
    _check_cpu_count_env_variable()
    configure_rockbuilder_hash_environment(rcb_const.RCB__ROOT_DIR)
    configure_rockbuilder_dirty_environment(rcb_const.RCB__ROOT_DIR)
    sanitizer = None
    if rcb_cfg_reader is not None:
        # Read the configured TheRock mode: NONE, HOST_ASAN, or ASAN.
        configured_sanitizer = rcb_cfg_reader.get_therock_sanitizer()
        if configured_sanitizer:
            sanitizer = configured_sanitizer
    sanitizer_env = rcb_const.RCB__ENV_VAR__THEROCK_SANITIZER
    if sanitizer and sanitizer_env not in os.environ:
        os.environ[sanitizer_env] = sanitizer


def configure_gpu_targets_from_config(rcb_cfg_reader):
    """Export configured GPU targets without inspecting an installed SDK."""
    target_env = rcb_const.RCB__ENV_VAR__AMDGPU_TARGETS
    if target_env not in os.environ:
        gpu_list_str = rcb_cfg_reader.get_configured_gpu_list_str()
        if gpu_list_str:
            os.environ[target_env] = gpu_list_str
        else:
            print("Could not get a list of configured target GPUs")
            sys.exit(1)


# Ensures that rocm_sdk install exists or will be installed by using
# the method that has been saved to rockbuilder.cfg.
def verify_rocm_sdk_install(rcb_cfg_reader, app_manager, rock_builder_home_dir):
    """Verify or build the configured ROCm SDK."""
    default_src_base_dir = rcb_const.get_app_src_base_dir()
    rocm_home = rcb_cfg_reader.get_configured_and_existing_rocm_sdk_home()
    build_config = rcb_cfg_reader.get_rocm_sdk_build_config()
    if rocm_home:
        configure_gpu_targets_from_config(rcb_cfg_reader)
        installed_sdk = get_rocm_sdk_env_variables(
            Path(rocm_home), False, False
        )
        if installed_sdk:
            if build_config:
                os.environ[
                    rcb_const.RCB__ENV_VAR__ROCM_SDK_INSTALL_DIR
                ] = rocm_home
            set_rocm_home_to_env_variables(rocm_home)
            return
    if build_config:
        apps_dir = Path(rock_builder_home_dir) / rcb_const.RCB__APP_CFG_DEFAULT_DIR_BASENAME
        if build_config not in rcb_cfg_writer.discover_therock_build_configs(apps_dir):
            raise ValueError(
                f"TheRock build configuration must exist and declare "
                f"{rcb_const.RCB__APP_CFG__KEY__PROP_PROVIDES_ROCM_SDK}=YES: {build_config}"
            )
        os.environ[
            rcb_const.RCB__ENV_VAR__ROCM_SDK_INSTALL_DIR
        ] = rocm_home or ""
        print(
            "Rockbuilder is configured to use a locally built ROCm SDK: "
            + build_config
        )
        if not "RCB_AMDGPU_TARGETS" in os.environ:
            gpu_list_str = rcb_cfg_reader.get_configured_gpu_list_str()
            if gpu_list_str:
                os.environ["RCB_AMDGPU_TARGETS"] = gpu_list_str
            else:
                print("Could not get a list of configured target GPUs")
                sys.exit(1)
        env_var_arr = None
        if rocm_home:
            env_var_arr = get_rocm_sdk_env_variables(
                Path(rocm_home),
                False,
                False,
            )
        if env_var_arr:
            print("setting rocm_home")
            set_rocm_home_to_env_variables(rocm_home)
        else:
            print("")
            print("ROCM_SDK build by rockbuilder not found")
            print("...building it first... This gonna take a while ...")
            time.sleep(2)
            prj_cfg_file = get_app_cfg_path(
                rock_builder_home_dir,
                build_config,
            )
            prj_cfg_base_name = get_app_cfg_base_name_without_extension(prj_cfg_file)
            version_override = None
            prj_builder = app_manager.get_rock_app_builder(
                    rcb_const.RCB__APP_SRC_ROOT_DIR / prj_cfg_base_name,
                    prj_cfg_base_name,
                    prj_cfg_file,
                    rcb_const.RCB__APP_BUILD_ROOT_DIR,
                    version_override,
                    True
                )
            if prj_builder:
                app_list = [prj_cfg_base_name]
                arg_parser = create_build_argument_parser(rock_builder_home_dir,
                                    default_src_base_dir,
                                    app_list)
                args = parse_build_arguments(arg_parser)
                do_therock(prj_builder, args)
                rocm_home = prj_builder.resolved_rocm_sdk_install_dir
                if rocm_home is None:
                    raise RuntimeError(
                        "TheRock build did not resolve an install directory"
                    )
                rocm_home = rocm_home.as_posix()
                set_rocm_home_to_env_variables(rocm_home)
    else:
        rocm_sdk_wheel_server_url = rcb_cfg_reader.get_python_wheel_rocm_sdk_server_url()
        if rocm_sdk_wheel_server_url:
            inst_wheels = rcb_cfg_reader.is_python_wheel_rocm_sdk_install_needed()
            if inst_wheels:
                rocm_home = install_rocm_sdk_from_python_wheels(rcb_cfg_reader)
            else:
                rocm_home = get_rocm_home_from_python_wheel_rocm_sdk()
            if rocm_home:
                set_rocm_home_to_env_variables(rocm_home.as_posix())
                # set target GPUs to environment variable if not set earlier
                if not "RCB_AMDGPU_TARGETS" in os.environ:
                    # get list of gpus that are supported by the currently installed
                    # python wheel based rocm sdk
                    gpu_list_str = get_python_wheel_rocm_sdk_gpu_list_str()
                    if gpu_list_str:
                        print("python wheel rocm-sdk RCB_AMDGPU_TARGETS: " + gpu_list_str)
                        os.environ["RCB_AMDGPU_TARGETS"] = gpu_list_str
                    else:
                        print("Python wheel based ROCM SDK install failed")
                        print("Could not get a list of configured target GPUs.")
                        print("   Python wheel server url: " + rocm_sdk_wheel_server_url)
                        sys.exit(1)
                else:
                    print("Failed to install ROCM_SDK from python wheels")
                    print("   Python wheel server url: " + rocm_sdk_wheel_server_url)
                    sys.exit(1)
        else:
            if not "RCB_AMDGPU_TARGETS" in os.environ:
                gpu_list_str = rcb_cfg_reader.get_configured_gpu_list_str()
                if gpu_list_str:
                    os.environ["RCB_AMDGPU_TARGETS"] = gpu_list_str
			# use installed rocm sdk from the location specified by the rockbuilder.cfg
            env_var_arr = None
            rocm_home = rcb_cfg_reader.get_configured_and_existing_rocm_sdk_home()
            if rocm_home:
                # check whether the rocm sdk has been configured ok in this location
                env_var_arr = get_rocm_sdk_env_variables(Path(rocm_home), False, False)
                if env_var_arr:
                    set_rocm_home_to_env_variables(rocm_home)
                else:
                    print("Failed to use ROCM_SDK from location configured in " + rcb_const.RCB__CFG__BASE_FILE_NAME)
                    print("   ROCM_SDK location searched: " + rocm_home)
                    sys.exit(1)
            else:
                print("Could not read ROCM_HOME from configuration file: ")
                print("    " + rcb_const.RCB__CFG__BASE_FILE_NAME)
                sys.exit(1)


def prepare_build_environment(
    rcb_cfg_reader,
    app_manager,
    rock_builder_home_dir,
    app_list,
):
    """Prepare options and acquire an SDK only when applications need it."""
    configure_common_build_environment(rcb_cfg_reader)
    sdk_check_disabled = (
        rcb_const.RCB__ENV_VAR_DISABLE_ROCM_SDK_CHECK in os.environ
    )
    sdk_required = is_rocm_sdk_required(
        rock_builder_home_dir,
        app_list,
    )
    if sdk_required and not sdk_check_disabled:
        verify_rocm_sdk_install(
            rcb_cfg_reader,
            app_manager,
            rock_builder_home_dir,
        )
    elif rcb_cfg_reader is not None:
        configure_gpu_targets_from_config(rcb_cfg_reader)
    set_amdgpu_base_targets_environment()


def set_amdgpu_base_targets_environment():
    """Export selected GPU architectures without feature qualifiers.

    Example:
        For RCB_AMDGPU_TARGETS=gfx90a:xnack+;gfx1100, this exports
        RCB_AMDGPU_BASE_TARGETS=gfx90a;gfx1100 and returns None.
    """
    target_env = rcb_const.RCB__ENV_VAR__AMDGPU_TARGETS
    base_target_env = (
        rcb_const.RCB__ENV_VAR__AMDGPU_BASE_TARGETS
    )
    configured_targets = os.environ.get(target_env, "")
    base_targets = []
    for configured_target in configured_targets.split(";"):
        base_target = configured_target.split(":", 1)[0]
        if base_target and base_target not in base_targets:
            base_targets.append(base_target)
    if base_targets:
        os.environ[base_target_env] = ";".join(base_targets)
    else:
        os.environ.pop(base_target_env, None)


def get_workspace_sdk_dir_name(config_reader, clean_only=False):
    """Read the selected SDK installation directory name without installing or building it for --clean."""
    configured_home = config_reader.get_configured_and_existing_rocm_sdk_home() if config_reader else None
    active_home = os.environ.get(rcb_const.RCB__ENV_VAR__ROCM_SDK_ROCM_HOME_DIR)
    rocm_home = (configured_home or active_home) if clean_only else (active_home or configured_home)
    if not rocm_home and config_reader and config_reader.get_python_wheel_rocm_sdk_server_url():
        rocm_home = get_rocm_home_from_python_wheel_rocm_sdk()
    return get_sdk_dir_name(Path(rocm_home) if rocm_home else None)


def main():
    is_posix = not any(platform.win32_ver())
    rocm_sdk_local_build_needed = False
    
    rock_builder_home_dir = rcb_const.get_rock_builder_root_dir()
    rock_builder_build_dir = rcb_const.get_app_build_base_dir()
    default_src_base_dir = rcb_const.get_app_src_base_dir()
    os.environ["RCB_HOME_DIR"] = rock_builder_home_dir.as_posix()
    os.environ["RCB_BUILD_DIR"] = rock_builder_build_dir.as_posix()
    
    verify_env__python()
    verify_git_identity()

    rcb_cfg_reader = get_config_reader(rock_builder_home_dir,
                              rock_builder_build_dir)
    verify_rockbuilder_config(rcb_cfg_reader)
    if not rcb_cfg_reader:
		# read the configure again if the configuration was only done above
        rcb_cfg_reader = get_config_reader(rock_builder_home_dir,
                                           rock_builder_build_dir)
    app_manager = get_app_list_manager(rock_builder_home_dir, default_src_base_dir)

    app_list = app_manager.get_external_app_list()
    print(app_list)

    arg_parser = create_build_argument_parser(rock_builder_home_dir,
                                    default_src_base_dir,
                                    app_list)
    args = parse_build_arguments(arg_parser)
    if not is_clean_only(args):
        prepare_build_environment(
            rcb_cfg_reader,
            app_manager,
            rock_builder_home_dir,
            app_list,
        )
    rocm_home = os.environ.get(
        rcb_const.RCB__ENV_VAR__ROCM_SDK_ROCM_HOME_DIR
    )
    wheel_install_base_dir = get_wheel_install_base_dir(
        args.output_dir,
        Path(rocm_home) if rocm_home else None,
        os.environ.get(rcb_const.RCB__ENV_VAR__AMDGPU_TARGETS),
    )

    sdk_dir_name = None
    if is_rocm_sdk_required(rock_builder_home_dir, app_list):
        sdk_dir_name = get_workspace_sdk_dir_name(rcb_cfg_reader, clean_only=is_clean_only(args))

    # add output dir to environment variables
    if args.src_dir:
        # single project case with optional src_dir specified
        parent_dir = args.src_dir.parent
        if parent_dir == args.src_dir:
            print("Error, --src-dir parameter is not allowed to be a root-directory")
            sys.exit(1)
        os.environ["RCB_SRC_DIR"] = parent_dir.as_posix()
    else:
        # directory where each apps source code is checked out
        os.environ["RCB_SRC_DIR"] = args.src_base_dir.as_posix()
    os.environ["RCB_ARTIFACT_EXPORT_DIR"] = (
        wheel_install_base_dir.as_posix()
    )

    # store the arguments to dictionary to make it easier to get "app_name"-version parameters
    args_dict = args.__dict__
    printout_build_arguments(args)
    #verify_build_env(args, is_posix, rock_builder_home_dir, rock_builder_build_dir)
    printout_build_env_info()

    for ii, prj_item in enumerate(app_list):
        print(f"    Project [{ii}]: {prj_item}")

    # small delay to allow user to see env variable printouts before the build starts
    time.sleep(1)

    if not app_manager.config_info.is_app_config():
        # process all apps specified in the core_project.pcfg
        if args.src_dir:
            print('\nError, "--src-dir" parameter requires also to specify a single app.cfg file')
            print('Alternatively you could use the "--src-base-dir" parameter.')
            print("")
            sys.exit(1)
        for ii, prj_item in enumerate(app_list):
            print(f"[{ii}]: {prj_item}")
            # argparser --> Keyword for parameter "--my-project-version=xyz" = "my_app_version"
            prj_cfg_file = get_app_cfg_path(rock_builder_home_dir, app_list[ii])
            prj_cfg_base_name = get_app_cfg_base_name_without_extension(prj_cfg_file)
            prj_version_keyword = prj_cfg_base_name + "_version"
            prj_version_keyword = prj_version_keyword.replace("-", "_")
            version_override = args_dict[prj_version_keyword]
            # when issuing a command for all apps, we assume that the src_base_dir
            # is the base source directory under each project specific directory is checked out.
            prj_builder = app_manager.get_rock_app_builder(
                args.src_base_dir / prj_cfg_base_name,
                prj_cfg_base_name,
                prj_cfg_file,
                wheel_install_base_dir,
                version_override,
                True,
                sdk_dir_name=sdk_dir_name,
                preserve_source_dir=bool(args.src_dir),
            )
            if prj_builder is None:
                print("Error, could not get a project builder")
                sys.exit(1)
            else:
                do_therock(prj_builder, args)
    else:
        # process only a single project cfg file
        # argparser --> Keyword for parameter "--my-project-version=xyz" = "my_app_version"
        prj_cfg_file = get_app_cfg_path(rock_builder_home_dir, args.config_file)
        prj_cfg_base_name = get_app_cfg_base_name_without_extension(prj_cfg_file)
        prj_version_keyword = prj_cfg_base_name + "_version"
        prj_version_keyword = prj_version_keyword.replace("-", "_")
        version_override = args_dict[prj_version_keyword]
        if args.src_dir:
            # source checkout dir = "--src-dir"
            prj_builder = app_manager.get_rock_app_builder(
                args.src_dir,
                prj_cfg_base_name,
                prj_cfg_file,
                wheel_install_base_dir,
                version_override,
                True,
                sdk_dir_name=sdk_dir_name,
                preserve_source_dir=bool(args.src_dir),
            )
        else:
            # source checkout dir = "--src-base-dir" / app_name
            prj_builder = app_manager.get_rock_app_builder(
                args.src_base_dir / prj_cfg_base_name,
                prj_cfg_base_name,
                prj_cfg_file,
                wheel_install_base_dir,
                version_override,
                True,
                sdk_dir_name=sdk_dir_name,
                preserve_source_dir=bool(args.src_dir),
            )
        if prj_builder:
            do_therock(prj_builder, args)
        else:
            print("Error, failed to find the target project.")
            sys.exit(1)

if __name__ == "__main__":
    main()
