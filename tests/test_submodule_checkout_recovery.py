import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lib_python.rcb_constants as rcb_const
from lib_python.app_builder import RockProjectBuilder
from lib_python.repo_management import RockProjectRepo


def git(repo, *args):
    ret = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return ret.stdout.strip()


def commit(repo, message):
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", message)


class SubmoduleCheckoutRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.seed = self.root / "seed"
        self.seed.mkdir()
        git(self.seed, "init", "-q")
        (self.seed / "CMakeLists.txt").write_text("project(Fixture NONE)\n", encoding="utf-8")
        git(self.seed, "add", ".")
        commit(self.seed, "Source fixture")
        self.pin = git(self.seed, "rev-parse", "HEAD")
        self.parent = self.root / "parent with spaces"
        self.parent.mkdir()
        git(self.parent, "init", "-q")
        self.child = self.parent / "child with spaces"
        self.add_submodule(self.parent, self.child.name)
        git(self.root, "clone", "--no-checkout", str(self.seed), str(self.child))
        self.repo = object.__new__(RockProjectRepo)
        self.repo.app_src_dir = self.parent
        self.repo.app_exec_dir = self.parent

    def add_submodule(self, parent, child_name):
        git(parent, "config", "-f", ".gitmodules", "submodule.fixture.path", child_name)
        git(parent, "config", "-f", ".gitmodules", "submodule.fixture.url", str(self.seed))
        git(parent, "add", ".gitmodules")
        git(parent, "update-index", "--add", "--cacheinfo", f"160000,{self.pin},{child_name}")
        commit(parent, "Record submodule fixture")

    def index(self, repo):
        ret = Path(git(repo, "rev-parse", "--git-path", "index"))
        if not ret.is_absolute():
            ret = repo / ret
        return ret

    def assert_restored(self, repo):
        self.assertEqual((repo / "CMakeLists.txt").read_text(), "project(Fixture NONE)\n")
        self.assertTrue(self.index(repo).is_file())
        self.assertEqual(git(repo, "status", "--porcelain"), "")

    def assert_recovery_failure(self, message, path=None):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = self.repo.recover_submodules_if_empty_and_index_missing(path or self.parent)
        self.assertEqual(status, 1)
        self.assertIn(message, output.getvalue())

    def test_resumes_empty_clone_when_git_update_skips_checkout(self):
        git(self.parent, "-c", "protocol.file.allow=always", "submodule", "update", "--init", "--recursive")
        self.assertEqual(git(self.child, "rev-parse", "HEAD"), self.pin)
        self.assertFalse(self.index(self.child).exists())
        self.assertFalse((self.child / "CMakeLists.txt").exists())
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.parent), 0)
        self.assert_restored(self.child)
        self.assertEqual(git(self.child, "rev-parse", "HEAD"), self.pin)
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.parent), 0)

    def test_supports_submodule_git_file(self):
        git(self.parent, "submodule", "absorbgitdirs")
        self.assertTrue((self.child / ".git").is_file())
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.parent), 0)
        self.assert_restored(self.child)

    def test_preserves_existing_index_staged_edits_and_untracked_files(self):
        self.repo.recover_submodules_if_empty_and_index_missing(self.parent)
        source = self.child / "CMakeLists.txt"
        source.write_text("user staged edit\n", encoding="utf-8")
        git(self.child, "add", "CMakeLists.txt")
        source.write_text("user working edit\n", encoding="utf-8")
        extra = self.child / "user.txt"
        extra.write_text("untracked\n", encoding="utf-8")
        before = git(self.child, "status", "--porcelain")
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.parent), 0)
        self.assertEqual(git(self.child, "status", "--porcelain"), before)
        self.assertEqual(source.read_text(), "user working edit\n")
        self.assertEqual(git(self.child, "show", ":CMakeLists.txt"), "user staged edit")
        self.assertEqual(extra.read_text(), "untracked\n")

    def test_preserves_intentional_file_deletions_with_an_index(self):
        self.repo.recover_submodules_if_empty_and_index_missing(self.parent)
        source = self.child / "CMakeLists.txt"
        source.unlink()
        before = git(self.child, "status", "--porcelain")
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.parent), 0)
        self.assertFalse(source.exists())
        self.assertEqual(git(self.child, "status", "--porcelain"), before)

    def test_missing_index_with_existing_files_requires_manual_inspection(self):
        source = self.child / "CMakeLists.txt"
        source.write_text("local work\n", encoding="utf-8")
        self.assert_recovery_failure("contains files")
        self.assertEqual(source.read_text(), "local work\n")
        self.assertFalse(self.index(self.child).exists())

    def test_does_not_restore_while_index_is_locked(self):
        lock = self.index(self.child).with_suffix(".lock")
        lock.touch()
        self.assert_recovery_failure("index lock")
        self.assertFalse((self.child / "CMakeLists.txt").exists())
        self.assertTrue(lock.exists())

    def test_preserves_unfinished_git_operations(self):
        state = self.child / ".git/rebase-apply"
        state.mkdir()
        (state / "applying").touch()
        self.assert_recovery_failure("unfinished Git operation")
        self.assertTrue(state.exists())
        self.assertFalse(self.index(self.child).exists())

    def test_uninitialized_optional_submodule_is_left_alone(self):
        absent = self.parent / "not selected"
        git(self.parent, "config", "-f", ".gitmodules", "submodule.optional.path", absent.name)
        git(self.parent, "config", "-f", ".gitmodules", "submodule.optional.url", str(self.seed))
        self.repo.recover_submodules_if_empty_and_index_missing(self.parent)
        self.assertFalse(absent.exists())

    def test_recovers_nested_checkout_without_changing_parent_commit(self):
        self.repo.recover_submodules_if_empty_and_index_missing(self.parent)
        nested = self.child / "nested child"
        self.add_submodule(self.child, nested.name)
        git(self.root, "clone", "--no-checkout", str(self.seed), str(nested))
        parent_head = git(self.child, "rev-parse", "HEAD")
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.parent), 0)
        self.assert_restored(nested)
        self.assertEqual(git(self.child, "rev-parse", "HEAD"), parent_head)

    def test_git_inspection_exception_returns_failure(self):
        with mock.patch("lib_python.repo_management.subprocess.run", side_effect=OSError("git unavailable")):
            self.assert_recovery_failure("git unavailable")
        self.assertFalse(self.index(self.child).exists())

    def test_git_config_failure_returns_failure(self):
        result = subprocess.CompletedProcess(["git", "config"], 128, stdout="", stderr="invalid gitmodules")
        with mock.patch("lib_python.repo_management.subprocess.run", return_value=result):
            self.assert_recovery_failure("invalid gitmodules")
        self.assertFalse(self.index(self.child).exists())

    def test_restore_failure_returns_failure(self):
        error = subprocess.CalledProcessError(1, ["git", "restore"])
        with mock.patch.object(self.repo, "exec", side_effect=error):
            self.assert_recovery_failure("recovery failed")
        self.assertFalse(self.index(self.child).exists())

    def test_nested_failure_is_propagated_as_failure_status(self):
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.parent), 0)
        nested = self.child / "nested child"
        self.add_submodule(self.child, nested.name)
        git(self.root, "clone", "--no-checkout", str(self.seed), str(nested))
        source = nested / "CMakeLists.txt"
        source.write_text("nested local work\n", encoding="utf-8")
        self.assert_recovery_failure("contains files")
        self.assertEqual(source.read_text(), "nested local work\n")
        self.assertFalse(self.index(nested).exists())

    def test_path_outside_repository_returns_failure(self):
        git(self.parent, "config", "-f", ".gitmodules", "submodule.fixture.path", "../seed")
        self.assert_recovery_failure("escapes its repository")
        self.assertFalse(self.index(self.child).exists())

    def builder(self):
        builder = object.__new__(RockProjectBuilder)
        builder.repo_url = str(self.seed)
        builder.repo_depth = None
        builder.repo_tags = False
        builder.app_repo = self.repo
        builder.app_src_dir_path = self.parent
        builder.app_build_dir_path = self.root / rcb_const.RCB__APP_BUILD_DIR_BASENAME
        builder.app_build_dir_path.mkdir(exist_ok=True)
        builder._clean_pending_cmd_phases_stamp_filenames = mock.Mock()
        builder.printout_error_and_terminate = mock.Mock(side_effect=RuntimeError("checkout failed"))
        return builder

    def checkout_stamp(self, builder):
        return builder._get_cmd_phase_stamp_filename(rcb_const.RCB__APP_CFG__KEY__CMD_CHECKOUT)

    def test_checkout_restores_before_writing_stamp(self):
        builder = self.builder()
        stamp = self.checkout_stamp(builder)
        recover = self.repo.recover_submodules_if_empty_and_index_missing

        def verify(path):
            self.assertFalse(stamp.exists())
            return recover(path)

        with (
            mock.patch.object(self.repo, "do_checkout", return_value=True),
            mock.patch.object(self.repo, "recover_submodules_if_empty_and_index_missing", side_effect=verify) as check,
        ):
            builder.checkout(False, False)
        self.assertEqual(check.call_args_list[0], mock.call(self.parent))
        self.assert_restored(self.child)
        self.assertTrue(stamp.is_file())

    def test_healthy_checkout_with_zero_recoveries_gets_stamp(self):
        self.repo.recover_submodules_if_empty_and_index_missing(self.parent)
        builder = self.builder()
        with mock.patch.object(self.repo, "do_checkout", return_value=True):
            builder.checkout(False, False)
        self.assertTrue(self.checkout_stamp(builder).is_file())
        self.assert_restored(self.child)

    def test_verification_failure_prevents_checkout_stamp(self):
        source = self.child / "CMakeLists.txt"
        source.write_text("local work\n", encoding="utf-8")
        builder = self.builder()
        with mock.patch.object(self.repo, "do_checkout", return_value=True):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaisesRegex(RuntimeError, "checkout failed"):
                    builder.checkout(False, False)
        self.assertIn("contains files", output.getvalue())
        self.assertFalse(self.checkout_stamp(builder).exists())
        self.assertEqual(source.read_text(), "local work\n")

    def test_existing_checkout_stamp_skips_recovery_and_preserves_manual_changes(self):
        self.repo.recover_submodules_if_empty_and_index_missing(self.parent)
        git(self.child, "checkout", "-qb", "manual-branch")
        source = self.child / "CMakeLists.txt"
        source.write_text("manual edit\n", encoding="utf-8")
        builder = self.builder()
        self.checkout_stamp(builder).touch()
        with (
            mock.patch.object(self.repo, "do_checkout") as checkout,
            mock.patch.object(self.repo, "recover_submodules_if_empty_and_index_missing") as check,
        ):
            builder.checkout(False, False)
        checkout.assert_not_called()
        check.assert_not_called()
        self.assertEqual(git(self.child, "branch", "--show-current"), "manual-branch")
        self.assertEqual(source.read_text(), "manual edit\n")

    def test_failed_checkout_does_not_verify_or_write_stamp(self):
        builder = self.builder()
        with (
            mock.patch.object(self.repo, "do_checkout", return_value=False),
            mock.patch.object(self.repo, "recover_submodules_if_empty_and_index_missing") as check,
        ):
            with self.assertRaisesRegex(RuntimeError, "checkout failed"):
                builder.checkout(False, False)
        check.assert_not_called()
        self.assertFalse(self.checkout_stamp(builder).exists())

    def test_pre_config_and_build_do_not_run_recovery(self):
        self.repo.app_build_dir = self.root / rcb_const.RCB__APP_BUILD_DIR_BASENAME
        with (
            mock.patch.object(self.repo, "_handle_command_exec", return_value=True),
            mock.patch.object(self.repo, "recover_submodules_if_empty_and_index_missing") as check,
        ):
            self.assertTrue(self.repo.do_pre_config(None))
            self.assertTrue(self.repo.do_build(None))
            self.assertTrue(self.repo.do_cmake_build("configured"))
        check.assert_not_called()
        self.assertFalse(self.index(self.child).exists())

    def test_repository_without_submodules_is_a_noop(self):
        self.assertEqual(self.repo.recover_submodules_if_empty_and_index_missing(self.seed), 0)


if __name__ == "__main__":
    unittest.main()
