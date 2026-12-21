"""Resolve application revisions from pin files in patched source trees."""

import configparser
import re
from pathlib import Path, PurePosixPath


GIT_PIN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*\s*@\s*git\+([^\s@]+)@([^\s#]+)(?:#([0-9a-fA-F]{40}))?$")
COMMIT = re.compile(r"^[0-9a-fA-F]{40}$")


def parse_pin(text: str, source: Path) -> tuple[str, str | None]:
    """Return the exact Git commit and optional origin named by a pin file."""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if len(lines) != 1:
        raise ValueError(f"{source} must contain exactly one non-comment pin")
    line = lines[0]
    if COMMIT.fullmatch(line):
        return line.lower(), None
    match = GIT_PIN.fullmatch(line)
    if match:
        origin, ref, fragment = match.groups()
        commit = fragment or ref
        if COMMIT.fullmatch(commit):
            return commit.lower(), origin
    raise ValueError(f"{source} must pin an exact 40-character Git commit: {line}")


class AppPinResolver:
    def __init__(self, config_path, prepare_source, version_overrides=None):
        self.config_path = config_path
        self.prepare_source = prepare_source
        self.version_overrides = version_overrides or {}
        self.resolved = {}
        self.active = []

    def resolve(self, name: str) -> str | None:
        if name in self.resolved:
            return self.resolved[name]
        if name in self.active:
            chain = " -> ".join([*self.active, name])
            raise ValueError(f"APP_VERSION_FROM_PIN cycle: {chain}")

        path = self.config_path(name)
        if not path.is_file():
            raise ValueError(f"Missing app config for pin reference {name}: {path}")
        cfg = configparser.ConfigParser()
        cfg.read(path)
        if not cfg.has_section("app_info"):
            raise ValueError(f"Missing [app_info] in {path}")

        self.active.append(name)
        try:
            has_pin = cfg.has_option("app_info", "APP_VERSION_FROM_PIN")
            pin_spec = cfg.get("app_info", "APP_VERSION_FROM_PIN", fallback="").strip()
            if has_pin and not pin_spec:
                raise ValueError(f"{name}: APP_VERSION_FROM_PIN cannot be empty")
            override = self.version_overrides.get(name)
            if pin_spec:
                if override:
                    raise ValueError(f"{name}: command-line version and APP_VERSION_FROM_PIN cannot both be set")
                source_name, separator, relative_name = pin_spec.partition(":")
                relative = PurePosixPath(relative_name)
                if (not separator or source_name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", source_name)
                        or relative.is_absolute() or ".." in relative.parts or not relative_name):
                    raise ValueError(f"{name}: invalid APP_VERSION_FROM_PIN: {pin_spec}")
                source_version = self.resolve(source_name)
                if not source_version:
                    raise ValueError(f"{name}: pin source {source_name} has no version")
                source_root = self.prepare_source(source_name, source_version)
                pin_path = (source_root / relative_name).resolve()
                if not pin_path.is_relative_to(source_root.resolve()) or not pin_path.is_file():
                    raise ValueError(f"{name}: pin file missing or outside source tree: {pin_spec}")
                version, origin = parse_pin(pin_path.read_text(), pin_path)
                configured_origin = cfg.get("app_info", "REPO_URL", fallback="").removesuffix(".git").lower()
                if origin and origin.removesuffix(".git").lower() != configured_origin:
                    raise ValueError(f"{name}: pin origin {origin} differs from REPO_URL in {path}")
                print(f"Resolved {name} to {version} from {pin_path}")
            else:
                version = override or cfg.get("app_info", "APP_VERSION", fallback=None)
            self.resolved[name] = version
            return version
        finally:
            self.active.pop()
