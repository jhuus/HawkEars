"""Cross-platform locations used by HawkEars applications."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Mapping

from hawkears.__about__ import __version__

# Patch and prerelease builds share settings and models within a release series.
RELEASE_SERIES = ".".join(__version__.split(".")[:2])
APPLICATION_NAME = f"HawkEars{RELEASE_SERIES}"
DATA_DIRECTORY_ENV = "HAWKEARS_DATA_DIR"


@dataclass(frozen=True)
class ApplicationPaths:
    """Resolved writable locations for one HawkEars invocation."""

    data_root: Path

    @property
    def data_directory(self) -> Path:
        return self.data_root / "data"

    @property
    def yaml_directory(self) -> Path:
        return self.data_root / "yaml"

    @property
    def projects_directory(self) -> Path:
        return self.data_root / "projects"


def is_initialized_directory(path: Path) -> bool:
    """Return whether *path* has the recognizable legacy HawkEars layout."""
    return (path / "yaml" / "default.yaml").is_file() and (path / "data").is_dir()


def is_application_ready(path: Path) -> bool:
    """Return whether the current HawkEars package is ready for use."""
    # Import lazily because initializer also uses application-path resolution.
    from hawkears.core.initializer import is_initialized

    return is_initialized(path)


def default_data_directory(
    *,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
    application_name: str = APPLICATION_NAME,
) -> Path:
    """Return the platform-standard default for writable HawkEars data."""
    env = os.environ if environ is None else environ
    current_platform = sys.platform if platform is None else platform
    user_home = Path.home() if home is None else home

    if current_platform == "win32":
        base = Path(env.get("LOCALAPPDATA", user_home / "AppData" / "Local"))
        return base / application_name
    if current_platform == "darwin":
        return user_home / "Library" / "Application Support" / application_name

    base = Path(env.get("XDG_DATA_HOME", user_home / ".local" / "share"))
    return base / application_name.lower()


def resolve_application_paths(
    data_root: Path | str | None = None,
    *,
    cwd: Path | None = None,
    use_working_directory: bool = True,
    environ: Mapping[str, str] | None = None,
) -> ApplicationPaths:
    """Resolve an explicit, configured, legacy, or platform-default data root."""
    env = os.environ if environ is None else environ
    current_directory = Path.cwd() if cwd is None else cwd

    if data_root is not None:
        root = Path(data_root).expanduser()
    elif env.get(DATA_DIRECTORY_ENV):
        root = Path(env[DATA_DIRECTORY_ENV]).expanduser()
    elif use_working_directory and is_initialized_directory(current_directory):
        root = current_directory
    else:
        root = default_data_directory(environ=env)

    return ApplicationPaths(root.absolute())
