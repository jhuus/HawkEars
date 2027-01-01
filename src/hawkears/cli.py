#!/usr/bin/env python3

import click
import warnings

try:
    from .__about__ import __version__  # type: ignore
except Exception:
    try:
        from importlib.metadata import version as _pkg_version  # type: ignore

        __version__ = _pkg_version("hawkears")  # type: ignore[assignment]
    except Exception:
        __version__ = "0.0.0"  # last-resort fallback

from .commands._analyze import _analyze_cmd
from .commands._gui import _gui_cmd
from .commands._init import _init_cmd
from .commands._teacher_targets import _teacher_targets_cmd

warnings.filterwarnings("ignore", message="Found keys that are in the model state dict")


@click.group()
@click.version_option(__version__)  # enabled the "hawkears --version" command
def cli():
    """HawkEars CLI tools."""
    # The GUI performs this check after showing its splash and reports errors in Qt.
    if click.get_current_context().invoked_subcommand == "gui":
        return

    from britekit.core.torch_compat import check_torch_versions

    try:
        check_torch_versions()
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


cli.add_command(_analyze_cmd)
cli.add_command(_gui_cmd)
cli.add_command(_init_cmd)
cli.add_command(_teacher_targets_cmd)
