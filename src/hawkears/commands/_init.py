#!/usr/bin/env python3

"""CLI adapter for the reusable HawkEars initializer."""

import logging
from pathlib import Path
from typing import Optional
from zipfile import BadZipFile

import click
from britekit.core import util

from hawkears.core.initializer import initialize
from hawkears.commands.birdcode_dependencies import ensure_birdcode_dependencies


def init(
    dest: Optional[Path] = None,
    *,
    models: str = "hawkears",
    birdcode_archive: Path | None = None,
    birdcode_sha256: str | None = None,
    force: bool = False,
) -> None:
    """Set up the default HawkEars directory and download model checkpoints."""
    destination = Path(".") if dest is None else dest
    initialize(
        destination,
        force=force,
        models=models,
        birdcode_archive=birdcode_archive,
        birdcode_sha256=birdcode_sha256,
    )
    logging.info("Done. Destination: %s", destination)


@click.command(
    name="init",
    short_help="Create default directory structure including sample files, and download and install model checkpoint files.",
    help=util.cli_help_from_doc(init.__doc__),
)
@click.option(
    "--dest",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=".",
    help="Root directory to copy under (default is working directory).",
)
@click.option(
    "--models",
    type=click.Choice(["hawkears", "birdcode", "birdnet", "both"]),
    default="hawkears",
    show_default=True,
    help="HawkEars includes main, low-band and songs-only models. Both also installs BirdCODE.",
)
@click.option(
    "--birdcode-archive",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Local BirdCODE ZIP archive. Uses a matching .sha256 sidecar by default.",
)
@click.option("--birdcode-sha256", help="Expected SHA-256 of the local BirdCODE ZIP.")
@click.option(
    "--force",
    is_flag=True,
    help="Reinstall selected model bundles; preserve existing settings.",
)
@click.option(
    "--birdcode-wheel",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Local patched BirdCODE runtime wheel (verified against the pinned release).",
)
@click.option(
    "--no-install-dependencies",
    is_flag=True,
    help="Manage optional BirdCODE dependencies yourself; install model assets only.",
)
def _init_cmd(
    dest: Path,
    models: str,
    birdcode_archive: Path | None,
    birdcode_sha256: str | None,
    force: bool,
    birdcode_wheel: Path | None,
    no_install_dependencies: bool,
) -> None:
    util.set_logging()
    try:
        if models not in {"birdcode", "both"} and (
            birdcode_wheel or no_install_dependencies
        ):
            raise ValueError(
                "BirdCODE dependency options require --models birdcode or both."
            )
        if birdcode_wheel and no_install_dependencies:
            raise ValueError(
                "Use either --birdcode-wheel or --no-install-dependencies."
            )
        # Validate model selection before mutating the Python environment.
        from hawkears.core.initializer import _select_bundles
        from hawkears.core.package_regions import default_package_region

        _select_bundles(
            default_package_region(), models, birdcode_archive, birdcode_sha256
        )
        if models in {"birdcode", "both"} and not no_install_dependencies:
            ensure_birdcode_dependencies(birdcode_wheel)
        init(
            dest,
            models=models,
            birdcode_archive=birdcode_archive,
            birdcode_sha256=birdcode_sha256,
            force=force,
        )
    except (OSError, ValueError, BadZipFile) as exc:
        raise click.ClickException(str(exc)) from exc
