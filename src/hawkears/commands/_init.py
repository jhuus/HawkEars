#!/usr/bin/env python3

"""CLI adapter for the reusable HawkEars initializer."""

import logging
from pathlib import Path
from typing import Optional
from zipfile import BadZipFile

import click
from britekit.core import util

from hawkears.core.initializer import initialize


def init(
    dest: Optional[Path] = None,
    *,
    models: str = "hawkears",
    birdcode_archive: Path | None = None,
    birdcode_sha256: str | None = None,
) -> None:
    """Set up the default HawkEars directory and download model checkpoints."""
    destination = Path(".") if dest is None else dest
    # The CLI is an explicit request to refresh the installed model bundles.
    # API callers can use initialize() directly for idempotent setup.
    initialize(
        destination,
        force=True,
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
    type=click.Choice(["hawkears", "birdcode", "both"]),
    default="hawkears",
    show_default=True,
    help="Model families to install. BirdCODE attribution is in data/licenses/.",
)
@click.option(
    "--birdcode-archive",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Local BirdCODE ZIP archive. Uses a matching .sha256 sidecar by default.",
)
@click.option("--birdcode-sha256", help="Expected SHA-256 of the local BirdCODE ZIP.")
def _init_cmd(
    dest: Path,
    models: str,
    birdcode_archive: Path | None,
    birdcode_sha256: str | None,
) -> None:
    util.set_logging()
    try:
        init(
            dest,
            models=models,
            birdcode_archive=birdcode_archive,
            birdcode_sha256=birdcode_sha256,
        )
    except (OSError, ValueError, BadZipFile) as exc:
        raise click.ClickException(str(exc)) from exc
