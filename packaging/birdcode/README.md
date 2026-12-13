# Local BirdCODE release preparation

Use Python 3.12 or later. The HawkEars and BriteKit builds must include the
BirdCODE integration. Prepare the model archive from the HawkEars checkout:

```sh
python scripts/prune_birdcode.py --output /path/to/pruned-birdcode
python scripts/package_birdcode.py --checkpoint /path/to/pruned-birdcode --output /path/to/birdcode-canada-v3.zip
```

The build uses the checkpoint and mapping recorded in the Canadian mapping.
The packager checks the stored label and backbone configuration hashes and
adds the third-party notices. Keep the generated `.zip.sha256` beside the ZIP.
The model archive belongs with release assets. The license files in
`install/canada/data/licenses/` also go into the HawkEars wheel.

For the local loader wheel, start from Earth Species Project's
`sound-event-detection` commit `617c6408fdd1b56c3873ef2d17006ffbaee61783`.
Apply [the offline loader patch](sound-event-detection-offline.patch) in that
source tree with `git apply --ignore-space-change /path/to/HawkEars/packaging/birdcode/sound-event-detection-offline.patch`
(the option accommodates Windows line endings). Set the wheel build's version in `pyproject.toml` to
`0.1.0+hawkears.1` to distinguish it from the upstream wheel, then build with
`uv build --wheel`. The upstream license is included in the resulting wheel.
Publish the patched wheel alongside the model ZIP and checksum. Keep the
wheel version, HawkEars extra, CLI error message and requirements file in sync.
The normal index installation needs a released HawkEars with the extra and
BriteKit 2.0.0b2 or a compatible later build.

For a preview before those packages are published, build both checkouts with
`uv build --wheel` in each repository. Put the three wheels in an empty directory.
From the HawkEars repository root, create a ZIP containing the three wheels,
the [user instructions](INSTALL.md) and a requirements file referencing the
exact local filenames:

```
python packaging/birdcode/package_cli.py /path/to/wheels HawkEars-BirdCODE-CLI-preview.zip
```

Test the extracted archive in a fresh Python 3.12
environment with `python -m pip install -r requirements-birdcode.txt` and
`python -m pip check`. For editable development, run the following from the
loader wheel directory using the **repository** requirements file:

```sh
python -m pip install -e /path/to/HawkEars -e /path/to/BriteKit -r /path/to/HawkEars/requirements-birdcode.txt
```

Install into a fresh data root, then run inference from that directory:

```sh
hawkears init --dest /path/to/data-root --models birdcode --birdcode-archive /path/to/birdcode-canada-v3.zip
cd /path/to/data-root
hawkears analyze /path/to/test.wav --model-mode birdcode -o results
```

`--models both` installs the standard HawkEars checkpoints as well. Once a
BirdCODE release asset has a stable URL and checksum, set the regional
`birdcode_bundle` in `package_regions.py`. The existing `--models birdcode`
and `--models both` selection
can then use the hosted asset without an archive argument.
